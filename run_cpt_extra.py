"""nanoGPT runs for the three optimizers that were missing from configs/tuned/nanogpt_v2.yaml (msam, sam_adam, fsam_adam), seeds 42/43/44,
using configs/tuned_extra/nanogpt_v2_extra.yaml (= the tuned config + those 3 entries; configs/tuned is not modified). Results are appended to
cpt_results/nanogpt_v2_logs.csv like the other runs. Only the GPUs given are used, and only when no other training process is running on them.
  setsid nohup python3 -u run_cpt_extra.py --gpus 0,1,2,3 > /dev/null 2>&1 < /dev/null &"""
import argparse, threading
import run_cpt_rest as T
R = T.R
CFG = "configs/tuned_extra/nanogpt_v2_extra.yaml"

# Robustness (the first attempt died when the network dropped for hours): before every attempt wait until Hugging Face and wandb are reachable
# and the disk has >= 3 GB free; up to 3 attempts per call of run_job.
import shutil, socket, time
_orig_run_job = R.run_job


def _ready():
    try:
        for h in ("huggingface.co", "api.wandb.ai"):
            socket.create_connection((h, 443), timeout=10).close()
    except OSError:
        return False
    return shutil.disk_usage(R.ROOT).free > 3e9


def _run_job(job, gpu):
    for _ in range(3):
        waited = 0
        while not _ready():
            if waited % 600 == 0:
                R.log(f"GPU {gpu}: waiting for network/disk before {job['opt']} seed {job['seed']}")
            time.sleep(60); waited += 60
        if _orig_run_job(job, gpu):
            return True
    return False


R.run_job = _run_job
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpus", default="0,1,2,3"); a = ap.parse_args()
    jobs = [dict(model="nanogpt", cfg=CFG, cid="nanogpt_v2", opt=o, seed=s, epochs=15) for o in ("sam_adam", "fsam_adam", "msam") for s in (42, 43, 44)]
    q = [j for j in jobs if not R.is_done(j["cid"], j["opt"], j["seed"], j["epochs"])]
    R.log(f"extra nanoGPT runs: {len(jobs)} jobs, {len(q)} to run on GPUs {a.gpus} (msam, sam_adam, fsam_adam x seeds 42-44)")
    failed = []
    ts = [threading.Thread(target=T.worker, args=(int(g), q, failed)) for g in a.gpus.split(",")]
    [t.start() for t in ts]; [t.join() for t in ts]
    R.log(f"EXTRA DONE; not finished: {failed or 'none'}")
