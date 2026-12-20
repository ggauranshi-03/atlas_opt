"""Continued-pretraining runs for EVERY optimizer in configs/tuned/<model>_v2.yaml, seeds 42/43/44, on all GPUs (one job per GPU).

Same command as the manual loop:  python main_experiment.py -c configs/tuned/<model>_v2.yaml -o <opt> -e <epochs> -s <seed> -d cpt_results
Finished runs (final-epoch row in cpt_results/<experiment_id>_logs.csv) are skipped, so the script can be restarted at any time.
A job whose process hangs at exit after finishing (HF streaming threads) is terminated once its final row is written.
Per-job logs: cpt_results/logs/<model>_<optimizer>_seed<seed>.log     progress log: cpt_results/run_all.log

  setsid nohup python3 -u run_cpt_all.py --gpus 0,1,2,3,4,5,6,7 > /dev/null 2>&1 < /dev/null &
"""
import argparse, csv, os, subprocess, sys, threading, time
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUT = "cpt_results"
SEEDS = [42, 43, 44]
MODELS = [("pythia70m", 14), ("nanogpt", 15)]            # Pythia first (as in the manual loop), then nanoGPT
COST = {"op_soma_postns5": 5.6, "fsam_ortho_muon": 1.9, "muon_sam": 1.9, "sam": 1.8, "fsam": 1.8, "sam_adam": 1.8, "fsam_adam": 1.8, "atlas": 1.5}  # longest first
JOB_TIMEOUT_S = 14 * 3600
GRACE_S = 180
lock = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    with lock:
        print(line, flush=True)
        with open(f"{OUT}/run_all.log", "a") as f:
            f.write(line + "\n")


def is_done(cid, opt, seed, epochs):
    p = f"{OUT}/{cid}_logs.csv"
    if not os.path.exists(p):
        return False
    with open(p, newline="") as f:
        return any(r["optimizer"] == opt and r.get("seed") == str(seed) and int(r["epoch"]) == epochs for r in csv.DictReader(f))


def build_jobs():
    jobs = []
    for model, epochs in MODELS:
        cfg = f"configs/tuned/{model}_v2.yaml"
        c = yaml.safe_load(open(cfg))
        cid = c["experiment"]["experiment_id"]
        opts = sorted(c["optimizers"], key=lambda o: -COST.get(o, 1.0))
        for o in opts:
            for s in SEEDS:
                jobs.append(dict(model=model, cfg=cfg, cid=cid, opt=o, seed=s, epochs=epochs))
    return jobs


def run_job(job, gpu):
    name = f"{job['model']}_{job['opt']}_seed{job['seed']}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [sys.executable, "-u", "main_experiment.py", "-c", job["cfg"], "-o", job["opt"], "-e", str(job["epochs"]), "-s", str(job["seed"]), "-d", OUT]
    with open(f"{OUT}/logs/{name}.log", "a") as lf:
        lf.write(f"\n### {time.strftime('%F %T')} GPU {gpu}: {' '.join(cmd)}\n")
        lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        t0, done_at = time.time(), None
        while p.poll() is None:
            time.sleep(20)
            if done_at is None and is_done(job["cid"], job["opt"], job["seed"], job["epochs"]):
                done_at = time.time()
            if done_at is not None and time.time() - done_at > GRACE_S:
                lf.write(f"\n### {time.strftime('%F %T')} final row written but process still alive after {GRACE_S}s (hang at exit): terminated\n")
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                break
            if time.time() - t0 > JOB_TIMEOUT_S:
                lf.write(f"\n### TIMEOUT after {JOB_TIMEOUT_S}s: killed\n")
                p.kill()
                break
    return is_done(job["cid"], job["opt"], job["seed"], job["epochs"])


def worker(gpu, queue, failed):
    while True:
        with lock:
            if not queue:
                return
            job = queue.pop(0)
        name = f"{job['model']}|{job['opt']}|seed{job['seed']}"
        for attempt in (1, 2):
            log(f"GPU {gpu}: start {name} (attempt {attempt})")
            t0 = time.time()
            ok = run_job(job, gpu)
            log(f"GPU {gpu}: {'done' if ok else 'NOT FINISHED'} {name} after {(time.time() - t0) / 60:.1f} min")
            if ok:
                break
        if not ok:
            with lock:
                failed.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    jobs = build_jobs()
    todo = [j for j in jobs if not is_done(j["cid"], j["opt"], j["seed"], j["epochs"])]
    log(f"{len(jobs)} jobs in total, {len(jobs) - len(todo)} already finished, {len(todo)} to run on GPUs {a.gpus}")
    failed = []
    ts = [threading.Thread(target=worker, args=(int(g), todo, failed)) for g in a.gpus.split(",")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log(f"ALL DONE; not finished: {failed or 'none'}")


if __name__ == "__main__":
    main()
