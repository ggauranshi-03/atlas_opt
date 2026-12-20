"""CIFAR-10 (airbench CNN, 7 epochs) runs for msoma, msam, sam_adam, fsam_adam, seeds 42/43/44, with configs/tuned_extra/cifar10_v2_extra.yaml
(= the tuned config + the missing entries; configs/tuned is not modified). Results go to cpt_results/cifar10_v2_logs.csv. Only the given GPUs are used.
  setsid nohup python3 -u run_cpt_extra_cifar.py --gpus 4,5,6,7 > /dev/null 2>&1 < /dev/null &"""
import argparse, threading
import run_cpt_rest as T
R = T.R
CFG = "configs/tuned_extra/cifar10_v2_extra.yaml"
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpus", default="4,5,6,7"); a = ap.parse_args()
    jobs = [dict(model="cifar10", cfg=CFG, cid="cifar10_v2", opt=o, seed=s, epochs=7) for o in ("fsam_adam", "sam_adam", "msam", "msoma") for s in (42, 43, 44)]
    q = [j for j in jobs if not R.is_done(j["cid"], j["opt"], j["seed"], j["epochs"])]
    R.log(f"extra CIFAR-10 runs: {len(jobs)} jobs, {len(q)} to run on GPUs {a.gpus}")
    failed = []
    ts = [threading.Thread(target=T.worker, args=(int(g), q, failed)) for g in a.gpus.split(",")]
    [t.start() for t in ts]; [t.join() for t in ts]
    R.log(f"EXTRA CIFAR DONE; not finished: {failed or 'none'}")
