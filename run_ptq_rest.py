"""INT4-AWQ PTQ (run_ptq.py defaults, i.e. the same protocol as the earlier PTQ table: awq, 4 bit, group 128, calibration seeds 0,1,2) for the
optimizers that have no PTQ result yet (msoma, msam, sam_adam, fsam_adam) on the three models, training seeds 42/43/44, using the checkpoints of the
continued-pretraining runs (checkpoints/<id>_<opt>_seed<s>_epoch<E>.pt). No tuning. Results: ptq_results/<id>.csv and ptq_results/<id>/<opt>_seed<s>.json
(a NEW folder; artifacts/ptq_results of the earlier study is not touched). Logs: ptq_results/logs/.
  setsid nohup python3 -u run_ptq_rest.py --gpus 0,1,2,3,4,5 > /dev/null 2>&1 < /dev/null &"""
import argparse, os, shutil, socket, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
MODELS = [("nanogpt", 15), ("pythia70m", 14), ("cifar10", 7)]
OPTS = ["msoma", "msam", "sam_adam", "fsam_adam"]      # default set; override with --opts / --models
SEEDS = [42, 43, 44]
lock = threading.Lock()


def log(m):
    line = f"[{time.strftime('%F %T')}] {m}"
    with lock:
        print(line, flush=True); open("ptq_results/logs/run.log", "a").write(line + "\n")


def jobs():
    out = []
    for model, E in MODELS:
        for o in OPTS:
            for s in SEEDS:
                out.append(dict(model=model, cid=f"{model}_v2", cfg=f"configs/tuned/{model}_v2.yaml", opt=o, seed=s, ckpt=f"checkpoints/{model}_v2_{o}_seed{s}_epoch{E}.pt"))
    return out


def done(j): return os.path.exists(f"ptq_results/{j['cid']}/{j['opt']}_seed{j['seed']}.json")


def ready():
    try:
        for h in ("huggingface.co", "api.wandb.ai"):
            socket.create_connection((h, 443), timeout=10).close()
    except OSError:
        return False
    return shutil.disk_usage(ROOT).free > 1e9


def run(j, gpu):
    name = f"{j['model']}_{j['opt']}_seed{j['seed']}"
    for attempt in (1, 2, 3):
        waited = 0
        while not ready():
            if waited % 600 == 0: log(f"GPU {gpu}: waiting for network/disk before {name}")
            time.sleep(60); waited += 60
        log(f"GPU {gpu}: start {name} (attempt {attempt})")
        with open(f"ptq_results/logs/{name}.log", "a") as lf:
            p = subprocess.Popen([sys.executable, "-u", "run_ptq.py", "-c", j["cfg"], "-o", j["opt"], "--seed", str(j["seed"]), "-ckpt", j["ckpt"]],
                                 stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
            t0, seen = time.time(), None
            while p.poll() is None:
                time.sleep(15)
                if seen is None and done(j): seen = time.time()
                if seen and time.time() - seen > 120: p.terminate(); break      # hang at exit after the result was written
                if time.time() - t0 > 4 * 3600: p.kill(); break
        if done(j):
            log(f"GPU {gpu}: done {name} after {(time.time() - t0) / 60:.1f} min"); return True
        log(f"GPU {gpu}: NOT FINISHED {name} (attempt {attempt})")
    return False


def worker(gpu, q, failed):
    while True:
        with lock:
            if not q: return
            j = q.pop(0)
        if not run(j, gpu):
            with lock: failed.append(f"{j['model']}|{j['opt']}|seed{j['seed']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpus", default="0,1,2,3,4,5")
    ap.add_argument("--opts", default=None, help="comma list of optimizers (default: msoma,msam,sam_adam,fsam_adam)")
    ap.add_argument("--models", default=None, help="comma list from nanogpt,pythia70m,cifar10 (default: all three)")
    a = ap.parse_args()
    if a.opts: OPTS = a.opts.split(",")
    if a.models: MODELS = [(m, E) for m, E in MODELS if m in a.models.split(",")]
    os.makedirs("ptq_results/logs", exist_ok=True)
    allj = jobs(); missing = [j["ckpt"] for j in allj if not os.path.exists(j["ckpt"])]
    assert not missing, f"missing checkpoints: {missing}"
    q = [j for j in allj if not done(j)]
    log(f"PTQ for {OPTS}: {len(allj)} jobs, {len(q)} to run on GPUs {a.gpus}")
    failed = []
    ts = [threading.Thread(target=worker, args=(int(g), q, failed)) for g in a.gpus.split(",")]
    [t.start() for t in ts]; [t.join() for t in ts]
    log(f"PTQ DONE; not finished: {failed or 'none'}")
