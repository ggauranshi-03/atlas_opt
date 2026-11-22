"""MSOMA rho sweep on Pythia-70M only (proxy: seed 0, 3 epochs, final val loss), same protocol as the other rho sweeps.
Separate outputs (msoma_rho_pythia/), wandb project CPT_Pythia-msoma-rho; configs/tuned and cpt_results are NOT modified.
  setsid nohup python3 -u msoma_rho_pythia/sweep.py --gpus 0,1,2,3 > /dev/null 2>&1 < /dev/null &"""
import argparse, copy, csv, glob, os, subprocess, sys, threading, time
import yaml

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); os.chdir(REPO)
RHOS = [0.0, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]      # 0.0 = no perturbation (= plain Muon); 3e-4 = rho of the other Pythia SAM-type optimizers; 1e-2 = current MSOMA value
EPOCHS, SEED = 3, 0
lock = threading.Lock()


def log(m):
    line = f"[{time.strftime('%F %T')}] {m}"
    with lock:
        print(line, flush=True); open(f"{HERE}/logs/sweep.log", "a").write(line + "\n")


def cid_of(rho): return f"pythia70m_msoma_rho{rho:g}"


def make_cfg(rho):
    c = yaml.safe_load(open("configs/tuned/pythia70m_v2.yaml"))
    e = dict(c["optimizers"]["msoma"]); e["rho"] = e["rho_vector"] = rho
    c["optimizers"] = {"msoma": e}
    c["experiment"]["experiment_id"] = cid_of(rho)
    c["experiment"]["wandb_project"] = "CPT_Pythia-msoma-rho"
    p = f"{HERE}/configs/{cid_of(rho)}.yaml"; yaml.safe_dump(c, open(p, "w"), sort_keys=False); return p


def row(rho):
    p = f"{HERE}/results/{cid_of(rho)}_logs.csv"
    if not os.path.exists(p): return None
    for r in csv.DictReader(open(p, newline="")):
        if r["optimizer"] == "msoma" and int(r["seed"]) == SEED and int(r["epoch"]) == EPOCHS: return r


def run(rho, gpu):
    cfg = make_cfg(rho); name = cid_of(rho)
    with open(f"{HERE}/logs/{name}.log", "a") as lf:
        p = subprocess.Popen([sys.executable, "-u", "main_experiment.py", "-c", cfg, "-o", "msoma", "-e", str(EPOCHS), "-s", str(SEED), "-d", f"{HERE}/results"],
                             stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        done_at = None
        while p.poll() is None:
            time.sleep(20)
            if done_at is None and row(rho): done_at = time.time()
            if done_at and time.time() - done_at > 180: p.terminate(); break      # hang at exit after the final row
    for f in glob.glob(f"checkpoints/{name}_msoma_seed{SEED}_epoch*.pt"): os.remove(f)   # keep no checkpoints of sweep trials
    return row(rho) is not None


def worker(gpu, q):
    while True:
        with lock:
            if not q: return
            rho = q.pop(0)
        for a in (1, 2):
            log(f"GPU {gpu}: start rho={rho:g} (attempt {a})"); ok = run(rho, gpu); log(f"GPU {gpu}: {'done' if ok else 'NOT FINISHED'} rho={rho:g}")
            if ok: break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gpus", default="0,1,2,3"); a = ap.parse_args()
    q = [r for r in RHOS if row(r) is None]
    ts = [threading.Thread(target=worker, args=(int(g), q)) for g in a.gpus.split(",")]
    [t.start() for t in ts]; [t.join() for t in ts]
    res = sorted(((float(row(r)["val_loss"]), r) for r in RHOS if row(r)))
    with open(f"{HERE}/results/summary.md", "w") as f:
        f.write("| rho | proxy val loss (seed 0, 3 epochs) | train loss |\n|---|---|---|\n")
        for r in RHOS:
            x = row(r)
            if x: f.write(f"| {r:g} | {float(x['val_loss']):.4f} | {float(x['train_loss']):.4f} |\n")
    log(f"ALL DONE; best rho {res[0][1]:g} (val loss {res[0][0]:.4f}); all: {[(r, round(v, 4)) for v, r in sorted(res, key=lambda t: t[1])]}")
