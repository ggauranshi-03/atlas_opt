"""MoMuSAM in the pretraining study of the 15 optimizers: rho tuning and the three final seeds, on the same protocol as the other optimizers
(tools/tune.py of /home/anant/atlas_opt, which is only read, never modified).

Protocol (identical to tools/tune.py)
  * lr / momentum / weight decay / adam_lr / adam_weight_decay are INHERITED from the tuned Muon entry of the model's config
    (MoMuSAM wraps Muon, like every Muon-family sharpness-aware method of the study).
  * rho (= rho_vector) is swept on one grid, tuning seed 0, selection by the lowest final held-out validation loss
    (CIFAR-10: highest validation accuracy). Language models: 3-epoch proxy (300 optimizer steps, same schedule shape); CIFAR-10: full length (7 epochs).
  * If the best rho is on the edge of the grid the grid is extended by one point (x or / sqrt(10)); at most MAX_EXT extensions per model.
  * Final runs: seeds 42, 43, 44 at full length (nanoGPT 15, Pythia-70M 14, CIFAR-10 7 epochs), written to results/final/<experiment_id>_logs.csv
    (same columns as the other runs' cpt_results/<experiment_id>_logs.csv).

  python3 -u run_momusam.py all --gpus 0,1,3,4,6      # tune, then final (resumable: finished runs are skipped)
  python3 -u run_momusam.py tune|final|status ...
"""
import argparse, csv, json, math, os, shutil, socket, subprocess, sys, threading, time
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("ATLAS_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PY = sys.executable
os.chdir(ROOT)
MODELS = {  # key -> (base config of the study, proxy epochs for tuning, final epochs, is_lm)
    "nanogpt": (f"{REPO}/configs/tuned_extra/nanogpt_v2_extra.yaml", 3, 15, True),
    "pythia70m": (f"{REPO}/configs/tuned/pythia70m_v2.yaml", 3, 14, True),
    "cifar10": (f"{REPO}/configs/tuned_extra/cifar10_v2_extra.yaml", 7, 7, False),
}
RHO_GRID = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]       # = RHO_GRID of tools/tune.py
MAX_EXT, STEP = 2, math.sqrt(10)
TUNE_SEED, FINAL_SEEDS = 0, [42, 43, 44]
INHERITED = ["lr", "momentum", "weight_decay", "adam_lr", "adam_weight_decay"]
MIN_FREE_GPU_MIB = 26000                          # nanoGPT peak is ~16 GB; keep a margin
GRACE_S, JOB_TIMEOUT_S = 180, 10 * 3600
lock = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    with lock:
        print(line, flush=True)
        with open("logs/driver.log", "a") as f:
            f.write(line + "\n")


def r6(x):
    return float(f"{x:.6g}")


def base_cfg(model):
    return yaml.safe_load(open(MODELS[model][0]))


def make_cfg(model, rho, stage):
    cfg = base_cfg(model)
    muon = cfg["optimizers"]["muon"]
    entry = {"optimizer": "momusam", **{k: muon[k] for k in INHERITED if k in muon}, "rho": r6(rho), "rho_vector": r6(rho)}
    bid = cfg["experiment"]["experiment_id"]
    cid = bid if stage == "final" else f"{bid}__momusam__rho{r6(rho):g}"
    cfg["experiment"]["experiment_id"] = cid
    cfg["experiment"]["wandb_project"] = cfg["experiment"].get("wandb_project", bid) + ("-momusam" if stage == "final" else "-momusam-sweep")
    cfg["optimizers"] = {"momusam": entry}
    os.makedirs(f"configs/{stage}", exist_ok=True)
    path = f"configs/{stage}/{cid}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
    return path, cid


def final_row(cid, outdir, seed, epochs):
    p = f"{outdir}/{cid}_logs.csv"
    if not os.path.exists(p):
        return None
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r["optimizer"] == "momusam" and r.get("seed") == str(seed) and int(r["epoch"]) == epochs:
                return r
    return None


def ready(gpu):
    """network (HF streaming), >= 3 GB of disk, enough free memory on the GPU."""
    try:
        socket.create_connection(("huggingface.co", 443), timeout=10).close()
    except OSError:
        return False
    if shutil.disk_usage(ROOT).free < 3e9:
        return False
    try:
        free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)], text=True).split()[0])
    except Exception:
        return False
    return free >= MIN_FREE_GPU_MIB


def run_job(job, gpu):
    cid, seed, epochs, outdir = job["cid"], job["seed"], job["epochs"], job["outdir"]
    if final_row(cid, outdir, seed, epochs) is not None:
        return True
    name = f"{cid}_seed{seed}"
    os.makedirs("logs/jobs", exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    cmd = [PY, "-u", "main_experiment_momusam.py", "-c", job["cfg"], "-o", "momusam", "-e", str(epochs), "-s", str(seed), "-d", outdir]
    with open(f"logs/jobs/{name}.log", "a") as lf:
        lf.write(f"\n### {time.strftime('%F %T')} GPU {gpu}: {' '.join(cmd)}\n"); lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        t0, done_at = time.time(), None
        while p.poll() is None:
            time.sleep(20)
            if done_at is None and final_row(cid, outdir, seed, epochs) is not None:
                done_at = time.time()
            if done_at is not None and time.time() - done_at > GRACE_S:      # HF streaming threads can hang the exit after the last row
                lf.write(f"\n### final row written, process still alive after {GRACE_S}s: terminated\n"); p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                break
            if time.time() - t0 > JOB_TIMEOUT_S:
                lf.write("\n### TIMEOUT: killed\n"); p.kill(); break
    ok = final_row(cid, outdir, seed, epochs) is not None
    if ok and not job["keep_ckpt"]:
        for f in os.listdir("checkpoints"):
            if f.startswith(f"{cid}_momusam_seed{seed}_epoch"):
                os.remove(os.path.join("checkpoints", f))
    return ok


def worker(gpu, queue, failed):
    while True:
        with lock:
            if not queue:
                return
            job = queue.pop(0)
        name = f"{job['model']}|rho={job['rho']:g}|seed{job['seed']}|{job['epochs']}ep"
        ok = False
        for attempt in range(1, 7):   # other users' jobs on the shared GPUs can grab memory mid-run (CUDA OOM): retry, pausing in between
            waited = 0
            while not ready(gpu):
                if waited % 600 == 0:
                    log(f"GPU {gpu}: waiting for network / disk / free GPU memory before {name}")
                time.sleep(60); waited += 60
            log(f"GPU {gpu}: start {name} (attempt {attempt})")
            t0 = time.time()
            ok = run_job(job, gpu)
            log(f"GPU {gpu}: {'done' if ok else 'NOT FINISHED'} {name} after {(time.time() - t0) / 60:.1f} min")
            if ok:
                break
            time.sleep(180)
        if not ok:
            with lock:
                failed.append(name)


def run_all(jobs, gpus):
    queue = [j for j in jobs if final_row(j["cid"], j["outdir"], j["seed"], j["epochs"]) is None]
    queue.sort(key=lambda j: (0 if j["model"] == "nanogpt" else 1 if j["model"] == "pythia70m" else 2))   # longest first
    failed = []
    log(f"{len(jobs)} jobs, {len(queue)} to run on GPUs {gpus}")
    ts = [threading.Thread(target=worker, args=(g, queue, failed)) for g in gpus]
    [t.start() for t in ts]; [t.join() for t in ts]
    if failed:
        log(f"NOT FINISHED: {failed}")
    return not failed


def score(model, rho):
    _, proxy, _, lm = MODELS[model]
    cid = make_cfg(model, rho, "tune")[1]
    row = final_row(cid, "results/tune", TUNE_SEED, proxy)
    if row is None:
        return math.inf, None
    v = float(row["val_loss"]) if lm else -float(row["val_accuracy"])
    return (v if math.isfinite(v) else math.inf), row


def tune(gpus):
    plan = {m: list(RHO_GRID) for m in MODELS}
    ext = {m: 0 for m in MODELS}
    while True:
        jobs = []
        for m, vals in plan.items():
            for v in vals:
                cfg, cid = make_cfg(m, v, "tune")
                jobs.append(dict(model=m, rho=v, cfg=cfg, cid=cid, seed=TUNE_SEED, epochs=MODELS[m][1], outdir="results/tune", keep_ckpt=False))
        if not run_all(jobs, gpus):
            sys.exit("some tuning runs did not finish; see logs/driver.log (the driver is resumable: run it again)")
        extended = False
        for m, vals in plan.items():
            sc = {v: score(m, v)[0] for v in vals}
            best = min(sc, key=sc.get)
            vs = sorted(vals)
            if not math.isfinite(sc[best]):
                sys.exit(f"[{m}] every rho diverged / crashed")
            if ext[m] < MAX_EXT and best in (vs[0], vs[-1]):
                new = r6(vs[0] / STEP) if best == vs[0] else r6(vs[-1] * STEP)
                vals.append(new); ext[m] += 1; extended = True
                log(f"edge: {m} best rho {best:g} on the grid edge -> adding {new:g}")
        if not extended:
            break
    chosen, rows = {}, []
    for m, vals in plan.items():
        _, _, _, lm = MODELS[m]
        sc = {v: score(m, v) for v in vals}
        best = min(sc, key=lambda v: sc[v][0])
        vs = sorted(vals)
        chosen[m] = dict(rho=best, still_on_grid_edge=best in (vs[0], vs[-1]), grid=vs)
        for v in vs:
            s, row = sc[v]
            rows.append(dict(model=m, rho=v, selected=(v == best), metric="val_loss" if lm else "val_accuracy",
                             score=(s if lm else -s) if math.isfinite(s) else "diverged/crashed", val_perplexity=row["val_perplexity"] if row and lm else ""))
        log(f"{m}: " + "  ".join(f"{v:g}:{(sc[v][0] if lm else -sc[v][0]):.4f}" for v in vs) + f"  -> rho {best:g}" + ("  [still on grid edge]" if chosen[m]["still_on_grid_edge"] else ""))
    json.dump(chosen, open("results/tuned_rho.json", "w"), indent=1)
    with open("results/tune_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    log("tuning done: results/tuned_rho.json, results/tune_sweep.csv")


def final(gpus):
    chosen = json.load(open("results/tuned_rho.json"))
    jobs = []
    for m, (_, _, epochs, _) in MODELS.items():
        cfg, cid = make_cfg(m, chosen[m]["rho"], "final")
        jobs += [dict(model=m, rho=chosen[m]["rho"], cfg=cfg, cid=cid, seed=s, epochs=epochs, outdir="results/final", keep_ckpt=True) for s in FINAL_SEEDS]
    ok = run_all(jobs, gpus)
    log("FINAL DONE" if ok else "FINAL: some runs not finished (rerun to retry)")


def status():
    for m, (_, proxy, epochs, lm) in MODELS.items():
        done = [s for s in FINAL_SEEDS if final_row(base_cfg(m)["experiment"]["experiment_id"], "results/final", s, epochs)]
        print(f"{m:10s} final seeds done: {done or 'none'}")
    if os.path.exists("results/tuned_rho.json"):
        print(open("results/tuned_rho.json").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "tune", "final", "status"])
    ap.add_argument("--gpus", default="0,1,3,4,6")
    a = ap.parse_args()
    os.makedirs("logs", exist_ok=True); os.makedirs("results/tune", exist_ok=True); os.makedirs("results/final", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    if a.stage == "status":
        status()
    else:
        if a.stage in ("all", "tune"):
            tune(gpus)
        if a.stage in ("all", "final"):
            final(gpus)
