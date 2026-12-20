"""Continuation of run_cpt_all.py restricted to a subset of GPUs (default 0-3), so the other GPUs are freed.

* Jobs that are already running (any GPU) are left alone ("adopted"): they are only watched for the hang-at-exit problem.
* Jobs that are finished (final-epoch row in cpt_results/<id>_logs.csv) or running are skipped; the rest are run ONLY on --gpus,
  and a GPU is used only when no other main_experiment process is running on it.

  setsid nohup python3 -u run_cpt_rest.py --gpus 0,1,2,3 > /dev/null 2>&1 < /dev/null &
"""
import argparse, os, sys, threading, time
import run_cpt_all as R      # same job list / is_done / run_job / log (chdir to the repo, output in cpt_results/)

GRACE_S = 180


def procs():
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            args = [a.decode() for a in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0") if a]
            if "main_experiment.py" not in args or "-c" not in args:
                continue
            env = dict(kv.split(b"=", 1) for kv in open(f"/proc/{pid}/environ", "rb").read().split(b"\0") if b"=" in kv)
            out.append(dict(pid=int(pid), gpu=int(env.get(b"CUDA_VISIBLE_DEVICES", b"-1")), cfg=args[args.index("-c") + 1],
                            opt=args[args.index("-o") + 1], seed=int(args[args.index("-s") + 1])))
        except (OSError, ValueError, IndexError):
            continue
    return out


def busy_gpus():
    return {p["gpu"] for p in procs()}


def worker(gpu, queue, failed):
    while True:
        while gpu in busy_gpus():
            time.sleep(30)
        with R.lock:
            if not queue:
                return
            job = queue.pop(0)
        name = f"{job['model']}|{job['opt']}|seed{job['seed']}"
        for attempt in (1, 2):
            R.log(f"GPU {gpu}: start {name} (attempt {attempt})")
            t0 = time.time()
            ok = R.run_job(job, gpu)
            R.log(f"GPU {gpu}: {'done' if ok else 'NOT FINISHED'} {name} after {(time.time() - t0) / 60:.1f} min")
            if ok:
                break
        if not ok:
            with R.lock:
                failed.append(name)


def watchdog(stop):
    """Adopted (already running) jobs: end a process that hangs after its final row is written, and log when it finishes."""
    seen_done, known = {}, {}
    jobs = {(j["cfg"], j["opt"], j["seed"]): j for j in R.build_jobs()}
    while not stop.is_set():
        cur = {p["pid"]: p for p in procs()}
        for pid, p in cur.items():
            j = jobs.get((p["cfg"], p["opt"], p["seed"]))
            if j is None:
                continue
            known[pid] = (p, time.time())
            if R.is_done(j["cid"], j["opt"], j["seed"], j["epochs"]):
                seen_done.setdefault(pid, time.time())
                if time.time() - seen_done[pid] > GRACE_S:
                    R.log(f"watchdog: {j['model']}|{j['opt']}|seed{j['seed']} (pid {pid}) hung after its final row; terminating")
                    try:
                        os.kill(pid, 15)
                    except OSError:
                        pass
        for pid in [k for k in known if k not in cur]:
            p, t0 = known.pop(pid)
            j = jobs.get((p["cfg"], p["opt"], p["seed"]))
            if j and pid in seen_done or (j and R.is_done(j["cid"], j["opt"], j["seed"], j["epochs"])):
                R.log(f"GPU {p['gpu']}: done {j['model']}|{j['opt']}|seed{j['seed']} (started before the restart)")
            else:
                R.log(f"GPU {p['gpu']}: process of {p['opt']} seed {p['seed']} ended WITHOUT a final row")
        stop.wait(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    a = ap.parse_args()
    running = {(p["cfg"], p["opt"], p["seed"]) for p in procs()}
    jobs = R.build_jobs()
    todo = [j for j in jobs if not R.is_done(j["cid"], j["opt"], j["seed"], j["epochs"]) and (j["cfg"], j["opt"], j["seed"]) not in running]
    R.log(f"restart: {len(jobs)} jobs, {len(running)} running (kept), {len(todo)} to start, ONLY on GPUs {a.gpus}")
    failed, stop = [], threading.Event()
    wd = threading.Thread(target=watchdog, args=(stop,), daemon=True)
    wd.start()
    ts = [threading.Thread(target=worker, args=(int(g), todo, failed)) for g in a.gpus.split(",")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    while procs():                                   # adopted jobs still finishing
        time.sleep(30)
    stop.set()
    missing = [f"{j['model']}|{j['opt']}|seed{j['seed']}" for j in jobs if not R.is_done(j["cid"], j["opt"], j["seed"], j["epochs"])]
    R.log(f"ALL DONE; not finished: {sorted(set(failed + missing)) or 'none'}")


if __name__ == "__main__":
    main()
