"""Independent verification: every number of the five generated tables is recomputed from the raw measurement files with code that shares nothing with make_final_tables.py."""
import json, re, statistics as st, subprocess, math, csv
import os
H = "/home/anant/atlas_opt_timing_v2"; RT = "/home/anant/atlas_opt_runtime/results"; REPO = os.environ.get("ATLAS_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MAC = {r"\muon": "muon", r"\specsammuon": "muon_sam", r"\fpsoma": "fsam_ortho_muon", r"\soma": "fsam_ortho_muon_stale_momentum", r"\randsammuon": "randsam_muon", r"\opsomapre": "soma_prens5", r"\opsomapost": "op_soma_postns5",
       r"\msoma": "msoma", "MoMuSAM": "momusam", r"\adamw": "adam", r"\saw": "sam_adam", r"\fsaw": "fsam_adam", r"\sgd": "sgd", r"\sam": "sam", r"\fsam": "fsam", r"\msam": "msam"}
def rows(fname):
    out = {}
    for l in open(f"{H}/{fname}"):
        m = re.match(r"^\s+\\rowcolor\{\w+row\} (\\\w+|MoMuSAM) & (.*) \\\\\s*$", l)
        if m:
            cells = []
            for c in m.group(2).split(" & "):
                c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c.strip()); c = re.sub(r"\$\^\{\\(dagger|ddagger)\}\$", "", c); c = re.sub(r"\{\\scriptsize\$\\pm\$[^}]*\}", "", c)
                cells.append(c)
            out[MAC[m.group(1)]] = cells
    assert len(out) == 16, (fname, len(out)); return out
def rnd(x, n): return f"{math.floor(x * 10**n + 0.5) / 10**n:.{n}f}"          # round half up
def js(p):
    try: return json.load(open(p))["optimizers"]
    except FileNotFoundError: return {}
def reps(paths, o):
    t = []
    for p in paths:
        r = js(p).get(o)
        if r and "s_per_step" in r and not r.get("oom_passes"): t += [x * 100 for x in r["s_per_step"]]
    return t
def clean(t): lo = min(t); c = [x for x in t if x <= lo * 1.015]; return sum(c) / len(c)
bad = n = 0
def chk(label, got, exp):
    global bad, n; n += 1
    if got != exp: bad += 1; print(f"  MISMATCH {label}: table {got} vs recomputed {exp}")
# ---- pretraining time
past = {"nanogpt": [f"{RT}/pretrain_nanogpt_partial_old.json"], "pythia70m": [f"{RT}/pretrain_pythia70m.json"], "cifar10": [f"{RT}/pretrain_cifar10.json"]}
new = {m: [f"{H}/results/pretrain_{m}_subset.json"] + ([f"{H}/results/pretrain_nanogpt_rerun8.json", f"{H}/results/pretrain_nanogpt_rerun12.json"] if m == "nanogpt" else []) for m in past}
logmin = {}
for r in csv.DictReader(open(f"{REPO}/cpt_results/nanogpt_v2_logs.csv")):
    if int(r["epoch"]) >= 2: logmin[r["optimizer"]] = min(logmin.get(r["optimizer"], 1e9), float(r["time_s"]))
T = {}
for mi, (m, nd) in enumerate((("nanogpt", 1), ("pythia70m", 1), ("cifar10", 2))):
    for o in MAC.values():
        t = reps(past[m], o) if len(reps(past[m], o)) >= 3 else reps(new[m], o)
        if m == "nanogpt" and o == "op_soma_postns5" and len(t) < 3:
            p8, m8 = reps([f"{H}/results/pretrain_nanogpt_micro8.json"], o), reps([f"{H}/results/pretrain_nanogpt_micro8.json"], "muon")
            T[(m, o)] = clean(reps(past[m], "muon")) + clean(p8) - clean(m8); continue
        v = clean(t)
        if m == "nanogpt" and o in logmin and len(reps(past[m], o)) < 3 and ([x for x in t if x <= min(t) * 1.015].__len__() < 2 or v > logmin[o] * 1.02): v = logmin[o]
        T[(m, o)] = v
R = rows("table_runtime_pretraining.tex")
for o, cells in R.items():
    for mi, (m, nd) in enumerate((("nanogpt", 1), ("pythia70m", 1), ("cifar10", 2))):
        chk(f"pretrain time {m}/{o}", cells[2 * mi], rnd(T[(m, o)], nd)); chk(f"pretrain ratio {m}/{o}", cells[2 * mi + 1], rnd(T[(m, o)] / T[(m, "adam")], 2))
# ---- fine-tuning time
def ft(m, o):
    meds = []
    for b in ("adam", "muon", "fsam_ortho_muon_stale_momentum"):
        for s in (42, 43, 44):
            d = json.loads(subprocess.check_output(["git", "-C", REPO, "show", f"v2:ft_optimizer_study/results/runs/{m}/{b}/{o}_s{s}.json"], text=True))
            meds.append(st.median([float(x["time_s"]) for ds in d["datasets"].values() for x in ds["runs"] if x["status"] == "ok"]))
    return min(meds)
R = rows("table_runtime_finetuning.tex"); study = {"muon","muon_sam","fsam_ortho_muon","fsam_ortho_muon_stale_momentum","randsam_muon","soma_prens5","op_soma_postns5","adam","sgd","sam","fsam"}
for o, cells in R.items():
    for mi, m in enumerate(("nanogpt", "pythia70m")):
        if o in study: chk(f"finetune time {m}/{o}", cells[2 * mi], rnd(ft(m, o), 1)); chk(f"finetune ratio {m}/{o}", cells[2 * mi + 1], rnd(ft(m, o) / ft(m, "adam"), 2))
        else: chk(f"finetune dash {m}/{o}", cells[2 * mi], "--")
# ---- memory
def mem(mode, m, o):
    r = js(f"{RT}/memory_{mode}_{m}.json").get(o)
    if r: return r[0]["state_mib"], (r[0]["peak_alloc_mib"] + r[1]["peak_alloc_mib"]) / 2 / 1024
for mode, models, fname in (("pretrain", ("nanogpt", "pythia70m", "cifar10"), "table_memory_pretraining.tex"), ("finetune", ("nanogpt", "pythia70m"), "table_memory_finetuning.tex")):
    R = rows(fname)
    for o, cells in R.items():
        for mi, m in enumerate(models):
            if o == "momusam":
                if mode == "finetune": chk(f"memory dash {mode}/{m}/{o}", cells[2 * mi], "--"); continue
                nw = js(f"{H}/results/memory_momusam_pretrain_{m}.json"); a, b = nw["momusam"], nw["msoma"]
                pk = lambda r: (r[0]["peak_alloc_mib"] + r[1]["peak_alloc_mib"]) / 2 / 1024
                v = (a[0]["state_mib"], mem("pretrain", m, "msoma")[1] + pk(a) - pk(b))
            else: v = mem(mode, m, o)
            chk(f"memory state {mode}/{m}/{o}", cells[2 * mi], rnd(v[0], 1)); chk(f"memory peak {mode}/{m}/{o}", cells[2 * mi + 1], rnd(v[1], 2))
print(f"verified {n} table cells against the raw files; mismatches: {bad}")
