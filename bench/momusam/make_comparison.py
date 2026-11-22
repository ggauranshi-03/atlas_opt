"""Pretraining table with MoMuSAM added to the 15 optimizers of /home/anant/atlas_opt/cpt_results/table_pretraining_cpt_15opt.tex.

Sources (all read-only):
  nanoGPT   /home/anant/atlas_opt/cpt_results/nanogpt_v2_logs.csv             (epoch 15)
  Pythia    /home/anant/atlas_opt/cpt_results/pythia70m_v2_logs.csv           (epoch 14)
  CIFAR-10  /home/anant/atlas_opt/artifacts/logs/cifar10_v2_logs.csv (11 optimizers) + cpt_results/cifar10_v2_logs.csv (msoma, msam, sam_adam, fsam_adam)   (epoch 7)
  MoMuSAM   results/final/<experiment_id>_logs.csv of this folder
Same aggregation as the existing table: last epoch, mean +- sample standard deviation (n-1) over seeds 42/43/44, round half up; bold = best value of a
column among the shown rows (highest val acc, lowest ppl / ce; training loss is not bolded), exactly as in the existing table.

The 15 existing rows are RECOMPUTED from the logs and compared with the hard-coded table first (any difference is reported), so a wrong aggregation cannot go unnoticed.
  python3 make_comparison.py   ->   table_pretraining_16opt_momusam.tex, momusam_paired_differences.txt
"""
import csv, math, os, re, statistics as st, sys
from decimal import Decimal, ROUND_HALF_UP

REPO, HERE = "/home/anant/atlas_opt", os.path.dirname(os.path.abspath(__file__))
OLD_TABLE = f"{REPO}/cpt_results/table_pretraining_cpt_15opt.tex"
SEEDS = [42, 43, 44]
ROWS = [("adam", r"\adamw"), ("sgd", r"\sgd"), ("muon", r"\muon"), ("sam", r"\sam"), ("fsam", r"\fsam"), ("muon_sam", r"\specsammuon"), ("fsam_ortho_muon", r"\fpsoma"),
        ("fsam_ortho_muon_stale_momentum", r"\soma"), ("randsam_muon", r"\randsammuon"), ("soma_prens5", r"\opsomapre"), ("op_soma_postns5", r"\opsomapost"),
        ("msoma", "MSOMA"), ("momusam", "MoMuSAM"), ("msam", "MSAM"), ("sam_adam", "SAW"), ("fsam_adam", "FSAW")]
MODELS = [("nanogpt", 15, [f"{REPO}/cpt_results/nanogpt_v2_logs.csv"], "val_perplexity", "nanoGPT (GPT-2 small)"),
          ("pythia70m", 14, [f"{REPO}/cpt_results/pythia70m_v2_logs.csv"], "val_perplexity", "Pythia-70M"),
          ("cifar10", 7, [f"{REPO}/artifacts/logs/cifar10_v2_logs.csv", f"{REPO}/cpt_results/cifar10_v2_logs.csv"], "val_loss", "CIFAR-10 CNN")]
FINAL_IDS = {"nanogpt": "nanogpt_v2", "pythia70m": "pythia70m_v2", "cifar10": "cifar10_v2"}
COLS = [("train_loss", 3), ("val_accuracy", 2), None]       # third column: ppl (LM) or val ce (CNN), 2 resp. 3 decimals
HIGHER_BETTER = {1}


def q(x, n):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def load(paths, epochs):
    d = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, newline="")):
            if int(r["epoch"]) == epochs:
                d.setdefault(r["optimizer"], {})[int(r["seed"])] = r
    return d


data = {}
for m, ep, paths, third, _ in MODELS:
    d = load(paths, ep)
    mo = load([f"{HERE}/results/final/{FINAL_IDS[m]}_logs.csv"], ep).get("momusam", {})
    if mo:
        d["momusam"] = mo
    data[m] = d


def stats(m, opt):
    third = next(t for mm, _, _, t, _ in MODELS if mm == m)
    cols = [("train_loss", 3), ("val_accuracy", 2), (third, 3 if m == "cifar10" else 2)]
    rows = data[m].get(opt, {})
    if sorted(rows) != SEEDS:
        return None
    out = []
    for k, nd in cols:
        # CIFAR-10 last column is exp(validation cross-entropy) of each seed (as the caption of the existing table says), the LM columns are the logged values
        v = [math.exp(float(rows[s][k])) if (m == "cifar10" and k == "val_loss") else float(rows[s][k]) for s in SEEDS]
        out.append((st.mean(v), st.stdev(v), nd))
    return out


# ------------------------------------------------ 1. recompute the existing 15 rows and compare with the hard-coded table
old = {}
for line in open(OLD_TABLE):
    mt = re.match(r"^\s+(\\\w+|[A-Za-z]+) & (.*) \\\\\s*$", line)
    if mt and mt.group(1) not in ("Optimizer",):
        old[mt.group(1)] = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c.strip()) for c in mt.group(2).split(" & ")]
bad = n = 0
for opt, mac in ROWS:
    if opt == "momusam":
        continue
    cells = []
    for m, *_ in MODELS:
        s = stats(m, opt)
        cells += [f"{q(mu, nd)}{{\\scriptsize$\\pm${q(sd, nd)}}}" for mu, sd, nd in s]
    for a, b in zip(cells, old[mac]):
        n += 1
        bad += a != b
        if a != b:
            print(f"  MISMATCH {opt}: recomputed {a}  vs table {b}")
print(f"[check] {n} cells of the 15 existing rows recomputed from the logs; mismatches with the hard-coded table: {bad}")
if bad:
    sys.exit("aggregation does not reproduce the existing table; not writing a new one")

# ------------------------------------------------ 2. the new table
have_mo = all(stats(m, "momusam") for m, *_ in MODELS)
rows = [(o, mac) for o, mac in ROWS if o != "momusam" or have_mo]
best = {}
for mi, (m, *_) in enumerate(MODELS):
    for ci in range(3):
        vals = {o: Decimal(q(stats(m, o)[ci][0], stats(m, o)[ci][2])) for o, _ in rows}
        best[(mi, ci)] = max(vals.values()) if ci in HIGHER_BETTER else min(vals.values())
        if ci == 0:
            best[(mi, ci)] = None                                # training loss is not bolded
lines = []
for o, mac in rows:
    cells = []
    for mi, (m, *_) in enumerate(MODELS):
        for ci, (mu, sd, nd) in enumerate(stats(m, o)):
            v = q(mu, nd)
            txt = f"{v}{{\\scriptsize$\\pm${q(sd, nd)}}}"
            if best[(mi, ci)] is not None and Decimal(v) == best[(mi, ci)]:
                txt = f"\\textbf{{{v}}}{{\\scriptsize$\\pm${q(sd, nd)}}}"
            cells.append(txt)
    lines.append(f"    {mac} & " + " & ".join(cells) + " \\\\")
n_opt = len(rows)
words = {15: "fifteen", 16: "sixteen"}[n_opt]
head = "\n".join(f"    & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{t}}}" for *_, t in MODELS) + " \\\\" for _ in [0])
tex = (f"% Pretraining results (last epoch; same sources and aggregation as table_pretraining_cpt_15opt.tex, MoMuSAM added from atlas_opt_momusam/results/final). Values are hard-coded; needs \\usepackage{{booktabs}} and \\usepackage{{graphicx}}.\n"
       "\\begin{table*}[t]\n  \\centering\n"
       f"  \\caption{{Pretraining results of the {words} optimizers after the last epoch (nanoGPT 15, Pythia-70M 14, CIFAR-10 CNN 7 epochs): training loss, validation\n"
       "  accuracy (\\%) and validation perplexity (for the CNN, the exponential of the validation cross-entropy (ce)). Mean $\\pm$ std over 3 seeds.}\n"
       "  \\label{tab:pretraining}\n  \\vspace{2pt}\n  \\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%\n  \\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
       "  \\begin{tabular}{lccccccccc}\n    \\toprule\n" + head + "\n    \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
       "    Optimizer & Train loss & Val acc (\\%) & Val ppl & Train loss & Val acc (\\%) & Val ppl & Train loss & Val acc (\\%) & Val ce \\\\\n    \\midrule\n"
       + "\n".join(lines) + "\n    \\bottomrule\n  \\end{tabular}}\n\\end{table*}\n")
out = f"{HERE}/table_pretraining_{'16opt_momusam' if have_mo else '15opt_check'}.tex"
open(out, "w").write(tex)
print("written", out)

# ------------------------------------------------ 3. paired (same seed) differences of MoMuSAM to its closest relatives
if have_mo:
    rep = ["Paired differences MoMuSAM - X at the last epoch (same seed = same data order); negative ppl / ce / train-loss difference and positive accuracy difference favour MoMuSAM.\n"]
    for m, ep, paths, third, label in MODELS:
        rep.append(f"{label} (epoch {ep})")
        for ref in ("muon", "msoma", "fsam_ortho_muon_stale_momentum", "adam"):
            for k in ("train_loss", "val_accuracy", third):
                f = (lambda x: math.exp(float(x))) if (m == "cifar10" and k == "val_loss") else float
                d = [f(data[m]["momusam"][s][k]) - f(data[m][ref][s][k]) for s in SEEDS]
                rep.append(f"  vs {ref:32s} {k:14s} per-seed diffs " + " ".join(f"{x:+.4f}" for x in d) + f"   mean {st.mean(d):+.4f}")
        rep.append("")
    open(f"{HERE}/momusam_paired_differences.txt", "w").write("\n".join(rep))
    print("written momusam_paired_differences.txt")
