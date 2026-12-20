"""Two LaTeX runtime tables (pretraining step cost, fine-tuning run cost) of the 15 optimizers, in the family-coloured style of the other tables.
Reads results/pretrain_{nanogpt,pythia70m,cifar10}.json and results/finetune_{nanogpt,pythia70m}.json (controlled benchmark, see README.md). Standard library only.
  python3 make_tables.py  ->  table_runtime_pretraining.tex, table_runtime_finetuning.tex"""
import json, os, statistics as st
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.abspath(__file__))
ROWS = [("muon", "muon", r"\muon"), ("muon", "muon_sam", r"\specsammuon"), ("muon", "fsam_ortho_muon", r"\fpsoma"), ("muon", "fsam_ortho_muon_stale_momentum", r"\soma"),
        ("muon", "randsam_muon", r"\randsammuon"), ("muon", "soma_prens5", r"\opsomapre"), ("muon", "op_soma_postns5", r"\opsomapost"), ("muon", "msoma", r"\msoma"),
        ("adam", "adam", r"\adamw"), ("adam", "sam_adam", r"\saw"), ("adam", "fsam_adam", r"\fsaw"),
        ("sgd", "sgd", r"\sgd"), ("sgd", "sam", r"\sam"), ("sgd", "fsam", r"\fsam"), ("sgd", "msam", r"\msam")]
q = lambda x, n: Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
PRE = r"""% Needs in the PREAMBLE:   \usepackage{booktabs}   \usepackage{graphicx}   \usepackage{xcolor}   \usepackage{colortbl}   and the paper's name macros (\muon, \soma, ...)
\makeatletter
\@ifundefined{rowcolor}{\PackageError{table}{Row colours need the colortbl package}{Add \string\usepackage{colortbl} (after xcolor) to the preamble.}}{}
\makeatother
\definecolor{adamrow}{RGB}{255,214,214}   % AdamW family (red)
\definecolor{sgdrow}{RGB}{208,226,247}    % SGD family   (blue)
\definecolor{muonrow}{RGB}{208,236,214}   % Muon family  (green)
"""


def load(kind, model):
    return json.load(open(f"{ROOT}/results/{kind}_{model}.json"))


def stats(vals, scale):
    v = [x * scale for x in vals]
    return st.mean(v), st.stdev(v)


def build(kind, models, key, scale, decs, unit_head, caption, label, title, out):
    data = {m: load(kind, m) for m, _ in models}
    S = {m: {o: stats(data[m]["optimizers"][o][key], scale[m]) for _, o, _ in ROWS} for m, _ in models}
    best = {m: min(q(S[m][o][0], decs[m]) for _, o, _ in ROWS) for m, _ in models}
    head1 = " & ".join(r"\multicolumn{2}{c}{%s}" % t for _, t in models)
    cm = "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(models)))
    head2 = " & ".join(f"{unit_head[m]} & $\\times$ \\adamw" for m, _ in models)
    rows = []
    for fam, o, mac in ROWS:
        cells = []
        for m, _ in models:
            mu, sd = S[m][o]; t = q(mu, decs[m]); rel = mu / S[m]["adam"][0]
            cells += [(f"\\textbf{{{t}}}" if t == best[m] else f"{t}") + f"{{\\scriptsize$\\pm$%s}}" % q(sd, decs[m]), f"{q(rel, 2)}"]
        rows.append(f"    \\rowcolor{{{fam}row}} {mac} & " + " & ".join(cells) + " \\\\")
    tex = (f"% {title}; row colour = base optimizer family. Values are hard-coded (controlled benchmark, results/*.json).\n" + PRE + "\n\\begin{table*}[t]\n  \\centering\n"
           f"  \\caption{{{caption}}}\n  \\label{{{label}}}\n  \\vspace{{2pt}}\n  \\resizebox{{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}}{{!}}{{%\n"
           f"  \\footnotesize\\setlength{{\\tabcolsep}}{{5pt}}\n  \\begin{{tabular}}{{l{'cc' * len(models)}}}\n    \\toprule\n    & {head1} \\\\\n    {cm}\n    Optimizer & {head2} \\\\\n    \\midrule\n"
           + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular}}\n\\end{table*}\n")
    open(f"{ROOT}/{out}", "w").write(tex)
    return data, S


if __name__ == "__main__":
    gpu = load("pretrain", "nanogpt")["gpu"]
    fams = "Row colour marks the base optimizer family: Muon (green), AdamW (red), SGD (blue)."
    build("pretrain", [("nanogpt", "FineWeb-Edu NanoGPT"), ("pythia70m", "FineWeb-Edu Pythia"), ("cifar10", "CIFAR-10 Airbench CNN")], "s_per_step",
          {"nanogpt": 100, "pythia70m": 100, "cifar10": 100}, {"nanogpt": 1, "pythia70m": 1, "cifar10": 2},
          {"nanogpt": "s / 100 steps", "pythia70m": "s / 100 steps", "cifar10": "s / 100 steps"},
          "Pretraining runtime of the optimizers: seconds per 100 optimizer steps (one epoch in our setup), measured in a controlled benchmark with the actual training code on fixed "
          "synthetic batches (data loading excluded) on a dedicated %s GPU. Mean $\\pm$ std over 6 timings (3 repeats in each of 2 passes, the second pass in reversed optimizer order); "
          "$\\times$ AdamW is the ratio of the mean times; bold indicates the lowest time per dataset. %s" % (gpu, fams),
          "tab:runtime-pretraining", "Pretraining runtime", "table_runtime_pretraining.tex")
    build("finetune", [("nanogpt", "FineWeb-Edu NanoGPT"), ("pythia70m", "FineWeb-Edu Pythia")], "s_per_run", {"nanogpt": 1, "pythia70m": 1}, {"nanogpt": 1, "pythia70m": 1},
          {"nanogpt": "s / run", "pythia70m": "s / run"},
          "Fine-tuning runtime of the optimizers: seconds for one fine-tuning run of 64 optimizer steps (batch of 64 sequences of 512 tokens in 2 micro-batches, clipping, warm-up and cosine "
          "schedule; evaluation not included), measured with the actual fine-tuning code on synthetic tokens on a dedicated %s GPU. Mean $\\pm$ std over 6 timings (3 repeats in each of 2 passes, "
          "the second pass in reversed optimizer order); $\\times$ AdamW is the ratio of the mean times; bold indicates the lowest time per dataset. %s" % (gpu, fams),
          "tab:runtime-finetuning", "Fine-tuning runtime", "table_runtime_finetuning.tex")
    print("tables written")
