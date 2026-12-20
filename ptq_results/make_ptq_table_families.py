"""PTQ table (INT4 AWQ, FineWeb-Edu perplexity) in the family-coloured style of the pretraining table: rows grouped Muon family (green), AdamW family (red),
SGD family (blue), names = the paper's macros. Same numbers as table_ptq_fineweb_15opt.tex (from ptq_results/<model>_v2/<opt>_seed<s>.json).
  python ptq_results/make_ptq_table_families.py  ->  ptq_results/table_ptq_fineweb_families.tex"""
import json, os, statistics as st
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.abspath(__file__))
ROWS = [("muon", "muon", r"\muon"), ("muon", "muon_sam", r"\specsammuon"), ("muon", "fsam_ortho_muon", r"\fpsoma"), ("muon", "fsam_ortho_muon_stale_momentum", r"\soma"),
        ("muon", "randsam_muon", r"\randsammuon"), ("muon", "soma_prens5", r"\opsomapre"), ("muon", "op_soma_postns5", r"\opsomapost"), ("muon", "msoma", r"\msoma"),
        ("adam", "adam", r"\adamw"), ("adam", "sam_adam", r"\saw"), ("adam", "fsam_adam", r"\fsaw"),
        ("sgd", "sgd", r"\sgd"), ("sgd", "sam", r"\sam"), ("sgd", "fsam", r"\fsam"), ("sgd", "msam", r"\msam")]
q = lambda x: Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def stats(model, opt):
    fp, i4, dl = [], [], []
    for s in (42, 43, 44):
        rs = json.load(open(f"{ROOT}/{model}_v2/{opt}_seed{s}.json"))["rows"]
        assert all(r["status"] == "ok" for r in rs), (model, opt, s)
        f = [r["fineweb_ppl"] for r in rs if r["method"] == "fp"]; a = [r["fineweb_ppl"] for r in rs if r["method"] == "awq"]
        assert len(f) == 1 and len(a) == 3
        fp.append(f[0]); i4.append(st.mean(a)); dl.append((st.mean(a) - f[0]) / f[0] * 100)
    return [(st.mean(v), st.stdev(v)) for v in (fp, i4, dl)]


V = {o: stats("nanogpt", o) + stats("pythia70m", o) for _, o, _ in ROWS}
best = [min(q(V[o][c][0]) for _, o, _ in ROWS) for c in range(6)]
def cell(o, c):
    m = q(V[o][c][0]); txt = f"{m:+}" if c in (2, 5) else f"{m}"
    return (f"\\textbf{{{txt}}}" if m == best[c] else txt) + f"{{\\scriptsize$\\pm$%s}}" % q(V[o][c][1])
rows = "\n".join(f"    \\rowcolor{{{fam}row}} {mac} & " + " & ".join(cell(o, c) for c in range(6)) + " \\\\" for fam, o, mac in ROWS)
tex = r"""% INT4 post-training quantization on FineWeb-Edu (continued-pretraining checkpoints, 15 optimizers); row colour = base optimizer family. Values are hard-coded.
% Needs in the PREAMBLE:   \usepackage{booktabs}   \usepackage{graphicx}   \usepackage{xcolor}   \usepackage{colortbl}   and the paper's name macros (\muon, \soma, ...)
\makeatletter
\@ifundefined{rowcolor}{\PackageError{table}{Row colours need the colortbl package}{Add \string\usepackage{colortbl} (after xcolor) to the preamble.}}{}
\makeatother
\definecolor{adamrow}{RGB}{255,214,214}   % AdamW family (red)
\definecolor{sgdrow}{RGB}{208,226,247}    % SGD family   (blue)
\definecolor{muonrow}{RGB}{208,236,214}   % Muon family  (green)

\begin{table*}[t]
  \centering
  \caption{INT4 post-training quantization results on held-out FineWeb-Edu perplexity (lower is better), comparing full precision (FP) and 4-bit AWQ (INT4). Results show mean $\pm$ std over 3 pretraining seeds (INT4 averaged over 3 calibration seeds); bold indicates the lowest value per column. Row colour marks the base optimizer family: Muon (green), AdamW (red), SGD (blue).}
  \label{tab:ptq-fineweb}
  \vspace{2pt}
  \resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%
  \footnotesize\setlength{\tabcolsep}{5pt}
  \begin{tabular}{lcccccc}
    \toprule
    & \multicolumn{3}{c}{FineWeb-Edu NanoGPT} & \multicolumn{3}{c}{FineWeb-Edu Pythia} \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}
    Optimizer & FP & INT4 & $\Delta\%$ & FP & INT4 & $\Delta\%$ \\
    \midrule
""" + rows + r"""
    \bottomrule
  \end{tabular}}
\end{table*}
"""
open(f"{ROOT}/table_ptq_fineweb_families.tex", "w").write(tex)
print(tex)
