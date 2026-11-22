"""LaTeX table of INT4-AWQ PTQ on FineWeb-Edu for the 15 optimizers (new checkpoints), nanoGPT and Pythia-70M.
Reads ptq_results/<model>_v2/<opt>_seed<s>.json; per training seed: FP ppl, INT4 ppl (= mean of the 3 calibration seeds) and delta % = (INT4-FP)/FP*100;
then mean and sample sd over the 3 training seeds; exact half-up rounding; bold = lowest in column (ties all bold).
  python ptq_results/make_ptq_table.py          -> ptq_results/table_ptq_fineweb_15opt.tex"""
import json, os, statistics as st
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.abspath(__file__))
ROWS = [("adam", "AdamW"), ("sgd", "SGD"), ("muon", "Muon"), ("sam", "SAM"), ("fsam", "FSAM"), ("muon_sam", "SpecSAM-Muon"), ("fsam_ortho_muon", "FP-SOMA"),
        ("fsam_ortho_muon_stale_momentum", "SOMA"), ("randsam_muon", "RandSAM-Muon"), ("soma_prens5", "SOMA-PreNS5"), ("op_soma_postns5", "OP-SOMA-PostNS5"),
        ("msoma", "MSOMA"), ("msam", "MSAM"), ("sam_adam", "SAW"), ("fsam_adam", "FSAW")]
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


V = {n: stats("nanogpt", o) + stats("pythia70m", o) for o, n in ROWS}
best = [min(q(V[n][c][0]) for n, _ in [(n, 0) for _, n in ROWS]) for c in range(6)]
def cell(n, c):
    mu, sd = V[n][c]; m = q(mu); txt = f"{m:+}" if c in (2, 5) else f"{m}"
    return (f"\\textbf{{{txt}}}" if m == best[c] else txt) + f"{{\\scriptsize$\\pm$%s}}" % q(sd)
rows = "\n".join(f"    {n} & " + " & ".join(cell(n, c) for c in range(6)) + " \\\\" for _, n in ROWS)
tex = r"""% INT4 post-training quantization on FineWeb-Edu (continued-pretraining checkpoints, 15 optimizers). Values are hard-coded; needs \usepackage{booktabs} and \usepackage{graphicx}.
\begin{table*}[t]
  \centering
  \caption{INT4 post-training quantization of models pretrained with different optimizers. Held-out FineWeb-Edu perplexity (lower is better) of the
  full-precision model (FP) and of the 4-bit AWQ model (INT4), and the relative change $\Delta\%$ from FP to INT4. AWQ uses 4-bit weights with group size 128 for the
  linear layers of the transformer blocks; embeddings and output head stay in full precision. Mean $\pm$ std over 3 pretraining seeds (each INT4 value is the
  mean of 3 calibration seeds); bold: lowest in column.}
  \label{tab:ptq-fineweb}
  \vspace{2pt}
  \resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%
  \footnotesize\setlength{\tabcolsep}{5pt}
  \begin{tabular}{lcccccc}
    \toprule
    & \multicolumn{3}{c}{nanoGPT (GPT-2 small)} & \multicolumn{3}{c}{Pythia-70M} \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}
    Optimizer & FP & INT4 & $\Delta\%$ & FP & INT4 & $\Delta\%$ \\
    \midrule
""" + rows + r"""
    \bottomrule
  \end{tabular}}
\end{table*}
"""
open(f"{ROOT}/table_ptq_fineweb_15opt.tex", "w").write(tex)
print(tex)
