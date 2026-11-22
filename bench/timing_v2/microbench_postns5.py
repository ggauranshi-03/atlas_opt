"""Where does OP-SOMA-PostNS5's extra time per step come from? Times the components of its perturbation on the real matrix shapes (all matrices of one model, one step), on an
otherwise idle GPU: float64 NS5 (ns5_f64), projection (p_perp), exact operator norm (torch.linalg.matrix_norm(ord=2), float64), and Muon's own bf16 NS5 for reference."""
import sys, time, json
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime")); import common as C           # chdir + sys.path of the repository
import torch
from optimizers.soma_projected import ns5_f64, p_perp
from optimizers.muon import zeropower_via_newtonschulz5
dev = "cuda"
SHAPES = {"nanogpt": ([(768, 2304), (768, 768), (768, 3072), (3072, 768)], 12), "pythia70m": ([(512, 1536), (512, 512), (512, 2048), (2048, 512)], 6)}   # (shapes per layer, layers)
def timeit(fn, reps=5):
    fn(); torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    return min(ts)
res = {}
for m, (shapes, layers) in SHAPES.items():
    tot = {"ns5_f64": 0.0, "p_perp_f64": 0.0, "operator_norm_f64_svd": 0.0, "muon_ns5_bf16": 0.0}
    for (r, c) in shapes:
        z = torch.randn(r, c, device=dev, dtype=torch.float64); o = torch.randn(r, c, device=dev, dtype=torch.float64); g = torch.randn(r, c, device=dev, dtype=torch.float32)
        tot["ns5_f64"] += timeit(lambda: ns5_f64(z)) * layers
        tot["p_perp_f64"] += timeit(lambda: p_perp(o, z)) * layers
        tot["operator_norm_f64_svd"] += timeit(lambda: torch.linalg.matrix_norm(z, ord=2)) * layers
        tot["muon_ns5_bf16"] += timeit(lambda: zeropower_via_newtonschulz5(g, 5)) * layers
    res[m] = {k: round(v, 4) for k, v in tot.items()}
    print(m, "seconds per optimizer step, summed over all Muon matrices:", res[m], flush=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results") + "/microbench_postns5.json", "w"), indent=1)
