"""Fine-tuning runtime of every optimizer: wall time of ONE 64-step fine-tuning run (batch 64 x 512 = 2 micro-batches of 32, 10% warm-up + cosine, clip 1.0) using the
fine-tuning function of ft_optimizer_study/ft_study.py (copied verbatim below) on synthetic tokens; evaluation is not included.   python bench_finetune.py <nanogpt|pythia70m>"""
import json, math, os, subprocess, sys
import common as C
import numpy as np, torch, yaml
sys.path.insert(0, os.path.join(C.REPO, "tools"))
import forgetting as F
from utils.helpers import build_model, make_optimizer, amp_context, device

CLOSURE = {"sam", "fsam", "muon_sam", "fsam_ortho_muon", "fsam_ortho_muon_stale_momentum", "randsam_muon", "soma_prens5", "op_soma_postns5",
           "msoma", "msam", "sam_adam", "fsam_adam", "op_soma_postns5_frob"}          # the first 8 are the closure set of ft_study.py; the last 4 are the optimizers added afterwards


def finetune(model, base, train, order, name, params, device):      # == ft_optimizer_study/ft_study.py: finetune()
    with torch.no_grad():
        for p, b in zip(model.parameters(), base):
            p.copy_(b)
    torch.manual_seed(F.DATA_SEED)
    opt, _ = make_optimizer(name, model, params, epochs=1, steps_per_epoch=F.FT_STEPS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, F.lr_lambda)
    model.train()
    curve = []
    for step in range(F.FT_STEPS):
        def closure():
            opt.zero_grad()
            total = 0.0
            for j in range(0, F.FT_BATCH, F.FT_MICRO):
                ids = train[order[step, j:j + F.FT_MICRO]].to(device, dtype=torch.long)
                with amp_context(model):
                    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
                (loss * (F.FT_MICRO / F.FT_BATCH)).backward()
                total += loss.item() * F.FT_MICRO / F.FT_BATCH
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            return torch.tensor(total)
        if name in CLOSURE:
            loss = opt.step(closure)
        else:
            loss = closure()
            opt.step()
        sched.step()
        curve.append(float(loss))
    return curve


model_key = sys.argv[1]
SEED = int(os.environ.get("BENCH_SEED", "42"))      # seed of the AdamW-pretrained base checkpoint (42, 43, 44), as in the fine-tuning study
_lock = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results") + f"/finetune_{model_key}_s{SEED}.lock"      # one process per model (the nanoGPT run was moved to another GPU to save time)
try:
    os.close(os.open(_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
except FileExistsError:
    print("another process already runs this benchmark; exiting", flush=True); os._exit(0)
def load_ckpt(model, ckpt):
    """Time and memory do not depend on the weight VALUES. If the pretrained checkpoint is available (BENCH_CKPT_DIR) it is loaded, as in the original runs; otherwise the random initialisation is used."""
    p = os.path.join(os.environ.get("BENCH_CKPT_DIR", "checkpoints"), ckpt)
    if os.path.exists(p):
        model.load_state_dict(torch.load(p, map_location=device, weights_only=True))
    else:
        print(f"[note] checkpoint {p} not found -> random initialisation (does not change time / memory)", flush=True)


cfg = C.load_cfg(model_key)
model, _, _ = build_model(cfg, device)
ckpt = {"nanogpt": f"nanogpt_v2_adam_seed{SEED}_epoch15.pt", "pythia70m": f"pythia70m_v2_adam_seed{SEED}_epoch14.pt"}[model_key]
load_ckpt(model, ckpt); model = model.float()
base = [p.detach().clone() for p in model.parameters()]
vocab = model.config.vocab_size
train = torch.randint(0, vocab, (F.FT_STEPS * F.FT_BATCH, F.SEQ)); order = torch.randperm(train.shape[0], generator=torch.Generator().manual_seed(F.DATA_SEED)).view(F.FT_STEPS, F.FT_BATCH)
res = {"model": model_key, "seed": SEED, "ft_steps": F.FT_STEPS, "batch": F.FT_BATCH, "micro": F.FT_MICRO, "repeats_per_pass": 3, "passes": 2, "evaluation_included": False, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "optimizers": {}}
STUDY = ["adam", "sgd", "muon", "sam", "fsam", "muon_sam", "fsam_ortho_muon", "fsam_ortho_muon_stale_momentum", "randsam_muon", "soma_prens5", "op_soma_postns5"]
LR_GRIDS = json.load(open(os.path.join(C.REPO, "ft_optimizer_study", "results", "lr_grids.json")))[model_key]
PARENT = {"op_soma_postns5_frob": "op_soma_postns5", "msam": "sgd", "sam_adam": "adam", "fsam_adam": "adam", "msoma": "muon"}
OLD_CFG = yaml.safe_load(open(os.path.join(C.REPO, f"configs/tuned_backup_pre_muonstudy/{model_key}_v2.yaml")))["optimizers"]


def ft_entry(name):
    e = dict(OLD_CFG[name] if name in STUDY else (OLD_CFG[PARENT[name]] if name == "op_soma_postns5_frob" else cfg["optimizers"][name]))   # frob variant: same settings as op_soma_postns5 of the study
    e["lr"] = LR_GRIDS[name if name in STUDY else PARENT[name]]["best_lr"]
    if "adam_lr" in e: e["adam_lr"] = e["lr"] / 25.0            # same as ft_study.ft_params
    return e


def run_one(name, p):
    e = ft_entry(name)
    g0 = C.gpu_state(); finetune(model, base, train, order, name, e, device)        # warm-up run (not timed)
    times, fin = [], []
    for _ in range(3):
        torch.cuda.synchronize(); t0 = __import__("time").time()
        curve = finetune(model, base, train, order, name, e, device)
        torch.cuda.synchronize(); times.append(__import__("time").time() - t0); fin.append(all(math.isfinite(x) for x in curve))
    r = res["optimizers"].setdefault(name, {"s_per_run": [], "pass": [], "finite": [], "gpu_samples": []})
    r["s_per_run"] += times; r["pass"] += [p] * len(times); r["finite"] += fin; r["gpu_samples"].append({"before": g0, "after": C.gpu_state()})
    print(f"  pass {p} {name:32s} s/run {[round(x, 2) for x in times]} finite {fin} gpu {r['gpu_samples'][-1]['after']}", flush=True)
    torch.cuda.empty_cache(); C.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results") + f"/finetune_{model_key}_s{SEED}.json", res)


for p, opt_order in enumerate((0, 1)):      # pass 0: table order, pass 1: reversed order
    for name in os.environ.get("BENCH_ONLY", ",".join(STUDY)).split(","):
        run_one(name, p)
print("DONE", flush=True); os._exit(0)
