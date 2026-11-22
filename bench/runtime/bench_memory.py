"""Memory benchmark of every optimizer (the 15 of the paper + the Frobenius variant) on the REAL training / fine-tuning loops.

mode 'pretrain': utils.helpers.train_epoch (micro-batching, closures, clipping) on fixed synthetic batches with the real batch size / accumulation of the continued-pretraining runs.
mode 'finetune': the fine-tuning function of ft_optimizer_study/ft_study.py (batch 64 x 512 in 2 micro-batches of 32) on synthetic tokens (the 'base' parameter copy of the study is kept on the GPU, as in the study).
Measured per optimizer (all in bytes, converted for the table):
  * peak torch.cuda.max_memory_allocated over optimizer creation + the steps (includes weights, gradients, activations, optimizer state and temporaries),
  * optimizer state: all tensors in opt.state and opt.base_optimizer.state, de-duplicated by storage, after the last step,
  * an accounting check: memory_allocated() after the last step minus (weights + buffers + gradients + optimizer state + harness tensors) must be ~0.
Every optimizer is measured twice (table order, then reversed order) to show that the numbers do not depend on the order.   python bench_memory.py <pretrain|finetune> <nanogpt|pythia70m|cifar10>"""
import gc, itertools, json, os, subprocess, sys, time
import common as C
import torch, torch.nn as nn, yaml
sys.path.insert(0, os.path.join(C.REPO, "tools"))
import forgetting as F
from utils.helpers import build_model, make_optimizer, train_epoch, amp_context, device

mode, model_key = sys.argv[1], sys.argv[2]
OPTS = C.OPTS + ["op_soma_postns5_frob"]
cfg = C.load_cfg(model_key); exp = cfg["experiment"]; task = exp.get("task_type", "causal_lm")
cfg["optimizers"]["op_soma_postns5_frob"] = dict(cfg["optimizers"]["op_soma_postns5"], optimizer="op_soma_postns5_frob")
STEP_WARM, STEP_MEAS = 2, 3
free = torch.cuda.mem_get_info()[0] / 2**30
assert free > 30 or model_key == "cifar10", f"only {free:.0f} GiB free on this GPU"


def storage_bytes(t):
    s = t.untyped_storage(); return s.data_ptr(), s.nbytes()


def uniq(tensors):
    d = {}
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            k, n = storage_bytes(t); d[k] = n
    return sum(d.values())


def walk(o, out, seen):
    if id(o) in seen: return
    seen.add(id(o))
    if isinstance(o, torch.Tensor): out.append(o)
    elif isinstance(o, dict):
        for v in o.values(): walk(v, out, seen)
    elif isinstance(o, (list, tuple)):
        for v in o: walk(v, out, seen)


def state_tensors(opt):
    out, seen = [], set()
    for o in (opt, getattr(opt, "base_optimizer", None)):
        if o is not None: walk(o.state, out, seen)          # o.state itself (a persistent object): ids of temporaries must not be used in `seen` (they get reused)
    return out


def load_ckpt(model, ckpt):
    """Time and memory do not depend on the weight VALUES. If the pretrained checkpoint is available (BENCH_CKPT_DIR) it is loaded, as in the original runs; otherwise the random initialisation is used."""
    p = os.path.join(os.environ.get("BENCH_CKPT_DIR", "checkpoints"), ckpt)
    if os.path.exists(p):
        model.load_state_dict(torch.load(p, map_location=device, weights_only=True))
    else:
        print(f"[note] checkpoint {p} not found -> random initialisation (does not change time / memory)", flush=True)


MiB = 2 ** 20
model, task_type, _ = build_model(cfg, device)
if mode == "finetune":
    ckpt = {"nanogpt": "nanogpt_v2_adam_seed42_epoch15.pt", "pythia70m": "pythia70m_v2_adam_seed42_epoch14.pt"}[model_key]
    load_ckpt(model, ckpt); model = model.float()
base_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
res = {"mode": mode, "model": model_key, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "n_params": sum(p.numel() for p in model.parameters()), "optimizers": {}}

if mode == "pretrain":
    bs = cfg.get("batch_size", exp.get("batch_size", 16)); ga = cfg.get("grad_acc", exp.get("grad_acc", 4))
    if task_type == "image_classification":
        batch = {"image": torch.randn(bs, 3, 32, 32, device=device), "label": torch.randint(0, 10, (bs,), device=device)}
    else:
        ids = torch.randint(0, model.config.vocab_size, (bs, 512), device=device); batch = {"input_ids": ids, "labels": ids.clone()}
    harness = uniq(list(batch.values())); res.update(batch_size=bs, grad_acc=ga, steps_warm=STEP_WARM, steps_measured=STEP_MEAS)
else:
    STUDY = ["adam", "sgd", "muon", "sam", "fsam", "muon_sam", "fsam_ortho_muon", "fsam_ortho_muon_stale_momentum", "randsam_muon", "soma_prens5", "op_soma_postns5"]
    LR = json.load(open(os.path.join(C.REPO, "ft_optimizer_study", "results", "lr_grids.json")))[model_key]
    PARENT = {"op_soma_postns5_frob": "op_soma_postns5", "msam": "sgd", "sam_adam": "adam", "fsam_adam": "adam", "msoma": "muon"}
    OLD = yaml.safe_load(open(os.path.join(C.REPO, f"configs/tuned_backup_pre_muonstudy/{model_key}_v2.yaml")))["optimizers"]
    train = torch.randint(0, model.config.vocab_size, (F.FT_STEPS * F.FT_BATCH, F.SEQ)); order = torch.randperm(train.shape[0], generator=torch.Generator().manual_seed(F.DATA_SEED)).view(F.FT_STEPS, F.FT_BATCH)
    CLOSURE = {"sam", "fsam", "muon_sam", "fsam_ortho_muon", "fsam_ortho_muon_stale_momentum", "randsam_muon", "soma_prens5", "op_soma_postns5", "msoma", "msam", "sam_adam", "fsam_adam", "op_soma_postns5_frob"}
    def ft_entry(name):
        e = dict(OLD[name] if name in STUDY else (OLD["op_soma_postns5"] if name == "op_soma_postns5_frob" else cfg["optimizers"][name]))
        e["lr"] = LR[name if name in STUDY else PARENT[name]]["best_lr"]
        if "adam_lr" in e: e["adam_lr"] = e["lr"] / 25.0
        return e
    harness = 0


def measure(name, n_steps_ft):
    model.load_state_dict(base_cpu); model.train(); model.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
    p_bytes = uniq(list(model.parameters())); b_bytes = uniq(list(model.buffers()))
    extra = harness; base = None
    if mode == "finetune":
        base = [p.detach().clone() for p in model.parameters()]; extra = uniq(base) + 0
    alloc0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    pre_unacc = alloc0 - (p_bytes + b_bytes + extra)          # allocated memory that exists before any optimizer (not weights / buffers / harness tensors)
    if mode == "pretrain":
        opt, _ = make_optimizer(name, model, C.params_for(name, cfg["optimizers"], task_type), epochs=1, steps_per_epoch=100)
        it = itertools.repeat(batch); crit = nn.CrossEntropyLoss()
        train_epoch(model, opt, crit, it, task_type, grad_acc=ga, steps_per_epoch=STEP_WARM)
        train_epoch(model, opt, crit, it, task_type, grad_acc=ga, steps_per_epoch=STEP_MEAS)
    else:
        e = ft_entry(name); F.FT_STEPS = n_steps_ft
        opt, _ = make_optimizer(name, model, e, epochs=1, steps_per_epoch=F.FT_STEPS)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, F.lr_lambda); torch.manual_seed(F.DATA_SEED); model.train()
        for step in range(F.FT_STEPS):
            def closure():
                opt.zero_grad(); total = 0.0
                for j in range(0, F.FT_BATCH, F.FT_MICRO):
                    ids = train[order[step, j:j + F.FT_MICRO]].to(device, dtype=torch.long)
                    with amp_context(model): loss = model(input_ids=ids, labels=ids, use_cache=False).loss
                    (loss * (F.FT_MICRO / F.FT_BATCH)).backward(); total += loss.item() * F.FT_MICRO / F.FT_BATCH
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                return torch.tensor(total)
            if name in CLOSURE: opt.step(closure)
            else: closure(); opt.step()
            sched.step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(); after = torch.cuda.memory_allocated()
    st = uniq(state_tensors(opt)); gr = uniq([p.grad for p in model.parameters() if p.grad is not None])
    unacc = after - (p_bytes + b_bytes + gr + st + extra)
    r = dict(peak_alloc_mib=peak / MiB, peak_over_start_mib=(peak - alloc0) / MiB, state_mib=st / MiB, state_over_params=st / p_bytes, params_mib=p_bytes / MiB, buffers_mib=b_bytes / MiB,
             grads_mib=gr / MiB, harness_mib=extra / MiB, allocated_after_mib=after / MiB, unaccounted_mib=unacc / MiB, unaccounted_before_optimizer_mib=pre_unacc / MiB, unaccounted_due_to_optimizer_mib=(unacc - pre_unacc) / MiB, n_state_tensors=len(state_tensors(opt)))
    r["accounting_ok"] = abs(r["unaccounted_due_to_optimizer_mib"]) <= max(16.0, 0.02 * r["state_mib"])
    del opt, base; gc.collect(); torch.cuda.empty_cache()
    return r


# one untimed forward/backward step first, so that fixed library workspaces (cuBLAS / cuDNN) exist before the first measurement
if mode == "pretrain":
    _o, _ = make_optimizer("sgd", model, C.params_for("sgd", cfg["optimizers"], task_type), epochs=1, steps_per_epoch=100)
    train_epoch(model, _o, nn.CrossEntropyLoss(), itertools.repeat(batch), task_type, grad_acc=ga, steps_per_epoch=1); del _o
else:
    _ids = train[:F.FT_MICRO].to(device, dtype=torch.long)
    with amp_context(model): model(input_ids=_ids, labels=_ids, use_cache=False).loss.backward()
    del _ids
model.zero_grad(set_to_none=True); model.load_state_dict(base_cpu); gc.collect(); torch.cuda.empty_cache()
for p, order_ in enumerate((OPTS, OPTS[::-1])):
    for name in order_:
        r = measure(name, F.FT_STEPS if (mode == "finetune" and p == 0) else 12 if mode == "finetune" else 0)
        assert r["accounting_ok"], f"memory accounting does not close for {name}: {r}"
        r["pass"] = p; res["optimizers"].setdefault(name, []).append(r)
        print(f"  pass {p} {name:32s} peak {r['peak_alloc_mib']/1024:7.3f} GiB | state {r['state_mib']:9.1f} MiB ({r['state_over_params']:.2f}x params) | unaccounted before opt {r['unaccounted_before_optimizer_mib']:7.2f}, due to opt {r['unaccounted_due_to_optimizer_mib']:7.2f} MiB", flush=True)
        C.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results") + f"/memory_{mode}_{model_key}.json", res)
print("DONE", flush=True); os._exit(0)
