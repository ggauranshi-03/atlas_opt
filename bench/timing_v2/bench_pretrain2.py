"""Pretraining-step runtime of every optimizer: time per optimizer step with the real utils.helpers.train_epoch loop (micro-batching, closure / two passes,
gradient clipping, aux-AdamW ...) on synthetic fixed batches.   python bench_pretrain.py <nanogpt|pythia70m|cifar10>"""
import itertools, sys, time
import timing_common as C
import torch, torch.nn as nn
from utils.helpers import build_model, train_epoch, device
make_optimizer = C.make_optimizer

model_key = sys.argv[1]
cfg = C.load_cfg(model_key); exp = cfg["experiment"]; task = exp.get("task_type", "causal_lm")
bs = cfg.get("batch_size", exp.get("batch_size", 16)); ga = cfg.get("grad_acc", exp.get("grad_acc", 4))
import os
if os.environ.get('BENCH_MICRO'):      # same effective batch, smaller micro-batches (lower activation memory): bs x ga stays 16 x 32 = 512 sequences
    _mb = int(os.environ['BENCH_MICRO']); ga = ga * bs // _mb; bs = _mb
TAGSFX = os.environ.get('BENCH_TAG', '_subset')
_REPS = os.environ.get('BENCH_REPS')
model, task_type, _ = build_model(cfg, device)
base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}   # on the CPU: keeps the GPU footprint minimal
if task_type == "image_classification":
    batch = {"image": torch.randn(bs, 3, 32, 32, device=device), "label": torch.randint(0, 10, (bs,), device=device)}
    warm, steps, reps = 10, 30, 3
else:
    vocab = model.config.vocab_size; ids = torch.randint(0, vocab, (bs, 512), device=device)
    batch = {"input_ids": ids, "labels": ids.clone()}
    warm, steps, reps = 2, 6, 3
import os
SUBSET = [o for o in C.OPTS16 if o in os.environ.get('BENCH_ONLY', ','.join(C.OPTS16)).split(',')]   # run only the optimizers that no past clean run covers
if _REPS: reps = int(_REPS)      # more repeats: foreign load only adds time, so the fastest repeats give the uncontended time
print(f"{model_key}: batch {bs} x grad_acc {ga}, warm-up {warm} steps, {reps} x {steps} timed steps", flush=True)
res = {"model": model_key, "batch_size": bs, "grad_acc": ga, "steps_per_timing": steps, "repeats_per_pass": reps, "passes": 2, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "optimizers": {}}
def run_one(name, p):
    model.load_state_dict(base)
    opt, _ = make_optimizer(name, model, C.params_for(name, cfg["optimizers"], task_type), epochs=1, steps_per_epoch=100)
    it = itertools.repeat(batch); crit = nn.CrossEntropyLoss()
    torch.cuda.reset_peak_memory_stats(); g0 = C.gpu_state()
    train_epoch(model, opt, crit, it, task_type, grad_acc=ga, steps_per_epoch=warm)                       # warm-up (kernels, allocator)
    times, losses = [], []
    for _ in range(reps):
        torch.cuda.synchronize()
        loss, _, _, t = train_epoch(model, opt, crit, it, task_type, grad_acc=ga, steps_per_epoch=steps)
        torch.cuda.synchronize(); times.append(t / steps); losses.append(float(loss))
    r = res["optimizers"].setdefault(name, {"s_per_step": [], "pass": [], "final_mean_loss": [], "gpu_samples": []})
    r["s_per_step"] += times; r["pass"] += [p] * len(times); r["final_mean_loss"] += losses; r["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    r["gpu_samples"].append({"before": g0, "after": C.gpu_state()})
    print(f"  pass {p} {name:32s} s/step {[round(x, 4) for x in times]}  loss {losses[-1]:.3f}  peak {r['peak_mem_gib']} GiB  gpu {r['gpu_samples'][-1]['after']}", flush=True)
    del opt; torch.cuda.empty_cache()
    C.save(f"{C.OUT}/pretrain_{model_key}{TAGSFX}.json", res)


# GPU pre-warm (clocks / allocator): a few untimed AdamW steps
_o, _ = make_optimizer("adam", model, C.params_for("adam", cfg["optimizers"], task_type), epochs=1, steps_per_epoch=100)
train_epoch(model, _o, nn.CrossEntropyLoss(), itertools.repeat(batch), task_type, grad_acc=ga, steps_per_epoch=warm * 2); del _o
for p, order in enumerate((SUBSET, SUBSET[::-1])[:int(os.environ.get('BENCH_PASSES', '2'))]):      # pass 0: table order, pass 1: reversed order -> any order / clock effect is visible and averages out
    for name in order:
        try:
            run_one(name, p)
        except torch.cuda.OutOfMemoryError as e:   # the GPU's memory is shared with other users' idle servers
            print(f'  pass {p} {name}: CUDA OOM, skipped ({str(e)[:90]})', flush=True)
            res['optimizers'].setdefault(name, {}).setdefault('oom_passes', []).append(p); torch.cuda.empty_cache(); C.save(f'{C.OUT}/pretrain_{model_key}{TAGSFX}.json', res)
print("DONE", flush=True)
import os; os._exit(0)
