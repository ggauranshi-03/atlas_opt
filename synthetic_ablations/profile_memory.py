"""CPU memory profile of every paper optimizer on the nonlinear heavy-tailed problem.

For each optimizer this runs ONE configuration (one alpha, one rho, all seeds of the config)
and reports, from torch.profiler's CPU allocator events (profile_memory=True):

  params_kb         bytes of the trainable weights W (all layers, all seeds) -- the unit "P"
  state_kb          persistent optimizer state alive between steps (momentum, Adam moments,
                    friendly EMA, stored stale gradient / stale update ...), deduplicated by storage
  step_peak_kb      peak extra memory allocated inside one steady-state Engine.step (above what
                    was alive when the step started): perturbation, perturbed weights, autograd
                    graph, NS5 temporaries, new state buffers before the old ones are freed
  step_net_kb       memory still held after the step minus before (0 in steady state = no leak)
  opt_total_kb      params + state + step peak = optimizer-side high-water mark
  run_peak_kb       peak over a full run_variant() call (all steps, incl. logging/metrics)
  oracle_calls      gradient evaluations per steady-state step

Usage:
  python -m synthetic_ablations.profile_memory --tag after
  python -m synthetic_ablations.profile_memory --tag after --alpha 1.1 --rho 0.05
"""
import argparse
import csv
import json
import math
import warnings
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from .algorithms import SPEC_BY_NAME, Engine, OptimizerState
from .experiment import PACKAGE_DIR, _problem, load_config
from .noise import Oracle
from .runner import run_variant

# paper name -> (code name, frobenius mode, config overrides)
PAPER_OPTIMIZERS = [
    ("SGD", "sgd", None, {}),
    ("SAM", "sam-sgd", "global", {}),
    ("F-SAM", "friendly-sam-sgd", "global", {}),
    ("MSAM", "msam", "global", {"optim.sgd_momentum": 0.9, "optim.lr.sgd": 0.1}),
    ("AdamW", "adam", None, {}),
    ("SAW", "sam-adam", "global", {}),
    ("FSAW", "friendly-sam-adam", "global", {}),
    ("Muon", "muon", None, {}),
    ("SSM", "full-spectral-sam-muon", None, {}),
    ("RSM", "random-sam-muon", "global", {}),
    ("FP-SOMA", "spectral-friendly-sam-muon", None, {}),
    ("SOMA", "stale-momentum-friendly-spectral-sam-muon", None, {}),
    ("OP-SOMA (pre)", "op-soma-prens5", None, {}),
    ("OP-SOMA (post)", "op-soma-postns5", None, {}),
    ("MSOMA", "msoma", "global", {}),
    ("MoMuSAM", "momusam", "global", {}),
]


def _override(cfg, overrides):
    for dotted, value in overrides.items():
        node = cfg
        *path, leaf = dotted.split(".")
        for key in path:
            node = node[key]
        node[leaf] = value


def _memory_trace(prof):
    """Signed allocation sizes (bytes) of every CPU allocator event, in time order."""
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
    events.sort(key=lambda e: e.start_ns())
    return [e.nbytes() for e in events]


def _peak_and_net(trace):
    current = peak = 0
    for nbytes in trace:
        current += nbytes
        peak = max(peak, current)
    return peak, current


def _tensor_bytes(obj, seen):
    total = 0
    if isinstance(obj, torch.Tensor):
        storage = obj.untyped_storage()
        key = storage.data_ptr()
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            total += _tensor_bytes(item, seen)
    return total


def state_bytes(state, Ws):
    seen = {w.untyped_storage().data_ptr() for w in Ws}   # never count the weights themselves
    return sum(_tensor_bytes(v, seen) for v in vars(state).values())


def new_state(engine, Ws):
    make = getattr(engine, "new_state", None)
    return make(Ws) if make else OptimizerState(Ws)


def profile_one(cfg, name, mode, alpha, rho, warmup, run_steps):
    spec = SPEC_BY_NAME[name]
    problem = _problem(cfg)
    S = int(cfg["run"]["seeds"])
    rho = rho if spec.is_sam else None
    lr = float(cfg["optim"]["lr"][spec.outer])

    noise_gen = torch.Generator().manual_seed(11)
    dir_gen = torch.Generator().manual_seed(97_531)
    Ws = [w.unsqueeze(0).repeat(S, 1, 1).clone() for w in problem.init]
    oracle = Oracle(problem, cfg["noise"], S, alpha, noise_gen, Ws[0].dtype)
    engine = Engine(spec, mode, rho, cfg, clip_reference=1.0, direction_generator=dir_gen)
    state = new_state(engine, Ws)
    for _ in range(warmup):                       # reach steady state (stale buffers populated)
        engine.step(Ws, state, oracle, oracle.draw(), lr)

    params = sum(w.untyped_storage().nbytes() for w in Ws)
    persistent = state_bytes(state, Ws)
    sample = oracle.draw()
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        _, _, calls = engine.step(Ws, state, oracle, sample, lr)
    step_peak, step_net = _peak_and_net(_memory_trace(prof))

    run_cfg = json.loads(json.dumps(cfg))
    run_cfg["run"]["steps"] = run_steps
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        run_variant(spec, mode, alpha, rho, lr, problem, run_cfg)
    run_peak, _ = _peak_and_net(_memory_trace(prof))

    kb = 1024.0
    return dict(params_kb=params / kb, state_kb=persistent / kb, state_P=persistent / params,
                step_peak_kb=step_peak / kb, step_net_kb=step_net / kb,
                opt_total_kb=(params + persistent + step_peak) / kb,
                opt_total_P=(params + persistent + step_peak) / params,
                run_peak_kb=run_peak / kb, oracle_calls=calls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nn_anisotropic_frob_run.yaml")
    parser.add_argument("--alpha", type=float, default=1.6)
    parser.add_argument("--rho", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=3)
    # Memory is periodic in steady state (same allocations every step, logging every log_every
    # steps), so a short run covering a few logging records has the same peak as the full run.
    # Profiling all 500 steps is avoided: the profiler's own event store grows to many GB.
    parser.add_argument("--run-steps", type=int, default=20)
    parser.add_argument("--tag", default="current")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)

    out_dir = PACKAGE_DIR / "results" / "memory_profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for paper, name, mode, overrides in PAPER_OPTIMIZERS:
        cfg = load_config(args.config)
        _override(cfg, overrides)
        row = dict(optimizer=paper, algorithm=name, mode=mode or "", alpha=args.alpha,
                   rho=args.rho if SPEC_BY_NAME[name].is_sam else math.nan)
        row.update(profile_one(cfg, name, mode, args.alpha, args.rho, args.warmup, args.run_steps))
        rows.append(row)
        print(f"{paper:15s} state={row['state_kb']:7.1f}KB ({row['state_P']:.1f}P)  "
              f"step_peak={row['step_peak_kb']:7.1f}KB  net={row['step_net_kb']:+6.1f}KB  "
              f"opt_total={row['opt_total_kb']:7.1f}KB ({row['opt_total_P']:.1f}P)  "
              f"run_peak={row['run_peak_kb']:8.1f}KB  calls={row['oracle_calls']}", flush=True)
    path = out_dir / f"memory_{args.tag}.csv"
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
