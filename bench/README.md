# ATLAS-opt: fine-tuning timing + memory benchmark (portable bundle)

Everything lives in `bench/` of this repository (branch `bench`); the benchmarks import the repo's own `optimizers/`, `utils/`, `tools/`, `configs/`.
- `bench/runtime/`    `bench_finetune.py` (wall time of one 64-step fine-tuning run), `bench_memory.py` (peak + optimizer-state memory, pretrain & finetune), `common.py`, `run_finetune_memory.sh`
- `bench/timing_v2/`  MoMuSAM-aware pretraining timing/memory, table generators
- `bench/momusam/`    MoMuSAM (paper Alg. 2): `momusam.py`, unit tests, tuning/final driver
- `ft_optimizer_study/results/lr_grids.json` (learning-rate grids of the fine-tuning study, read by the fine-tuning benchmarks)

Time and memory do not depend on weight VALUES, so the pretrained checkpoints are optional (`BENCH_CKPT_DIR=<dir with nanogpt_v2_adam_seed42_epoch15.pt ...>`); without them a random init is used and a note is printed.

## Setup (once)
    git clone <repo> && cd atlas_opt && git checkout bench
    python -m venv .venv && source .venv/bin/activate
    pip install torch            # build matching the CUDA version of the machine
    pip install -r requirements.txt
    nvidia-smi                   # pick a GPU nobody else uses; nanoGPT/Pythia memory runs need > 30 GB free
    python bench/momusam/test_momusam.py    # CPU sanity check, should end with ALL MoMuSAM TESTS PASSED

## Run (fine-tuning time + fine-tuning memory + pretraining memory)
    mkdir -p bench/runtime/logs
    GPU=0 PY=$(which python) nohup bash bench/runtime/run_finetune_memory.sh > bench/runtime/logs/all.log 2>&1 &
    tail -f bench/runtime/logs/status.log        # prints "ALL DONE" at the end
Results: `bench/runtime/results/finetune_<model>_s42.json` (s/run, 3 repeats x 2 passes), `bench/runtime/results/memory_{finetune,pretrain}_<model>.json`.
Quick smoke test of the timing: `cd bench/runtime; BENCH_ONLY=adam,muon python bench_finetune.py pythia70m`.
If a run crashes it leaves `bench/runtime/results/*.lock`; delete it before restarting.

## Rules for a clean measurement
- Exclusive GPU, otherwise time is inflated (report the fastest clean repeat; foreign load only adds time). Memory is deterministic.
- One process at a time. Do not run anything else on the host during the timing.

## MoMuSAM (optional, long: ~6 h on several GPUs)
    cd bench/momusam && python build_main.py && python test_momusam.py && python run_momusam.py   # see header of run_momusam.py
