#!/usr/bin/env bash
# Fine-tuning timing + memory benchmark. Usage: GPU=0 bash runtime/run_finetune_memory.sh   (use a GPU nobody else is using; needs >30 GB free for nanoGPT/Pythia memory runs)
cd "$(dirname "$0")"; mkdir -p logs results
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=${GPU:-0} BENCH_GPU_PHYS=${GPU:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
for m in nanogpt pythia70m; do
  $PY -u bench_finetune.py $m > logs/finetune_$m.log 2>&1; echo "[$(date +%T)] finetune time $m exit $?" | tee -a logs/status.log
  $PY -u bench_memory.py finetune $m > logs/memory_finetune_$m.log 2>&1; echo "[$(date +%T)] finetune memory $m exit $?" | tee -a logs/status.log
done
for m in nanogpt pythia70m cifar10; do
  $PY -u bench_memory.py pretrain $m > logs/memory_pretrain_$m.log 2>&1; echo "[$(date +%T)] pretrain memory $m exit $?" | tee -a logs/status.log
done
echo "ALL DONE" | tee -a logs/status.log
