#!/usr/bin/env bash
#SBATCH -J longtail_incall
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 01:30:00
#SBATCH -o jobs/longtail_incall_%j.log
#SBATCH --open-mode=append
#SBATCH --exclude=node2435
set -euo pipefail
module load miniforge 2>/dev/null || true
module load cuda/12.9.1
ulimit -c 0
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate $HOME/orcd/scratch/envs/SparseSpec
export HF_HOME=$HOME/orcd/scratch/hf_cache PYTHONPATH=$HOME/orcd/scratch/tinyml-final-project:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
nvidia-smi --query-gpu=name,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,clocks_throttle_reasons.active,ecc.errors.uncorrected.volatile.total --format=csv; hostname
cd $HOME/orcd/scratch/tinyml-final-project
export SPARSESPEC_ROOT=$HOME/orcd/scratch/SparseSpec TORCH_CUDA_ARCH_LIST=9.0a PYTHONPATH=$HOME/orcd/scratch/SparseSpec:$PYTHONPATH
# asserts ON (no -O): first run of the in-call k-switching scheduler patch
# rerun after the n_live fix (30650764 adaptive_incall never speculated). Each mode: SIGUSR1 (stack dump via faulthandler) after 20 min, SIGKILL 60 s later. Entropy gate dropped (11-26 20:30).
timeout -s USR1 -k 60 20m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail_incall2.jsonl --k 8 --mode unsegmented || echo 'FAILED unsegmented'
timeout -s USR1 -k 60 20m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail_incall2.jsonl --k 8 --mode adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy.json || echo 'FAILED adaptive_incall'
timeout -s USR1 -k 60 20m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail_incall2.jsonl --k 4 --mode unsegmented --sparsity 0.1 --sparsity-kwarg budget_ratio || echo 'FAILED static k4 s0.1'
