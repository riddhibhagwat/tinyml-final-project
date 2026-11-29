#!/usr/bin/env bash
#SBATCH -J longtail_b256
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o jobs/longtail_b256_%j.log
#SBATCH --open-mode=append
#SBATCH --exclude=node2435,node2906
set -euo pipefail
module load miniforge 2>/dev/null || true
module load cuda/12.9.1
ulimit -c 0
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate $HOME/orcd/scratch/envs/SparseSpec
export HF_HOME=$HOME/orcd/scratch/hf_cache PYTHONPATH=$HOME/orcd/scratch/tinyml-final-project:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
nvidia-smi --query-gpu=name,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,clocks_throttle_reasons.active,ecc.errors.uncorrected.volatile.total --format=csv; hostname
cd $HOME/orcd/scratch/tinyml-final-project
export SPARSESPEC_ROOT=$HOME/orcd/scratch/SparseSpec TORCH_CUDA_ARCH_LIST=9.0a PYTHONPATH=$HOME/orcd/scratch/SparseSpec:$PYTHONPATH
# B=256 timing (11-27): 32 prompts x 8 = 256 sequences, 4096 cap, engine batch limit 256; mem 0.80 + host KV ratio 0.25 (as the sweep). Asserts on.
export SPARSESPEC_HOST_KV_RATIO=0.25
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.80 --max-batch 256 --prompts 32 --group-size 8 --max-new-tokens 4096 --repeats 3 --k 8 --mode unsegmented --out $HOME/orcd/scratch/grpo_runs/bench/longtail_b256_k8.jsonl || echo 'FAILED k8'
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.80 --max-batch 256 --prompts 32 --group-size 8 --max-new-tokens 4096 --repeats 3 --k 8 --mode adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy_tail.json --out $HOME/orcd/scratch/grpo_runs/bench/longtail_b256_policy_tail.jsonl || echo 'FAILED policy_tail'
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.80 --max-batch 256 --prompts 32 --group-size 8 --max-new-tokens 4096 --repeats 3 --k 8 --mode adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy_2d.json --out $HOME/orcd/scratch/grpo_runs/bench/longtail_b256_policy_2d.jsonl || echo 'FAILED policy_2d'
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.80 --max-batch 256 --prompts 32 --group-size 8 --max-new-tokens 4096 --repeats 3 --k 0 --mode unsegmented --out $HOME/orcd/scratch/grpo_runs/bench/longtail_b256_off.jsonl || echo 'FAILED off'
