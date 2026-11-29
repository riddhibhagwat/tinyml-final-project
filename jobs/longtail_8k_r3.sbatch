#!/usr/bin/env bash
#SBATCH -J longtail_8k_r3
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 03:00:00
#SBATCH -o jobs/longtail_8k_r3_%j.log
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
# asserts on: GPU validation of the staggered cold-start re-enable (11-27 07:10)
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --repeats 3 --k 8 --mode unsegmented --out $HOME/orcd/scratch/grpo_runs/bench/longtail_4096_check_k8_r3.jsonl || echo 'FAILED 4k_k8'
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --repeats 3 --k 8 --mode adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy_tail.json --out $HOME/orcd/scratch/grpo_runs/bench/longtail_4096_check_policy_tail_r3.jsonl || echo 'FAILED 4k_policy_tail'
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --repeats 3 --k 8 --mode adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy_2d.json --out $HOME/orcd/scratch/grpo_runs/bench/longtail_4096_check_policy_2d_r3.jsonl || echo 'FAILED 4k_policy_2d'
export SPARSESPEC_HOST_KV_RATIO=0.25
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.80 --clip 8704 --prompts 8 --group-size 8 --max-new-tokens 8192 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail_8k_r3.jsonl --k 8 --mode unsegmented || echo 'FAILED k8'
timeout -s USR1 -k 60 45m python -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --mem 0.80 --clip 8704 --prompts 8 --group-size 8 --max-new-tokens 8192 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail_8k_r3.jsonl --k 8 --mode adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy_2d.json || echo 'FAILED adaptive_incall'
