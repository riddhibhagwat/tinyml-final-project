#!/usr/bin/env bash
#SBATCH -J longtail
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o jobs/longtail_%j.log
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
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 8 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode unsegmented || echo 'FAILED unsegmented'
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 8 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode fixed_segmented || echo 'FAILED fixed_segmented'
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 8 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode adaptive --policy $HOME/orcd/scratch/grpo_runs/bench/policy.json || echo 'FAILED adaptive'
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 8 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy.json || echo 'FAILED adaptive_incall'
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 8 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode adaptive_entropy --policy $HOME/orcd/scratch/grpo_runs/bench/policy.json --entropy-tau 1.5 || echo 'FAILED adaptive_entropy'
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 8 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode adaptive_incall_entropy --policy $HOME/orcd/scratch/grpo_runs/bench/policy.json --entropy-tau 1.5 || echo 'FAILED adaptive_incall_entropy'
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 0 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode unsegmented || echo 'FAILED static k=0 s=None'
python -O -m adaptive_spec.research.bench longtail --model Qwen/Qwen3-1.7B --k 4 --mem 0.40 --prompts 16 --group-size 8 --max-new-tokens 4096 --segment-tokens 512 --repeats 3 --out $HOME/orcd/scratch/grpo_runs/bench/longtail.jsonl --mode unsegmented --sparsity 0.1 --sparsity-kwarg budget_ratio || echo 'FAILED static k=4 s=0.1'
