#!/usr/bin/env bash
#SBATCH -J adaptive_sparsespec_qwen3-1.7b_p2d_sxm
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o jobs/adaptive_sparsespec_qwen3-1.7b_p2d_sxm_%j.log
#SBATCH --open-mode=append
#SBATCH --exclude=node2435,node2906,node1708,node1709,node4508
set -euo pipefail
module load miniforge 2>/dev/null || true
module load cuda/12.9.1
ulimit -c 0
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate $HOME/orcd/scratch/envs/SparseSpec
export HF_HOME=$HOME/orcd/scratch/hf_cache PYTHONPATH=$HOME/orcd/scratch/tinyml-final-project:${PYTHONPATH:-} VLLM_ENABLE_V1_MULTIPROCESSING=0
nvidia-smi --query-gpu=name,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,clocks_throttle_reasons.active,ecc.errors.uncorrected.volatile.total --format=csv; hostname
cd $HOME/orcd/scratch/tinyml-final-project
export SPARSESPEC_ROOT=$HOME/orcd/scratch/SparseSpec TORCH_CUDA_ARCH_LIST=9.0a PYTHONPATH=$HOME/orcd/scratch/SparseSpec:$PYTHONPATH
python -O -m adaptive_spec.research.train_adaptive --rollout adaptive_incall --policy $HOME/orcd/scratch/grpo_runs/bench/policy_2d.json --segment-tokens 512 --engine sparsespec --model Qwen/Qwen3-1.7B --run-name adaptive_sparsespec_qwen3-1.7b_p2d_sxm --out-dir $HOME/orcd/scratch/grpo_runs --prompts-per-step 16 --group-size 8 --max-new-tokens 4096 --temperature 1.0 --lr 1e-6 --engine-mem 0.40 --micro-batch-tokens 16384 --total-steps 300 --save-every 50 --latest-every 10 --eval-every 50 --eval-n 4 --eval-temperature 0.6 --max-hours 5.75 --sparsespec-root $HOME/orcd/scratch/SparseSpec --kv-cache pillar
