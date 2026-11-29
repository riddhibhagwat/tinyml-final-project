# Sourced by every template. Edit the four paths for your account; everything else is fixed.
# Submit jobs from the repository root (log paths are relative to it).
REPO=${REPO:-$PWD}                                          # repository root
ENV=${ENV:-$HOME/orcd/scratch/envs/SparseSpec}              # conda env with torch + SparseSpec deps
SPARSESPEC_ROOT=${SPARSESPEC_ROOT:-$HOME/orcd/scratch/SparseSpec}   # clone with patches/sparsespec_adaptive.diff applied and built
OUT=${OUT:-$HOME/orcd/scratch/grpo_runs}                    # run and benchmark outputs (large: checkpoints)

set -euo pipefail
module load miniforge 2>/dev/null || true
module load cuda/12.9.1
ulimit -c 0                                                 # core dumps reached 75 GB
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV"
export HF_HOME=${HF_HOME:-$HOME/orcd/scratch/hf_cache} VLLM_ENABLE_V1_MULTIPROCESSING=0
export SPARSESPEC_ROOT TORCH_CUDA_ARCH_LIST=9.0a PYTHONPATH=$REPO:$SPARSESPEC_ROOT:${PYTHONPATH:-}
cd "$REPO"; mkdir -p "$OUT"
# GPU variant, clocks, throttling and ECC: check this line when timings look off (H100 SXM vs NVL differ)
nvidia-smi --query-gpu=name,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,clocks_throttle_reasons.active,ecc.errors.uncorrected.volatile.total --format=csv; hostname
