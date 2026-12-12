#!/usr/bin/env bash
# One-time SparseSpec build (~1-2 h): conda env, vLLM fork, eval suite, SparseSpec, FlashInfer fork, RAFT,
# model download. Needs the clone at SPARSESPEC_ROOT (commit in results/sparsespec_commit.txt); applies
# patches/sparsespec_adaptive.diff if the clone is unmodified. Same paths as env.sh.
#   sbatch jobs/templates/build_sparsespec.sbatch
#SBATCH -J build_sparsespec
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o jobs/%x_%j.log
#SBATCH --open-mode=append
#SBATCH --exclude=node2435,node2906,node3409,node1708,node1709,node4508
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
ENV=${ENV:-$HOME/orcd/scratch/envs/SparseSpec}
SPARSESPEC_ROOT=${SPARSESPEC_ROOT:-$HOME/orcd/scratch/SparseSpec}
CACHE=${CACHE:-$HOME/orcd/scratch}                          # wheels/ and .pip_cache/ go here
export HF_HOME=${HF_HOME:-$HOME/orcd/scratch/hf_cache} TORCH_CUDA_ARCH_LIST="9.0a" MAX_JOBS=8 PIP_CACHE_DIR=$CACHE/.pip_cache

module load miniforge cuda/12.9.1
echo "host $(hostname)  $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv; nvcc --version | tail -1

source "$(conda info --base)/etc/profile.d/conda.sh"
[ -d "$ENV" ] || conda create -p "$ENV" python=3.12 -y
conda activate "$ENV"
conda install -y cmake

cd "$SPARSESPEC_ROOT"
git rev-parse HEAD
if git diff --quiet; then git apply "$REPO/patches/sparsespec_adaptive.diff"; echo "applied sparsespec_adaptive.diff"; fi
git submodule update --init --recursive

# The vLLM fork goes first so torch (pinned 2.8.0 there) exists before the eval requirements.
# flash_attn and the sympy==1.12 pin are dropped from the eval requirements: flash_attn needs torch at build
# time and nothing imports it; torch 2.8 needs sympy>=1.13.3.
# The precompiled binaries are pinned to vLLM 0.11.0 (torch 2.8.0); otherwise setup.py falls back to the
# nightly wheel and `import vllm._C` fails with std::bad_alloc.
WHL=$CACHE/wheels/vllm-0.11.0-cp38-abi3-manylinux1_x86_64.whl
mkdir -p "$CACHE/wheels"; [ -f "$WHL" ] || pip download vllm==0.11.0 --no-deps --only-binary=:all: -d "$CACHE/wheels"
echo "=== vLLM fork"; (cd 3rdparty/vllm && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$WHL" pip install -e .)
echo "=== eval suite"; (cd eval/benchmarks/latex2sympy && pip install -e .)
REQS=$(mktemp); grep -v '^flash_attn\|^sympy' eval/benchmarks/requirements.txt > "$REQS"
pip install -r "$REQS" "torch==2.8.0"; rm -f "$REQS"
echo "=== SparseSpec"; pip install -e .
echo "=== FlashInfer fork"; pip uninstall -y flashinfer flashinfer-python || true
(cd 3rdparty/flashinfer && pip install --no-build-isolation --verbose --editable .)
echo "=== RAFT"; (cd 3rdparty/raft && ./build.sh libraft)
echo "=== extras"; pip install matplotlib pandas numpy nvidia-ml-py math-verify datasets huggingface_hub "transformers==4.57.1"  # serve/model/config.py needs rope_theta (gone in transformers 5)

python -c "import torch, flashinfer; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print('flashinfer', flashinfer.__file__)"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-1.7B'))"
touch "$ENV/.sparsespec_build_ok"   # run_all.sh checks this marker
echo "BUILD OK  $(date)"
