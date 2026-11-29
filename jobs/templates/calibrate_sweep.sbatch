#!/usr/bin/env bash
# Rebuild the 2-D policy: decode throughput for every (k, drafter budget) at one context length,
# for live batch sizes up to what the KV pool holds. Run once per CTX (1024, 2048, 3584, 7168),
# then: python -m adaptive_spec.policy build --sweep $OUT/bench/calib_ctx*.jsonl --out policy_new.json
#   sbatch --export=ALL,CTX=2048 jobs/templates/calibrate_sweep.sbatch      [CHECKPOINT=...]
# Only needed for a different model, GPU type or SparseSpec version; policy_2d.json covers Qwen3-1.7B on H100.
#SBATCH -J calib
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o jobs/%x_%j.log
#SBATCH --exclude=node2435,node2906,node3409,node1708,node1709,node4508
source "${SLURM_SUBMIT_DIR:-$PWD}/jobs/templates/env.sh"
: "${CTX:?set CTX}"
export SPARSESPEC_HOST_KV_RATIO=0.25      # benchmarks never offload; the default 1.5x pinned host pool exceeds 128G
mkdir -p "$OUT/bench"; O=$OUT/bench/calib_ctx${CTX}.jsonl
case $CTX in 1024) BS=1,2,4,8,16,32,64,128,192,256;; 2048) BS=1,2,4,8,16,32,64,128,192;;
             3584) BS=1,2,4,8,16,32,64,96;; *) BS=1,2,4,8,16,32,64;; esac
ARGS="--ctx $CTX --ctx-cache $OUT/bench/ctx${CTX}_cache.json --n-ctx-prompts 320 --batch-sizes $BS --repeats 2 --mem 0.80 --max-batch 256 --clip 8704 --out $O ${CHECKPOINT:+--checkpoint $CHECKPOINT}"
run() { timeout -s USR1 -k 60 25m python -O -m adaptive_spec.bench calibrate $ARGS "$@" || echo "FAILED ctx=$CTX $*"; }
run --k 0
for k in 2 3 4 6 8; do
  run --k $k
  for s in 0.1 0.2; do run --k $k --sparsity $s; done
done
for k in 2 4; do run --k $k --sparsity 0.4; done
