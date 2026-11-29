#!/usr/bin/env bash
# GRPO with plain (ROLLOUT=fixed) or adaptive (ROLLOUT=adaptive) SparseSpec. One 6-hour link; a
# rerun resumes from <OUT>/<RUN_NAME>/latest.pt, so submit 3-4 links with grpo_chain.sh.
#   sbatch --export=ALL,ROLLOUT=adaptive,RUN_NAME=adaptive_qwen3-1.7b jobs/templates/grpo.sbatch
# Optional: POLICY (default adaptive_spec/policy_2d.json), MAX_NEW_TOKENS (4096), STEPS (300), EXTRA (more grpo.train flags).
#SBATCH -J grpo
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o jobs/%x_%j.log
#SBATCH --open-mode=append
#SBATCH --exclude=node2435,node2906,node3409,node1708,node1709,node4508
source "${SLURM_SUBMIT_DIR:-$PWD}/jobs/templates/env.sh"
: "${ROLLOUT:?set ROLLOUT=fixed|adaptive}" "${RUN_NAME:?set RUN_NAME}"
POLICY=${POLICY:-$REPO/adaptive_spec/policy_2d.json}
# The GRPO flags below are the team's shared flags; keep them identical across compared runs.
python -O -m adaptive_spec.train_adaptive --rollout "$ROLLOUT" --policy "$POLICY" \
  --engine sparsespec --kv-cache pillar --model Qwen/Qwen3-1.7B --run-name "$RUN_NAME" --out-dir "$OUT" \
  --prompts-per-step 16 --group-size 8 --max-new-tokens "${MAX_NEW_TOKENS:-4096}" --temperature 1.0 --lr 1e-6 \
  --engine-mem 0.40 --micro-batch-tokens 16384 --total-steps "${STEPS:-300}" --save-every 50 --latest-every 10 \
  --eval-every 50 --eval-n 4 --eval-temperature 0.6 --max-hours 5.75 --sparsespec-root "$SPARSESPEC_ROOT" ${EXTRA:-}
