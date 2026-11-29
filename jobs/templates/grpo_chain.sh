#!/usr/bin/env bash
# Submit N dependent 6-hour links of grpo.sbatch (each resumes from latest.pt; a finished run exits at once).
#   ROLLOUT=adaptive RUN_NAME=adaptive_qwen3-1.7b jobs/templates/grpo_chain.sh 4
set -euo pipefail
N=${1:-4}; S=$(dirname "$0")/grpo.sbatch
: "${ROLLOUT:?}" "${RUN_NAME:?}"
jid=$(sbatch --parsable -J "$RUN_NAME" --export=ALL "$S"); echo "$jid"
for _ in $(seq 2 "$N"); do jid=$(sbatch --parsable -J "$RUN_NAME" --export=ALL --dependency=afterany:"$jid" "$S"); echo "$jid"; done
