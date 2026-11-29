#!/usr/bin/env bash
set -euo pipefail
S=$HOME/orcd/scratch/tinyml-final-project/jobs/baseline_sparsespec_qwen3-1.7b_8k_sxm.sbatch
jid=$(sbatch --parsable $S); echo "$jid"
for i in $(seq 2 4); do jid=$(sbatch --parsable --dependency=afterany:$jid $S); echo "$jid"; done
