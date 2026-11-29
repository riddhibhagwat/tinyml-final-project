#!/usr/bin/env bash
set -euo pipefail
jid=$(sbatch --parsable $HOME/orcd/scratch/tinyml-final-project/jobs/adaptive_sparsespec_qwen3-1.7b_8k.sbatch); echo "submitted $jid"
for i in $(seq 2 4); do jid=$(sbatch --parsable --dependency=afterany:$jid $HOME/orcd/scratch/tinyml-final-project/jobs/adaptive_sparsespec_qwen3-1.7b_8k.sbatch); echo "queued $jid"; done
