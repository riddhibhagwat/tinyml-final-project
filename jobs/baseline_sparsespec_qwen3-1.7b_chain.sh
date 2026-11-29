#!/usr/bin/env bash
set -euo pipefail
jid=$(sbatch --parsable $HOME/orcd/scratch/tinyml-final-project/jobs/baseline_sparsespec_qwen3-1.7b.sbatch); echo "submitted $jid"
for i in $(seq 2 3); do jid=$(sbatch --parsable --dependency=afterany:$jid $HOME/orcd/scratch/tinyml-final-project/jobs/baseline_sparsespec_qwen3-1.7b.sbatch); echo "queued $jid"; done
