#!/usr/bin/env bash
# One H100 job that runs its arguments, e.g.  sbatch jobs/gpu.sbatch ./run_all.sh _run q1 A
# Submitted by run_all.sh; a preempted job is requeued and the run resumes from its latest.pt.
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --exclude=node2435,node2906,node3409,node1708,node1709,node4508
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), restart ${SLURM_RESTART_COUNT:-0}: $*"
nvidia-smi --query-gpu=name,memory.total,clocks.sm,clocks.max.sm --format=csv
"$@"
