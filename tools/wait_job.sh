#!/usr/bin/env bash
# Block until Slurm job $1 has left the queue. Tolerates controller outages: a failed squeue
# counts as "still running". Poll interval $2 seconds (default 600).
jid=$1; every=${2:-600}
while true; do
  out=$(squeue -h -u "$USER" -o %i 2>/dev/null); rc=$?
  if [ $rc -eq 0 ] && ! grep -qx "$jid" <<<"$out"; then break; fi
  sleep "$every"
done
