#!/usr/bin/env bash
# Offline check: one GRPO-shaped rollout (16 prompts x 8, 4096-token cap, 3 repeats), plain k=8 vs the
# 2-D policy, same node and prompts. Reference (H100 SXM, base model): plain 39.5 s, adaptive 34.8 s.
#   sbatch --export=ALL jobs/templates/longtail.sbatch          [POLICY=..., CHECKPOINT=..., MAX_NEW_TOKENS=8192 CLIP=8704 PROMPTS=8]
#SBATCH -J longtail
#SBATCH -p mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o jobs/%x_%j.log
#SBATCH --exclude=node2435,node2906,node3409,node1708,node1709,node4508
source "${SLURM_SUBMIT_DIR:-$PWD}/jobs/templates/env.sh"
POLICY=${POLICY:-$REPO/adaptive_spec/policy_2d.json}
O=$OUT/bench/longtail_${SLURM_JOB_ID}.jsonl; mkdir -p "$OUT/bench"
COMMON="--prompts ${PROMPTS:-16} --group-size 8 --max-new-tokens ${MAX_NEW_TOKENS:-4096} --clip ${CLIP:-4608} --repeats 3 --out $O ${CHECKPOINT:+--checkpoint $CHECKPOINT}"
timeout -s USR1 -k 60 20m python -O -m adaptive_spec.bench longtail --mode plain --k 8 $COMMON
timeout -s USR1 -k 60 20m python -O -m adaptive_spec.bench longtail --mode adaptive --policy "$POLICY" $COMMON
python - "$O" <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1])]
m = {k: st.mean(r["wall_s"] for r in rows if r["mode"] == k) for k in ("plain", "adaptive")}
print(f"plain {m['plain']:.1f} s  adaptive {m['adaptive']:.1f} s  ({(m['adaptive'] / m['plain'] - 1) * 100:+.1f}%)")
PY
