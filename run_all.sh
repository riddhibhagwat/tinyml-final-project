#!/usr/bin/env bash
# Rollout Rush: run every pipeline on Slurm, one after the other. Run it on the cluster login node.
#
#   ./run_all.sh                 # setup, then all stages: q1 q2 q3 combined
#   ./run_all.sh q3 combined     # setup, then only these stages, in this order
#   ./run_all.sh status          # list the submitted jobs
#
# Stages (each job waits for the one before it):
#   setup     clone SparseSpec, apply patches/*.diff, build the conda env once (~1-2 h)
#   q1        log-prob reuse: GRPO arms A-D, 60 steps each (~1 h each)
#   q2        history drafter: offline study notebook, run headless (~6 h)
#   q3        adaptive policy: offline benchmark, then the 300-step GRPO pair (~10 min, then ~4 h each)
#   combined  all six setups (baseline, Q1+Q3, Q1+Q2+Q3, Q3, Q2+Q3, Q1+Q2) in one GPU job (~5-7 h)
#
# Paths can be overridden in the environment. SKIP_BUILD=1 uses an existing env at $ENV as is.
set -euo pipefail
cd "$(dirname "$0")"
export REPO=$PWD
export ENV=${ENV:-$HOME/orcd/scratch/envs/SparseSpec}
export SPARSESPEC_ROOT=${SPARSESPEC_ROOT:-$HOME/orcd/scratch/SparseSpec_rollout_rush}
export OUT=${OUT:-$HOME/orcd/scratch/rollout_rush}
export HF_HOME=${HF_HOME:-$HOME/orcd/scratch/hf_cache}
SPARSESPEC_URL=https://github.com/sspec-project/SparseSpec
SPARSESPEC_COMMIT=5c9616c9af109ecec0fdf193221d3f5be6f05922
MODEL=Qwen/Qwen3-1.7B
JOBS=$OUT/jobs.txt
LAST=""                                       # id of the last submitted job; the next one waits for it

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }

submit() {   # submit NAME [sbatch flags...] -- CMD...: queue a job after the previous one
  local name=$1 flags=(); shift
  while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  LAST=$(sbatch --parsable -J "rr-$name" --export=ALL ${LAST:+--dependency=afterany:$LAST} ${flags[@]+"${flags[@]}"} "$@")
  echo "$LAST $name" | tee -a "$JOBS"
}

# ---------------------------------------------------------------- run on the GPU node (./run_all.sh _run ...)
activate() {
  module load miniforge 2>/dev/null || true; module load cuda/12.9.1 2>/dev/null || true
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV"
  export VLLM_ENABLE_V1_MULTIPROCESSING=0 TORCH_CUDA_ARCH_LIST=9.0a PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONPATH=$REPO:$SPARSESPEC_ROOT:${PYTHONPATH:-}
  ulimit -c 0
}

# Shared GRPO settings: 8 prompts x 8 samples, 4096 tokens, 60 steps, MATH-500 (200 problems) at steps 0/30/60.
GRPO="--model $MODEL --engine sparsespec --kv-cache pillar --spec-stride 8 --budget-ratio 0.05
  --prompts-per-step 8 --group-size 8 --max-new-tokens 4096 --temperature 1.0 --lr 1e-6 --max-grad-norm 1.0
  --engine-mem 0.40 --micro-batch-tokens 8192 --minibatches 4 --clip-eps 0.2 --mismatch-every 5
  --save-every 60 --latest-every 5 --eval-every 30 --eval-limit -1 --eval-temperature 0.6 --val-limit 200
  --drift-every 15 --drift-prompts 32 --drift-max-new-tokens 1024 --seed 1 --total-steps 60
  --sparsespec-root $SPARSESPEC_ROOT"

run_q1() {   # $1 = arm: A recompute pi_old | B reuse | C reuse + ratio cap 2 | D recompute + mismatch weight
  local f
  case $1 in
    A) f="--old-logp-source trainer --tis-mode none" ;;
    B) f="--old-logp-source engine --tis-mode none" ;;
    C) f="--old-logp-source engine --tis-mode engine --tis-cap 2.0" ;;
    D) f="--old-logp-source trainer --tis-mode canonical --tis-cap 2.0" ;;
  esac
  python -O -m grpo.train $GRPO --max-hours 5.5 --out-dir "$OUT/q1" --run-name "arm$1" $f
}

run_q2() {   # Nidhi's notebook writes its own modules and results (to ~/orcd/scratch/rollout_rush/q2_poster)
  mkdir -p "$OUT/q2_work" && cp "$REPO/q2_history_drafter_poster.ipynb" "$OUT/q2_work/"
  cd "$OUT/q2_work"
  python -c "import nbconvert, ipykernel" 2>/dev/null || pip install -q nbconvert ipykernel
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 q2_history_drafter_poster.ipynb
}

run_q3_bench() {   # one GRPO-shaped rollout (16 prompts x 8, 4096 tokens, 3 repeats): plain k=8 vs adaptive
  local o=$OUT/q3/longtail.jsonl c="--prompts 16 --group-size 8 --max-new-tokens 4096 --clip 4608 --repeats 3"
  mkdir -p "$OUT/q3"
  python -O -m adaptive_spec.bench longtail --mode plain --k 8 $c --out "$o"
  python -O -m adaptive_spec.bench longtail --mode adaptive --policy adaptive_spec/policy_2d.json $c --out "$o"
}

run_q3_grpo() {   # $1 = fixed | adaptive; 16 prompts x 8, 300 steps, AIME24 eval every 50 steps
  python -O -m adaptive_spec.train_adaptive --rollout "$1" --policy adaptive_spec/policy_2d.json \
    --engine sparsespec --kv-cache pillar --model $MODEL --run-name "$1" --out-dir "$OUT/q3" \
    --prompts-per-step 16 --group-size 8 --max-new-tokens 4096 --temperature 1.0 --lr 1e-6 \
    --engine-mem 0.40 --micro-batch-tokens 16384 --total-steps 300 --save-every 50 --latest-every 10 \
    --eval-every 50 --eval-n 4 --eval-temperature 0.6 --max-hours 5.75 --sparsespec-root "$SPARSESPEC_ROOT"
}

run_combined() {   # six setups back to back on one GPU, on a fixed 96-prompt subset (Q2 needs prompt revisits)
  local t="python -O -m history_spec.train_all $GRPO --max-hours 1.9 --out-dir $OUT/combined --train-prompts 96"
  local a="--rollout adaptive --policy adaptive_spec/policy_2d.json"
  #                        Q3 (adaptive policy)                               Q2              Q1 (pi_old)
  $t --run-name base       --rollout fixed                                    --history off   --old-logp-source trainer
  $t --run-name q3         $a                                                 --history off   --old-logp-source trainer
  $t --run-name q2_q3      $a                                                 --history on    --old-logp-source trainer
  $t --run-name q1_q3      $a                                                 --history off   --old-logp-source engine
  $t --run-name q1_q2      --rollout adaptive --policy adaptive_spec/policy_off.json --history on --old-logp-source engine
  $t --run-name q1_q2_q3   $a                                                 --history on    --old-logp-source engine
}

if [ "${1:-}" = _run ]; then shift; activate; stage=$1; shift; "run_$stage" "$@"; exit; fi

# ---------------------------------------------------------------- submit (login node)
command -v sbatch >/dev/null || { echo "sbatch not found: run this on the cluster login node" >&2; exit 1; }
mkdir -p "$OUT" logs

if [ "${1:-}" = status ]; then
  cat "$JOBS"; squeue -u "$USER" -o "%.10i %.20j %.9T %.10M %R"; exit
fi

setup() {
  [ -d grpo ] || { say "Writing grpo/, harness/, rollout_engine.py from the notebooks"; python3 tools/pull_team_code.py; }
  if [ ! -d "$SPARSESPEC_ROOT/.git" ]; then
    say "Cloning SparseSpec $SPARSESPEC_COMMIT into $SPARSESPEC_ROOT"
    git clone -q "$SPARSESPEC_URL" "$SPARSESPEC_ROOT"; git -C "$SPARSESPEC_ROOT" checkout -q "$SPARSESPEC_COMMIT"
  fi
  if ! git -C "$SPARSESPEC_ROOT" apply --check -R "$REPO/patches/sparsespec_history.diff" 2>/dev/null; then
    say "Applying patches/sparsespec_adaptive.diff and patches/sparsespec_history.diff"
    git -C "$SPARSESPEC_ROOT" apply "$REPO/patches/sparsespec_adaptive.diff" "$REPO/patches/sparsespec_history.diff"
  fi
  if [ ! -f "$ENV/.sparsespec_build_ok" ] && [ "${SKIP_BUILD:-0}" != 1 ]; then
    say "Building SparseSpec and the conda env (one time, ~1-2 h)"
    submit build -- jobs/build.sbatch
  fi
}

stages=("$@"); [ ${#stages[@]} -gt 0 ] || stages=(q1 q2 q3 combined)
echo "# $(date)  stages: ${stages[*]}" >> "$JOBS"
setup
for s in "${stages[@]}"; do
  say "Stage $s"
  case $s in
    q1)       for arm in A B C D; do submit "q1-arm$arm" -- jobs/gpu.sbatch ./run_all.sh _run q1 $arm; done ;;
    q2)       submit q2 -t 08:00:00 -- jobs/gpu.sbatch ./run_all.sh _run q2 ;;
    q3)       submit q3-bench -t 01:00:00 -- jobs/gpu.sbatch ./run_all.sh _run q3_bench
              for r in fixed adaptive; do   # a second 6 h link resumes from latest.pt; it exits at once if done
                for link in 1 2; do submit "q3-$r-$link" -- jobs/gpu.sbatch ./run_all.sh _run q3_grpo $r; done
              done ;;
    combined) submit combined -t 08:00:00 -- jobs/gpu.sbatch ./run_all.sh _run combined ;;
    *)        echo "unknown stage: $s (use q1 q2 q3 combined)" >&2; exit 1 ;;
  esac
done
say "Submitted. Job ids: $JOBS   Logs: logs/   Results: $OUT/{q1,q2_work,q3,combined}"
