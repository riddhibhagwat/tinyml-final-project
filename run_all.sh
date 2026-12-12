#!/usr/bin/env bash
# One command to reproduce the results (Slurm cluster with H100 GPUs). Run it from anywhere, on a login node:
#
#   ./run_all.sh figures   # no GPU, ~1 min: rebuild every README figure and table from results/data/
#   ./run_all.sh check     # offline benchmark, plain vs adaptive (~10 min of GPU), then a report
#   ./run_all.sh all       # offline benchmark + the 300-step GRPO pair (~4 h each, run in parallel), then a report
#   ./run_all.sh report    # write the report now from whatever has finished (runs by itself after check/all)
#   ./run_all.sh status    # show the submitted jobs
#
# check and all first do any missing setup: write the team code from the notebooks, clone SparseSpec at the
# pinned commit and submit the one-time build job (~1-2 h). Every later job waits for the one before it,
# so at most 2 GPU jobs run at a time. The report lands in $OUT/report/summary.md.
#
# Paths: ENV (conda env), SPARSESPEC_ROOT (SparseSpec clone) and OUT (outputs) default to the values in
# jobs/templates/env.sh; set them in the environment or edit that file. SKIP_BUILD=1 skips the build when
# the env was built before this script existed.
set -euo pipefail
cd "$(dirname "$0")"
REPO=$PWD
eval "$(grep -E '^(ENV|SPARSESPEC_ROOT|OUT)=' jobs/templates/env.sh)"
export REPO ENV SPARSESPEC_ROOT OUT
SPARSESPEC_URL=https://github.com/sspec-project/SparseSpec
SPARSESPEC_COMMIT=$(cat results/sparsespec_commit.txt)
PATCH=$REPO/patches/sparsespec_adaptive.diff
PLAIN_RUN=${PLAIN_RUN:-plain_qwen3-1.7b}
ADAPTIVE_RUN=${ADAPTIVE_RUN:-adaptive_qwen3-1.7b}
STATE=$OUT/run_all_state.sh            # job ids of the last check/all submission
GPU_CHAIN_LINKS=4                       # 6-hour links per GRPO run; extra links exit at once

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
python_bin() { if [ -x "$ENV/bin/python" ]; then echo "$ENV/bin/python"; else command -v python3; fi; }

setup() {   # prints the dependency the first GPU job must wait for (empty if none)
  command -v sbatch >/dev/null || die "sbatch not found: run this on the cluster login node"
  mkdir -p "$OUT"
  if [ ! -f rollout_engine.py ] || [ ! -d grpo ] || [ ! -d harness ]; then
    say "Writing team code (grpo/, harness/, rollout_engine.py) from the notebooks" >&2
    python3 tools/pull_team_code.py >&2
  fi
  if [ ! -d "$SPARSESPEC_ROOT/.git" ]; then
    say "Cloning SparseSpec at $SPARSESPEC_COMMIT into $SPARSESPEC_ROOT" >&2
    git clone -q "$SPARSESPEC_URL" "$SPARSESPEC_ROOT" >&2
    git -C "$SPARSESPEC_ROOT" checkout -q "$SPARSESPEC_COMMIT" >&2
  fi
  local applied=0
  git -C "$SPARSESPEC_ROOT" apply --check -R "$PATCH" 2>/dev/null && applied=1
  if [ -f "$ENV/.sparsespec_build_ok" ] || [ "${SKIP_BUILD:-0}" = 1 ]; then
    if [ $applied = 0 ]; then
      say "Applying patches/sparsespec_adaptive.diff to $SPARSESPEC_ROOT (no rebuild needed)" >&2
      git -C "$SPARSESPEC_ROOT" apply "$PATCH" \
        || die "the patch does not apply cleanly; merge it by hand (see README, 'The SparseSpec patch')"
    fi
    return 0
  fi
  if [ $applied = 0 ] && ! git -C "$SPARSESPEC_ROOT" diff --quiet; then
    die "$SPARSESPEC_ROOT has local changes, so the build would skip the patch; apply $PATCH by hand first"
  fi
  say "Submitting the one-time SparseSpec build (~1-2 h)" >&2
  local b; b=$(sbatch --parsable --export=ALL jobs/templates/build_sparsespec.sbatch)
  echo "BUILD_JOB=$b" >> "$STATE"
  echo "afterok:$b"
}

submit_report() {   # $1 = dependency list
  local r; r=$(sbatch --parsable --export=ALL -J report -p mit_normal -c 2 --mem=8G -t 00:30:00 \
    -o jobs/report_%j.log --dependency="$1" --wrap "$REPO/run_all.sh report")
  echo "REPORT_JOB=$r" >> "$STATE"
}

submit() {   # $1 = check | all
  mkdir -p "$OUT"; : > "$STATE"
  local dep; dep=$(setup)
  say "Submitting the offline benchmark (plain vs adaptive, 128 sequences, 4096-token cap)"
  local lt; lt=$(sbatch --parsable --export=ALL ${dep:+--dependency=$dep} jobs/templates/longtail.sbatch)
  echo "LONGTAIL_JOB=$lt" >> "$STATE"
  if [ "$1" = all ]; then
    say "Submitting the GRPO pair: $PLAIN_RUN and $ADAPTIVE_RUN ($GPU_CHAIN_LINKS links each)"
    local p a
    p=$(DEPENDENCY=afterany:$lt ROLLOUT=fixed RUN_NAME=$PLAIN_RUN jobs/templates/grpo_chain.sh $GPU_CHAIN_LINKS | tail -1)
    a=$(DEPENDENCY=afterany:$lt ROLLOUT=adaptive RUN_NAME=$ADAPTIVE_RUN jobs/templates/grpo_chain.sh $GPU_CHAIN_LINKS | tail -1)
    printf 'PLAIN_LAST_JOB=%s\nADAPTIVE_LAST_JOB=%s\n' "$p" "$a" >> "$STATE"
    submit_report "afterany:$p:$a"
  else
    submit_report "afterany:$lt"
  fi
  say "Submitted. Job ids are in $STATE; logs go to jobs/<name>_<id>.log"
  say "The report will be written to $OUT/report/summary.md ('./run_all.sh status' to follow)"
}

report() {
  [ -f "$STATE" ] && source "$STATE"
  local lt=()
  [ -n "${LONGTAIL_JOB:-}" ] && [ -f "$OUT/bench/longtail_$LONGTAIL_JOB.jsonl" ] && lt=("$OUT/bench/longtail_$LONGTAIL_JOB.jsonl")
  "$(python_bin)" tools/compare_runs.py --plain "$OUT/$PLAIN_RUN" --adaptive "$OUT/$ADAPTIVE_RUN" \
    ${lt[@]:+--longtail "${lt[@]}"} --out "$OUT/report"
}

status() {
  [ -f "$STATE" ] || die "nothing submitted yet"
  cat "$STATE"
  squeue -u "$USER" -o "%.10i %.24j %.10T %.10M %R"
}

case "${1:-}" in
  figures) "$(python_bin)" tools/make_figures.py ;;
  check|all) submit "$1" ;;
  report) report ;;
  status) status ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
