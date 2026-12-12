# Adaptive SparseSpec (2-D policy): how to run it

This repository contains the Q1 method of the "Rollout Rush" TinyML project: GRPO rollouts with
SparseSpec, where the draft length **k** and the drafter budget (**sparsity**) are changed during each
rollout by a 2-D policy. Results and figures are in `README.md`.

## What the method does

SparseSpec drafts k tokens with sparse attention (the drafter reads a `budget_ratio` fraction of the KV
cache) and verifies them with full attention, so outputs follow the target model's distribution.
Plain SparseSpec uses k=8 and budget 0.05 for the whole rollout. This method, before every forward pass,
looks up k and the budget from two inputs:

- **live count**: sequences still generating in the current rollout;
- **mean context**: mean KV length (prompt + generated tokens) of those sequences.

The lookup table is `adaptive_spec/policy_2d.json` (Qwen3-1.7B, H100). Each cell is (k, budget);
"off" means k=0, plain decoding on the same engine:

| ctx \ live count | 1–4 | 8 | 16 | 32 | 64 | 96–256 |
|---|---|---|---|---|---|---|
| 1024 | off | off | off | off | off | off (k4 at 256) |
| 2048 | off | off | off | off | k4, 0.1 | k6, 0.1 / k6 |
| 3584 | off | off | k3, 0.1 | k8, 0.2 | k6, 0.1 | k6 |
| 7168 | off | k6, 0.2 | k6, 0.1 | k6, 0.1 | k8 | – |

The nearest calibrated context row is used, then the nearest live count in it (log scale).
`python -m adaptive_spec.policy show` prints the full table.

**Expected results** (H100 80GB SXM; baseline = plain SparseSpec, k=8, budget 0.05, same flags):

| Measurement | Plain | Adaptive |
|---|---|---|
| Offline rollout, 128 sequences, 4096-token cap | 39.5 s | 34.8 s (−11.9%) |
| GRPO, 300 steps, 4096 cap: total rollout time | 10,797 s | 9,500 s (−12.0%) |
| GRPO: rollout seconds per 1k output tokens | 14.6 | 12.7 (−13.0%) |
| GRPO: mean reward | 0.686 | 0.686 |

## Files

| Path | Purpose |
|---|---|
| `adaptive_spec/policy.py` | Loads the policy table and looks up (k, budget) |
| `adaptive_spec/engine.py` | `AdaptiveEngine`: wraps a SparseSpec engine and applies the policy inside each `generate()` |
| `adaptive_spec/train_adaptive.py` | GRPO launcher: `--rollout fixed` (plain SparseSpec) or `--rollout adaptive` |
| `adaptive_spec/bench.py` | Offline benchmark (`longtail`) and calibration (`calibrate`) |
| `adaptive_spec/policy_2d.json` | The policy (default everywhere) |
| `patches/sparsespec_adaptive.diff` | Required SparseSpec patch |
| `jobs/templates/` | Slurm jobs: `env.sh` (paths), `build_sparsespec.sbatch`, `longtail.sbatch`, `grpo.sbatch`, `grpo_chain.sh`, `calibrate_sweep.sbatch` |

Ignore `adaptive_spec/research/`, `patches/research/` and the scripts directly in `jobs/` (not
`jobs/templates/`): they are the exact code and jobs behind the README results and are not needed to run
the method.

## Setup (once)

1. **Team code.** `python tools/pull_team_code.py` writes `grpo/`, `harness/` and `rollout_engine.py`
   from the team notebooks (`grpo_riddhi.ipynb`, `sparse_spec.ipynb`, `sparsespec_week1_nidhi.ipynb`);
   they are not tracked.
2. **Paths.** Edit the four variables at the top of `jobs/templates/env.sh`: repository, conda env,
   SparseSpec clone, output directory. `build_sparsespec.sbatch` uses the same defaults (set `ENV` and
   `SPARSESPEC_ROOT` when submitting if you changed them).
3. **SparseSpec.** Clone `sspec-project/SparseSpec` at commit `5c9616c9af109ecec0fdf193221d3f5be6f05922`,
   then `sbatch jobs/templates/build_sparsespec.sbatch` (~1–2 h). It applies
   `patches/sparsespec_adaptive.diff` to an unmodified clone, creates the conda env and builds everything.
   Package versions: `results/pip_freeze_sparsespec.txt`.

### The SparseSpec patch (`patches/sparsespec_adaptive.diff`)

It changes two Python files of upstream SparseSpec (commit above); nothing compiled:

- `serve/scheduler/spec_scheduler.py`
  - **EOS fix.** Upstream drops the EOS token when a speculative sequence finishes, so every sample looks
    truncated and every GRPO reward is 0. Needed for any GRPO run with SparseSpec, adaptive or not.
  - **k=0 mode.** With `spec_stride` 0, requests decode with plain full attention (NORMAL), one token per
    step, keeping their KV; k>0 later re-enters drafting.
  - **Policy hook.** If the engine's job args contain `spec_policy`, the scheduler calls
    `spec_policy(n_live, mean_ctx) -> (k, budget_ratio)` before every forward pass and applies the result
    once it has repeated for 8 passes (`spec_policy_dwell`). Re-entering drafting is staggered so cold
    starts fit the 128k-token draft-KV buffer, and the budget is clamped to PillarAttn's buffers. Optional
    `spec_live_log` / `spec_switch_log` lists record the live count and each switch.
    `adaptive_spec/engine.py` sets these keys; without them the scheduler behaves as upstream.
- `serve/model/model.py`
  - **`SPARSESPEC_HOST_KV_RATIO`** (default 1.5): host-memory KV pool as a fraction of the GPU pool.
    Pinning the default pool at engine memory 0.80 exceeds a 128G job; the templates set 0.25 where needed.

Applying it: `git apply <repo>/patches/sparsespec_adaptive.diff` inside the clone. An already-built clone
needs no rebuild (editable install). `build_sparsespec.sbatch` applies it only if the clone has no local
changes; with other changes it skips the patch, so apply it yourself (both diffs touch the same two files,
so merge by hand if `git apply` reports conflicts). Check: `git apply --check -R <repo>/patches/sparsespec_adaptive.diff`
succeeds only when the patch is applied. `patches/research/sparsespec_eos_gate_incall.diff` is the version
used for the README runs: the same plus an entropy gate that is off by default.

## Running

**One command:** `./run_all.sh figures|check|all|report|status` does the setup and steps 1-3 below
(build → offline check → GRPO pair → report in `<OUT>/report/summary.md`). `SKIP_BUILD=1` if the env was
built before the build job wrote its `$ENV/.sparsespec_build_ok` marker. Step by step:

Submit from the repository root. Logs go to `jobs/<job name>_<job id>.log`.

1. **Offline check (~10 min).** Same prompts and GPU for both arms:
   ```
   sbatch --export=ALL jobs/templates/longtail.sbatch
   ```
   The log ends with `plain ~40 s  adaptive ~35 s (-10 to -12%)` on H100 SXM (node speed moves both arms
   by a few %; the 11-28 check gave 40.2 vs 35.9 s, -10.7%, 6 switches per rollout). A gain near 0 means the
   patch is not applied.
2. **GRPO pair (300 steps, ~3.5–4.5 h of GPU time each).** Each run is a chain of 4 six-hour jobs: it
   usually finishes in the first; later jobs resume after a preemption, or exit at once if the run is done.
   ```
   ROLLOUT=fixed    RUN_NAME=plain_qwen3-1.7b    jobs/templates/grpo_chain.sh 4
   ROLLOUT=adaptive RUN_NAME=adaptive_qwen3-1.7b jobs/templates/grpo_chain.sh 4
   ```
   Each job resumes from `<OUT>/<RUN_NAME>/latest.pt`. Outputs per run: `metrics.jsonl` (one row per
   step: `rollout_s`, `rollout_tok_s`, `acceptance_rate`, `avg_output_len`, `reward_mean`; eval rows with
   `eval_acc`), `rollout_timeline.jsonl` (policy switches per rollout), checkpoints.
3. **Compare** total rollout time (sum of `rollout_s`) and rollout seconds per 1k output tokens.
   Preempted jobs repeat a few steps: deduplicate rows by `step`, keeping the last.
   Check node speed per step with `train_s / tokens_trained` (about 100 µs per token on a normal H100
   SXM; the policy does not affect it). If a stint between preemptions runs much slower in either arm,
   exclude those steps from both arms (README section 4.4).

Without the templates, the method is one flag on the team trainer:
```
python -O -m adaptive_spec.train_adaptive --rollout adaptive [--policy policy.json] <grpo.train flags>
```
and in Python:
```python
from adaptive_spec.engine import AdaptiveEngine
from adaptive_spec.policy import AdaptivePolicy
policy = AdaptivePolicy.from_json()                          # adaptive_spec/policy_2d.json
eng = AdaptiveEngine(rollout_engine.make_engine("sparsespec", ..., spec_stride=8), policy)
res = eng.generate(prompt_token_ids, n=8, max_new_tokens=4096)  # same API as the SparseSpec engine
```

**New policy** (only for another model, GPU type or SparseSpec version): run
`sbatch --export=ALL,CTX=<c> jobs/templates/calibrate_sweep.sbatch` for each c in 1024, 2048, 3584, 7168
(~2–2.5 h each), then
`python -m adaptive_spec.policy build --sweep <OUT>/bench/calib_ctx*.jsonl --out adaptive_spec/policy_new.json`
and pass `POLICY=adaptive_spec/policy_new.json` to the jobs.

## Things that break runs

- **GPU.** SparseSpec needs Hopper (H100 or H200), not B200 or L40S. `--gres=gpu:h100` can land on an
  H100 SXM or an H100 NVL; the two differ enough to spoil timing comparisons, so the templates exclude
  the NVL nodes (node1708, node1709, node4508; re-check with `sinfo -p mit_normal_gpu,mit_preemptable -o "%G %N"`)
  and the slow or faulty nodes node2435, node2906 and node3409. Each log starts with the `nvidia-smi` GPU name.
- **Same flags for both arms.** The GRPO flags in `grpo.sbatch` are the team's shared flags; change them
  only for both arms together.
- **Engine build.** The engine must be built with `spec_stride` ≥ the policy's largest k (8);
  `train_adaptive.py` and `bench.py` do this.
- **Benchmark memory.** At engine memory 0.80, set `SPARSESPEC_HOST_KV_RATIO=0.25` or the 128G job runs
  out of host memory (the calibration template sets it). Not needed for GRPO (memory 0.40).
- **Hangs.** `timeout -s USR1` or `kill -USR1 <pid>` prints every Python stack.
- **Output files.** Never let two jobs append to the same JSONL file.

## Cluster rules (ORCD)

Read `/etc/motd.d/*` first. No compute on login nodes beyond small scripts. Never `find`, `du` or
`ls -R` over `/orcd/scratch` or `/orcd/pool`; read `~/orcd/.quota` for disk use. At most 2 GPU jobs at
a time (a chain counts as one); poll `squeue` at most every ~10 min. A checkpoint is 3.4 GB and
`latest.pt` ~20 GB: keep only the final checkpoint of a finished run.
