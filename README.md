# Concurrency-Adaptive Self-Speculative Decoding for RL Rollouts

**TinyML final project "Rollout Rush", research question Q1.** Qwen3-1.7B, GRPO on MATH, 1× H100. Last updated 2026-11-29.

## Summary

GRPO spends about 75% of each step generating rollouts. We use **SparseSpec**, a self-speculative decoder: the model drafts k tokens with sparse attention and verifies them with full attention, so outputs are unchanged. Plain SparseSpec uses one setting (k=8, drafter budget 0.05) for the whole rollout. Our method, **adaptive SparseSpec**, changes k and the drafter budget before every forward pass, using a 2-D lookup table (`policy_2d`) keyed by the number of live sequences and their mean context length.

**Headline results** (baseline = plain SparseSpec; negative = faster):

| Measurement | Plain SparseSpec | Adaptive SparseSpec | Change |
|---|---|---|---|
| **GRPO, 300 steps, 4096-token cap: total rollout time** | 10,797 s | 9,500 s | **−12.0%** |
| GRPO, 4096 cap: rollout seconds per 1k output tokens | 14.6 | 12.7 | **−13.0%** |
| GRPO, 4096 cap: mean reward / AIME24 at step 300 | 0.686 / 0.200 | 0.686 / 0.167 | unchanged (AIME n=4, noisy) |
| Offline rollout, 128 sequences × 4096 cap (same node) | 39.5 s | 34.8 s | −11.9% |
| Offline rollout, 64 × 8192 cap | 54.9 s | 49.5 s | −9.8% |
| Offline rollout, 256 × 4096 cap | 57.5 s | 54.9 s | −4.5% |
| GRPO, 8192 cap (side experiment), 160 same-speed steps: rollout time | 12,485 s | 11,434 s | −8.4% (−9.5% per token) |

**Findings**

1. **Self-speculation pays only with many live sequences at long context.** Break-even falls from about 128 live sequences at 1k context to 32 at 2k, 16 at 3.5k and 8 at 7k. Below it, every SparseSpec setting is 10–40% slower than plain decoding; above it, the best setting is up to 1.71× faster (section 4.1).
2. **So the small-batch tail wants speculation *off*, not longer drafts.** A same-model drafter re-reads all the weights on every draft step and only saves KV-cache reads, which matter only when the KV cache is large.
3. **The fixed default (k=8, budget 0.05) is rarely the best setting.** Where speculation pays, k=6 with budget 0.1 is best or close to it over most of the region.
4. **At the 4096 cap, the gain comes from choosing a better configuration while many sequences are live, not from the tail.** 40–50% of sequences hit the cap together, so the tail (fewer than 45 live) is about 2 s of a 37 s rollout.
5. **The gain shrinks as the batch grows** (−4.5% at 256 sequences), because plain SparseSpec is already near-optimal at large batch.
6. **The method is lossless in practice:** reward curves overlap and AIME24 differences are within noise.

## 1. Problem and idea

GRPO samples a group of completions per prompt (16 prompts × 8 = 128 sequences per step), scores them and updates the policy. All 128 sequences start together; they finish at very different lengths, so the live batch shrinks during a rollout until a few long sequences (the *long tail*) remain.

Whether speculation helps depends on whether decoding is limited by reading weights or by reading the KV cache, and that changes as the live batch and context change. So one fixed setting is unlikely to be best for a whole rollout.

**SparseSpec** (`sspec-project/SparseSpec`) drafts with the target model itself, using **PillarAttn**: each sequence attends only to a `budget_ratio` fraction (default 0.05) of its KV cache, chosen from the tokens that received the most attention at the last verification plus the most recent tokens. After k draft tokens, a full-attention pass verifies them by rejection sampling, so the output distribution is exactly the model's.

| | Separate draft model | Self-speculation (SparseSpec) |
|---|---|---|
| Cost of a draft step | Tiny (small model) | All model weights, plus a slice of the KV cache |
| What drafting saves | Nearly all compute and memory traffic | Only KV-cache reads |
| Where it helps most | Small batch | Large batch × long context |

For Qwen3-1.7B (3.4 GB of weights, about 115 KB of KV per token), a draft step costs about 94% of a normal step for 1 sequence at 2k context, but about 16% for 128 sequences at 3k context, where the KV cache (~44 GB) dwarfs the weights. Speculation pays roughly when live KV exceeds about twice the weights (6–7 GB).

## 2. Method

### 2.1 Calibration sweep
For each configuration and live batch size B, we measure decode throughput:
1. Prompts are first continued to a fixed context length (1024, 2048, 3584 or 7168 tokens), so the KV cache looks like a mid-rollout state.
2. We decode a short and a long window (64 and 320 tokens) and divide the difference in tokens by the difference in time. This cancels prefill and per-call overhead.

The sweep covers k ∈ {0, 2, 3, 4, 6, 8} × budget ∈ {0.05, 0.1, 0.2} (plus 0.4 for k=2 and k=4) × B from 1 to 256 × 4 contexts: 600 points, each context on one engine build and node. k=0 is plain decoding on the same engine.

### 2.2 Policy
For each (context, B) cell, the policy picks the fastest configuration; speculation must beat k=0 by more than 3%, otherwise it stays off. The result is `adaptive_spec/policy_2d.json`. Each cell is (k, budget); "off" is k=0:

| ctx \ live count | 1–4 | 8 | 16 | 32 | 64 | 96–256 |
|---|---|---|---|---|---|---|
| 1024 | off | off | off | off | off | off (k4 at 256) |
| 2048 | off | off | off | off | k4, 0.1 | k6, 0.1 / k6 |
| 3584 | off | off | k3, 0.1 | k8, 0.2 | k6, 0.1 | k6 |
| 7168 | off | k6, 0.2 | k6, 0.1 | k6, 0.1 | k8 | – |

At run time it uses the nearest calibrated context, then the nearest live count (log scale). During a GRPO rollout, it starts with speculation off while contexts are short, turns it on once the mean context passes about 1.5k, adjusts k and budget as sequences finish (about 6 switches per rollout), and turns it off in the small-batch tail.

### 2.3 In-call adaptation (SparseSpec patch)
We patched SparseSpec's scheduler (`patches/sparsespec_adaptive.diff`) so the policy is applied inside one generation call:
- **Before every forward pass**, it computes the live count (requests submitted − finished) and the mean KV length of active requests, and queries the policy.
- **A decision must repeat for 8 passes** (dwell) before it applies, to avoid flapping.
- **Lowering k** makes in-progress draft rounds verify at the new length.
- **k = 0** moves each request to plain full-attention decoding at its next draft boundary; it keeps its KV state.
- **Re-enabling speculation** cold-starts each request with a full-KV draft round. The patch staggers this: as many requests per pass as fit the 128k-token draft-KV buffer, while the rest keep decoding plainly.
- **The drafter budget is clamped** to PillarAttn's buffers (6144 tokens per request, 128k total).
- **Verification is unchanged**, so outputs keep the target model's distribution.

Python side: `adaptive_spec/engine.py` (`AdaptiveEngine`), `adaptive_spec/policy.py`, `adaptive_spec/train_adaptive.py` (`--rollout adaptive`; replaces only the trainer's engine builder). How to run it: `CLAUDE.md`.

### 2.4 Bug fix: EOS
Upstream SparseSpec dropped the EOS token when a speculative sequence finished, so every sample looked truncated and every GRPO reward was 0. The patch keeps the EOS. **Anyone running SparseSpec for GRPO needs this fix.**

## 3. Experimental setup

| Setting | Value |
|---|---|
| Model | Qwen3-1.7B, bf16, thinking mode on |
| Training data | MATH (`DigitalLearningGmbH/MATH-lighteval`), levels 3–5 |
| Eval | AIME 2024 (30 problems × 4 samples, T=0.6) every 50 steps; never trained on |
| GRPO | 16 prompts × 8 samples, max 4096 new tokens, T=1.0, lr 1e-6, 300 steps, seed 0. Identical to the team's shared flags; the side experiment changes only the cap, to 8192 |
| Engine | SparseSpec PillarAttn, 40% of GPU memory (the trainer shares the GPU), max 128 concurrent sequences |
| Hardware | 1× H100 80GB SXM per run |
| Comparison | Plain SparseSpec (k=8, budget 0.05) vs adaptive SparseSpec (`policy_2d`), same seed and data order. Only rollout time is compared, since that is what the method changes. Preempted runs recompute a few steps; the last attempt is kept |

## 4. Results

### 4.1 When does self-speculation pay off? (calibration sweep)

![sweep](results/figs/sweep_speedup.png)

*Speedup over speculation off (dashed) for six representative configurations. Best configuration per (context, B): `results/tables/sweep_best_config.md`. Percentages here are relative to speculation off.*

- **Break-even falls steeply with context:** about 128 live sequences at 1k, 32 at 2k, 16 at 3.5k, 8 at 7k. Below it, speculation is 10–40% slower. At 1k context, the best setting never gains more than 6% (1.06× at B=256).
- **No compute-bound turnover up to the largest batch that fits.** The gain keeps rising with B: 1.59× at 2k × 192, 1.58× at 3.5k × 96, 1.71× at 7k × 64. Larger batches want longer drafts (k=6, or k=8 at 7k × 64). The draft-KV buffers cap B before the GPU becomes compute-bound (e.g. B > 96 does not fit at 3.5k).
- **k=8 at the default budget is rarely best;** k=6 with budget 0.1 is best or close over most of the region where speculation pays. Longer drafts lose acceptance: median 0.72 for k=8 vs 0.78 for k=6 and 0.85 for k=4 across the sweep (default budget).
- **A simple roofline memory model fits only qualitatively:** it overpredicts the gain about 1.7× and puts break-even at 4–8 sequences. The gap is per-round overhead (verification, rejection sampling, KV re-selection).

### 4.2 Offline rollout benchmark

One GRPO-shaped rollout from the base model, same prompts, same node (node4109), mean of 3 repeats. "vs k=8" is relative to plain k=8 in the same block.

| Cap, sequences | Mode | Wall time | vs k=8 | Acceptance |
|---|---|---|---|---|
| 4096, 128 | Plain SparseSpec (k=8) | 39.5 s | – | 0.74 |
| | **Adaptive, `policy_2d`** | **34.8 s** | **−11.9%** | 0.83 |
| 8192, 64 | Plain SparseSpec (k=8) | 54.9 s | – | 0.74 |
| | **Adaptive, `policy_2d`** | **49.5 s** | **−9.8%** | 0.85 |
| | Static k=6, budget 0.1 † | 50.7 s | −6.6% | 0.83 |
| | Speculation off † | 57.7 s | +6.3% | – |
| 4096, 256 (engine batch 256, mem 0.80) | Plain SparseSpec (k=8) | 57.5 s | – | 0.74 |
| | **Adaptive, `policy_2d`** | **54.9 s** | **−4.5%** | 0.82 |
| | Speculation off | 67.5 s | +17.4% | – |

† From an earlier job on the same node, where k=8 took 54.3 s; "vs k=8" uses that job's k=8.

- **The 2-D policy beats every fixed configuration measured**, including the best static one (k=6, 0.1).
- **Little of the 4096 gain comes from the tail:** fewer than 45 sequences are live for only about 2 s of a 37 s rollout (`results/tables/longtail_4096.md`).
- **At 256 sequences** speculation pays strongly throughout and k=8 is already close to best, so there is less to adapt. 256 was tested offline only: the team trainer caps the engine at 128 concurrent sequences.
- A repeat on another node (11-28, after the code cleanup) gave 40.2 vs 35.9 s (−10.7%), within node-to-node variation.

### 4.3 GRPO training, 4096-token cap (main result)

![grpo](results/figs/grpo_reward_rollout.png)

| Run | Rollout time | Rollout s per 1k output tokens | Rollout tok/s | Acceptance | Mean reward | Mean output |
|---|---|---|---|---|---|---|
| Plain SparseSpec (k=8) | 10,797 s | 14.6 | 8.8k | 0.76 | 0.686 | 2,465 |
| Adaptive SparseSpec (`policy_2d`) | 9,500 s (**−12.0%**) | 12.7 (**−13.0%**) | 10.1k | 0.86 | 0.686 | 2,493 |

All 300 steps, both H100 SXM. Source: `results/tables/grpo_matched_steps.md`.

- **The GRPO gain matches the offline benchmark** (−11.9%), even though outputs shorten during training (mean ~3,300 → ~2,100 tokens, first vs last 10 steps) and the policy was calibrated on the base model.
- **Reward curves overlap.** 50-step mean reward, plain / adaptive: 0.53 / 0.53, 0.65 / 0.66, 0.68 / 0.68, 0.74 / 0.73, 0.75 / 0.75, 0.76 / 0.76.
- **AIME24** (30 problems × 4 samples; `results/tables/grpo_eval_aime24.md`). Adaptive is equal or lower at every evaluation, by at most 0.058 (7 of 120 samples, at step 150; the standard error of a difference is about 0.045 here). Since verification makes the sampling distribution identical, we attribute this to sampling noise; a larger eval would confirm it. One sample changes the score by 0.008:

  | Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
  |---|---|---|---|---|---|---|---|
  | Plain | 0.017 | 0.033 | 0.117 | 0.183 | 0.167 | 0.183 | 0.200 |
  | Adaptive | 0.017 | 0.033 | 0.100 | 0.125 | 0.167 | 0.175 | 0.167 |

- **The raw numbers are conservative.** The adaptive run's first 20 steps ran on a slower node (training phase ≥115 µs per token vs about 100 normally). Excluding those and 5 slow plain steps gives −14.2% rollout time, −15.2% per token (275 steps). The plain run's step 238 alone took 113 s vs 30–35 s for its neighbors.

### 4.4 GRPO training, 8192-token cap (side experiment)

Same flags except `--max-new-tokens 8192`, so not comparable with the 4096 runs. Both arms on H100 SXM.

![grpo 8k](results/figs/grpo_reward_rollout_8k.png)

*Right panel: training-phase time per trained token. The policy does not affect it, so it measures node speed (about 100 µs per token on a normal node). Shaded: excluded steps.*

| Steps counted | Run | Rollout time | Rollout s per 1k output tokens | Acceptance | Mean reward |
|---|---|---|---|---|---|
| 160 (1–120, 151–190), neither arm on a slow node | Plain SparseSpec (k=8) | 12,485 s | 18.8 | 0.74 | 0.773 |
| | Adaptive SparseSpec | 11,434 s (**−8.4%**) | 17.0 (**−9.5%**) | 0.83 | 0.775 |
| All 300 (not a valid comparison) | Plain SparseSpec (k=8) | 27,237 s | 24.2 | 0.74 | 0.784 |
| | Adaptive SparseSpec | 20,989 s (−22.9%) | 18.3 (−24.6%) | 0.84 | 0.791 |

Sources: `results/tables/grpo_matched_steps_8k_same_speed.md`, `grpo_matched_steps_8k.md`, `grpo_eval_aime24_8k.md`.

- **Excluded steps are whole stints between preemptions on a slow node:** plain steps 191–300 (node3409, training phase about 260 µs per token, rollouts about 1.9× slower) and adaptive steps 121–150 (about 170 µs per token). Counting only steps 1–120 gives the same −8.4% (−8.8% per token).
- **The same-speed gain matches the offline benchmark at 8192** (−9.8%), and is slightly smaller than at 4096, as offline.
- **Dividing rollout time by node speed is not a reliable correction:** on slow nodes, training slowed more than rollouts (2.7× vs 1.9× plain; 1.7× vs 1.3× adaptive), so full normalization over-corrects (+0.1% per token) and the result depends on the assumed scaling.
- **Reward and AIME24 unchanged:** AIME24 at step 300 is 0.267 (plain) vs 0.250 (adaptive). With the longer cap AIME24 starts at about 0.15 instead of about 0.01, since 4096 tokens truncates most AIME reasoning.

### 4.5 What did not work

- **Entropy-gated drafting** (each sequence stops its draft round once the drafter's entropy exceeds τ): no speedup. At B=128, 12.2k–12.6k tok/s for τ ∈ {1.0, 1.5, 2.0} vs 12.9k with the gate off and 14.1k with speculation off. Shorter draft rounds don't shrink the batched verification. It also livelocked once (`results/tables/entropy_gate.md`).
- **Adapting between segments** (restarting generation every 512 tokens with a new setting): about 80% slower (74 s vs 41 s) because the live sequences are re-prefilled each segment. This motivated the in-call patch.
- **Re-enabling speculation for all requests at once**: the first in-call version waited until all live requests fit the draft-KV buffer, so with 128 live it stayed off until the end and lost 3.3% (40.5 vs 39.2 s). Staggered cold starts fixed it.

## 5. Limitations

- **One seed per arm;** AIME24 with n=4 is noisy.
- **One model and GPU type** (Qwen3-1.7B, H100). The policy was calibrated on the base model; outputs shorten during training, which may shift the optimum.
- **Node speed varies** even among H100 SXM nodes, and preempted runs resume wherever a GPU is free. The offline benchmarks (all configurations on one node) are the cleanest evidence; the 8192 GRPO result excludes slow stints. H100 NVL nodes and three slow or faulty nodes (node2435, node2906, node3409) are excluded from new jobs.
- **The engine shares the GPU with the trainer** (40% of memory), so its KV cache offloads to host memory at peak load; the cost is not measured.
- **Not run:** a GRPO pair at 256 sequences (the team trainer caps the engine at 128).

## Repository

| Path | Contents |
|---|---|
| `CLAUDE.md` | How to run the method (setup, jobs, expected results) |
| `adaptive_spec/` | The method: `policy.py` + `policy_2d.json`, `engine.py` (`AdaptiveEngine`), `train_adaptive.py` (GRPO launcher), `bench.py` (offline benchmarks) |
| `patches/sparsespec_adaptive.diff` | SparseSpec patch: EOS fix, k=0 mode, in-call k/budget switching with staggered re-enable |
| `jobs/templates/` | Slurm templates for the method, including the one-time SparseSpec build (`build_sparsespec.sbatch`) |
| `adaptive_spec/research/`, `patches/research/`, `jobs/*.sbatch` | The exact code, patch and job scripts behind the reported results (the patch also contains the inert entropy gate) |
| `results/figs/`, `results/tables/`, `results/data/` | Figures, tables and the raw data behind them |
| `tools/` | `make_figures.py` (rebuilds figures and tables from `results/data/`), `pull_team_code.py` (writes the team code from the notebooks) |

**Reproducing:** `python tools/pull_team_code.py` writes `grpo/`, `harness/` and `rollout_engine.py` from the team notebooks. Clone SparseSpec at the commit in `results/sparsespec_commit.txt`, and run `jobs/templates/build_sparsespec.sbatch`, which applies `patches/sparsespec_adaptive.diff` and builds it (apply `patches/research/sparsespec_eos_gate_incall.diff` first instead to match the reported runs exactly); package versions are in `results/pip_freeze_sparsespec.txt`. Then follow `CLAUDE.md`. `python tools/make_figures.py` rebuilds all figures and tables.
