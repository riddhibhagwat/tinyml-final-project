# Rollout Rush: faster RL rollouts with speculative decoding

Riddhi Bhagwat, Nidhi, Jocelyn

In GRPO training, generating rollouts takes most of each step. [SparseSpec](https://github.com/sspec-project/SparseSpec) speeds up generation by drafting tokens with sparse attention and verifying them with full attention. We tested three ways to make SparseSpec fit the shape of RL training better, alone and in combination.

![Method](figures/q3_method.png)

## Optimizations

| | Idea | Code |
|---|---|---|
| **Q1. Log-prob reuse** (Riddhi) | The verifier already computes each token's probability, so reuse it as PPO's π_old instead of running a separate trainer forward pass. | `grpo_riddhi.ipynb` → `grpo/sparsespec_lp.py`; analysis in `q3_logprob_reuse.ipynb` |
| **Q2. Rollout-history drafter** (Nidhi) | GRPO revisits the same prompts every epoch, so earlier rollouts for a prompt can serve as a nearly free drafter. | `q2_history_drafter_poster.ipynb`; inside SparseSpec: `history_spec/`, `patches/sparsespec_history.diff` |
| **Q3. Adaptive draft length and sparsity** (Jocelyn) | Pick SparseSpec's draft length and KV sparsity from the live batch size and context length, and turn drafting off when it does not pay. | `adaptive_spec/`, `patches/sparsespec_adaptive.diff` (details: branch `concurrency_adaptive_sparsespec`) |

Q2 drafts run where Q3 has turned sparse drafting off. Q2 drafts are checked by exact rejection sampling, so outputs keep the model's distribution. Some code comments use an older numbering (Q1 = adaptive, Q3 = log-prob reuse).

## Combinations tested

All six setups use the same training settings (`./run_all.sh combined`): baseline SparseSpec, Q3, Q2 + Q3, Q1 + Q3, Q1 + Q2 (drafting off, history only), and Q1 + Q2 + Q3.

![Step time](figures/combined_speedup.png)

## Setup

| | |
|---|---|
| Model | Qwen3-1.7B (Qwen3-0.6B for Q2's smoke test) |
| Training data | MATH train (`DigitalLearningGmbH/MATH-lighteval`); a fixed 96-problem subset for the combined runs; GSM8K train for Q2's offline study |
| Evaluation | MATH-500 (fixed 200-problem subset) for Q1 and combined runs; AIME 2024 for Q3's GRPO runs |
| GRPO | 8 prompts × 8 samples, up to 4,096 new tokens, 60 steps (Q3's runs: 16 × 8, 300 steps) |
| SparseSpec | commit `5c9616c`, draft length 8, 5% KV budget, plus our two patches |
| Hardware | 1× NVIDIA H100 80GB per run, MIT ORCD Engaging cluster (Slurm) |

## Run everything

On an Engaging login node (any Slurm cluster with H100s works after editing the partitions in `jobs/*.sbatch`):

```bash
git clone https://github.com/riddhibhagwat/tinyml-final-project.git && cd tinyml-final-project
./run_all.sh            # setup, then q1 → q2 → q3 → combined, each job after the last
./run_all.sh status     # submitted jobs
```

`./run_all.sh q3 combined` runs only those stages. The first run clones SparseSpec, applies the patches, and builds the conda env (one 1–2 h job; `SKIP_BUILD=1` reuses an env at `$ENV`). Paths default to `~/orcd/scratch/` and can be set with `ENV`, `SPARSESPEC_ROOT`, `OUT`, and `HF_HOME`. Results go to `$OUT/{q1,q2_work,q3,combined}` and logs to `logs/`.

| Stage | What runs | Time on one H100 |
|---|---|---|
| `q1` | GRPO arms: recompute π_old (A), reuse (B), reuse + ratio cap (C), recompute + mismatch weight (D) | ~1 h each |
| `q2` | Offline history-drafter study (notebook, run headless) | ~6 h |
| `q3` | Offline rollout benchmark, then 300-step GRPO with fixed vs adaptive SparseSpec | ~10 min, then ~4 h each |
| `combined` | The six setups above, back to back in one job | ~5–7 h |
