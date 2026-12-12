# "Rollout Rush": Concurrency-Adaptive Self-Speculative Decoding for RL Rollouts

**Result:** 12% less rollout time over a 300-step GRPO run, with the same rewards and unchanged outputs.

![GRPO reward and rollout time](results/figs/grpo_reward_rollout.png)

## Idea

Generating rollouts takes about 70% of each GRPO step for Qwen3-1.7B. [SparseSpec](https://github.com/sspec-project/SparseSpec) speeds up decoding by having the model draft several tokens (the *draft length*) while reading only a small fraction of its KV cache (the rest is skipped: the *KV-cache sparsity*), then verifying them with full attention. The drafting step only saves KV-cache reads, so it pays off when there is a large live batch (many sequences being rolled out) and the sequences are long (larger KV cache to read). SparseSpec uses one fixed setting (draft length 8, KV-cache sparsity 95%, i.e. it reads 5% of the cache) for the whole rollout, but our method adapts (draft length, KV-cache sparsity) to (live batch size, average context length), even turning off the drafting step when it doesn't pay off.

**Adaptive SparseSpec** picks the draft length and KV-cache sparsity before every forward pass, based on how many sequences are live and their mean context length. It turns speculation off when few sequences remain. The choices come from a lookup table measured on an H100 ([`adaptive_spec/policy_2d.json`](adaptive_spec/policy_2d.json)).

## Run experiments

Requirements: a Slurm cluster with H100 or H200 GPUs (SparseSpec needs Hopper) and conda. The scripts target MIT ORCD Engaging; on another cluster, change the partition names in `jobs/templates/*.sbatch`.

```bash
git clone https://github.com/riddhibhagwat/tinyml-final-project.git
cd tinyml-final-project && git checkout concurrency_adaptive_sparsespec

./run_all.sh figures   # no GPU, ~1 min: rebuild the figures and tables from results/data/
./run_all.sh check     # offline benchmark, plain vs adaptive (~10 min of GPU)
./run_all.sh all       # offline benchmark + both 300-step GRPO runs (~4 h each, in parallel)
./run_all.sh status    # list the submitted jobs
```

`check` and `all` do any missing setup first: they generate the team code from the notebooks, clone SparseSpec at the pinned commit, apply the patch and build it (a one-time 1–2 h job). When the jobs finish, the report is in `$OUT/report/summary.md`. Paths (`OUT`, `ENV`, `SPARSESPEC_ROOT`) default to `~/orcd/scratch/...`; set them, or edit `jobs/templates/env.sh`.

**The SparseSpec patch** ([`patches/sparsespec_adaptive.diff`](patches/sparsespec_adaptive.diff)) changes SparseSpec's scheduler so the draft length and KV-cache sparsity can switch during a generation call. It also fixes an upstream bug that dropped the EOS token, which made every GRPO reward 0. `run_all.sh` applies it for you; if adaptive is no faster than plain, or every reward is 0, it is not applied.

## Results

Baseline: plain SparseSpec (draft length 8, KV-cache sparsity 95%), H100 80GB SXM.

| Experiment | Plain | Adaptive | Change |
|---|---|---|---|
| Offline rollout, 128 sequences, 4096-token cap | 39.5 s | 34.8 s | −11.9% |
| GRPO, 300 steps: total rollout time | 10,797 s | 9,500 s | −12.0% |
| GRPO: rollout seconds per 1k output tokens | 14.6 | 12.7 | −13.0% |
| GRPO: mean reward | 0.686 | 0.686 | unchanged |

More tables are in [`results/tables/`](results/tables/).

## Repository layout

| Path | Contents |
|---|---|
| `run_all.sh` | One-command reproduction |
| `adaptive_spec/` | The method: policy table and lookup, `AdaptiveEngine`, GRPO launcher, benchmarks |
| `patches/sparsespec_adaptive.diff` | SparseSpec patch (EOS fix, switching draft length and KV-cache sparsity during generation) |
| `jobs/templates/` | Slurm jobs run by `run_all.sh` |
| `tools/` | Figure, table and report scripts; team-code generator |
| `results/` | Figures, tables and raw data |
| `adaptive_spec/research/`, `patches/research/`, `jobs/*.sbatch` | Exact code and jobs behind the reported runs (archival) |
