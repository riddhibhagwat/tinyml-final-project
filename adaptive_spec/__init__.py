"""Adaptive SparseSpec: a 2-D policy that sets SparseSpec's draft length and drafter budget from the
live batch size and mean context length, inside every generate() call.

Core modules (see CLAUDE.md at the repository root):
  policy.py          SpecConfig, AdaptivePolicy (JSON lookup table), build_policy; CLI build/show
  engine.py          AdaptiveEngine (wraps a SparseSpec engine), apply_config
  train_adaptive.py  GRPO launcher: --rollout fixed | adaptive
  bench.py           offline benchmarks: calibrate (for a new policy), longtail (plain vs adaptive)
  policy_2d.json     the calibrated policy for Qwen3-1.7B on H100 (default)
research/            the code as used for the reported results (segmented engine, entropy gate,
                     roofline model, extra benchmarks); needs patches/research/ and is not needed to run the method.
Requires SparseSpec with patches/sparsespec_adaptive.diff.
"""
