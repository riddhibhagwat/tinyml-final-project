"""GRPO training (the team loop, `grpo.train`) with adaptive SparseSpec rollouts.

    python -O -m adaptive_spec.train_adaptive --rollout adaptive [--policy policy_2d.json] <grpo.train flags>

--rollout fixed     plain SparseSpec exactly as grpo.train builds it (the baseline).
--rollout adaptive  the engine wrapped in AdaptiveEngine with the 2-D policy
                    (default policy: adaptive_spec/policy_2d.json). `adaptive_incall` is an alias.

Only `grpo.train.build_engine` is replaced, so every grpo.train flag and code path is unchanged.
Writes <run_dir>/adaptive_config.json and, for adaptive, <run_dir>/rollout_timeline.jsonl.
"""
import argparse
import json
import sys

import grpo.train as T

from .engine import AdaptiveEngine
from .policy import DEFAULT_POLICY, AdaptivePolicy

_ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_ap.add_argument("--rollout", default="fixed", choices=["fixed", "adaptive", "adaptive_incall"])
_ap.add_argument("--policy", default=str(DEFAULT_POLICY))


def install(opts):
    """Replace grpo.train.build_engine for this process; returns a function that restores it."""
    orig_build = T.build_engine

    def build(cfg):
        adaptive = opts.rollout != "fixed"
        policy = AdaptivePolicy.from_json(opts.policy) if adaptive else None
        if adaptive:
            if cfg.engine != "sparsespec":
                raise SystemExit("--rollout adaptive needs --engine sparsespec")
            # buffer sizing only: the policy sets k per forward pass
            cfg.spec_stride = max(cfg.spec_stride, policy.max_k())
        eng = orig_build(cfg)
        if adaptive:
            eng = AdaptiveEngine(eng, policy, log_path=cfg.run_dir / "rollout_timeline.jsonl")
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        (cfg.run_dir / "adaptive_config.json").write_text(json.dumps({
            "rollout": opts.rollout, "policy_file": opts.policy if adaptive else None,
            "policy": {str(c): v for c, v in policy.describe().items()} if adaptive else None,
            "engine_spec_stride": getattr(cfg, "spec_stride", None)}, indent=2))
        return eng

    T.build_engine = build
    return lambda: setattr(T, "build_engine", orig_build)


def main(argv=None):
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # `kill -USR1 <pid>` dumps all stacks
    opts, rest = _ap.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    restore = install(opts)
    try:
        T.main(rest)
    finally:
        restore()


if __name__ == "__main__":
    main()
