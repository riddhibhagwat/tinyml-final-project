"""The team GRPO loop (`grpo.train`) with the adaptive rollout policy and per-phase timing.

`grpo/` is not modified; this module monkeypatches it at runtime.

    python -m adaptive_spec.research.train_adaptive --rollout adaptive --policy policy.json [--segment-tokens 512]
                                     [--entropy-tau 2.0]  <every grpo.train flag>

--rollout options:
- fixed: the engine exactly as grpo.train builds it (plain SparseSpec, k = --spec-stride).
- fixed_segmented: segmented decoding without config changes (isolates the segmentation cost).
- adaptive: segmented decoding with the k/sparsity policy.
- adaptive_entropy: adaptive, plus the entropy gate (requires the patched SparseSpec scheduler).
- adaptive_incall / adaptive_incall_entropy: the policy applied inside each generate() call
  (patched SparseSpec scheduler), without segment restarts.

Every mode adds two per-step fields to metrics.jsonl:
- logprob_s: the trainer forward that computes token log-probs.
- update_s: train_s - logprob_s. This is backward + optimizer, and includes the forward that
  gradient checkpointing recomputes.

Non-fixed modes also write <run>/rollout_timeline.jsonl, with one line per generate() call.
"""
import argparse
import json
import sys
import time

import torch

import grpo.train as T

from . import knobs
from .policy import AdaptivePolicy
from .segmented import InCallAdaptiveEngine, SegmentedEngine

_ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_ap.add_argument("--rollout", default="fixed", choices=["fixed", "fixed_segmented", "adaptive", "adaptive_entropy",
                                                    "adaptive_incall", "adaptive_incall_entropy"])
_ap.add_argument("--policy", default="")
_ap.add_argument("--segment-tokens", type=int, default=512)
_ap.add_argument("--entropy-tau", type=float, default=None)
# SparseSpec scheduler mode (engine-internal, not a GRPO flag). None keeps the engine default (async on).
_ap.add_argument("--async-cpu", type=int, default=None, choices=[0, 1])

_PH = {"logprob_s": 0.0}


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def install(opts):
    """Monkeypatch grpo.train for this process; returns a function that undoes it."""
    orig = (T.token_logprobs, T.train_on_batch, T.build_engine)
    orig_tlp, orig_tob, orig_build = orig

    def timed_tlp(*a, **kw):
        _sync()
        t = time.perf_counter()
        out = orig_tlp(*a, **kw)
        _sync()
        _PH["logprob_s"] += time.perf_counter() - t
        return out

    def timed_tob(*a, **kw):
        _PH["logprob_s"] = 0.0
        _sync()
        t = time.perf_counter()
        st = orig_tob(*a, **kw)
        _sync()
        st["logprob_s"] = _PH["logprob_s"]
        st["update_s"] = time.perf_counter() - t - _PH["logprob_s"]
        return st

    def build(cfg):
        policy = AdaptivePolicy.from_json(opts.policy) if opts.rollout.startswith("adaptive") else None
        if policy is not None and cfg.engine == "sparsespec" and policy.max_k() > cfg.spec_stride:
            # engine-construction only (buffer sizes); the policy sets k per segment, GRPO is unaffected
            cfg.spec_stride = policy.max_k()
        eng = orig_build(cfg)
        if opts.async_cpu is not None and cfg.engine == "sparsespec":
            # the scheduler is rebuilt from _job_args on every generate(), so this applies to all rollouts
            eng._job_args["async_cpu"] = bool(opts.async_cpu)
        info = {"rollout": opts.rollout, "segment_tokens": opts.segment_tokens, "entropy_tau": opts.entropy_tau,
                "policy": None, "knob_paths": knobs.KNOB_PATHS if cfg.engine == "sparsespec" else None,
                "engine_spec_stride": getattr(cfg, "spec_stride", None),
                "async_cpu": (eng._job_args.get("async_cpu") if cfg.engine == "sparsespec" else None)}
        if opts.rollout != "fixed":
            # knobs only exist on SparseSpec; other engines (hf in the CPU test) just record the choice
            apply = knobs.apply_config if cfg.engine == "sparsespec" else (lambda e, c: None)
            if opts.rollout.endswith("_entropy") and cfg.engine == "sparsespec":
                knobs.set_knob(eng, "entropy_tau", opts.entropy_tau)
            if opts.rollout.startswith("adaptive_incall"):
                # k switches inside each generate() (patched SparseSpec scheduler), no segment restarts
                if cfg.engine != "sparsespec":
                    raise SystemExit("adaptive_incall needs --engine sparsespec")
                eng = InCallAdaptiveEngine(eng, policy, apply_config=apply,
                                           log_path=cfg.run_dir / "rollout_timeline.jsonl", name=opts.rollout)
            else:
                eng = SegmentedEngine(eng, policy, opts.segment_tokens, apply_config=apply,
                                      log_path=cfg.run_dir / "rollout_timeline.jsonl", name=opts.rollout)
            info["policy"] = policy.describe() if policy is not None else None
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        (cfg.run_dir / "adaptive_config.json").write_text(json.dumps(info, indent=2))
        return eng

    T.token_logprobs, T.train_on_batch, T.build_engine = timed_tlp, timed_tob, build

    def restore():
        T.token_logprobs, T.train_on_batch, T.build_engine = orig
    return restore


def split_args(argv):
    opts, rest = _ap.parse_known_args(argv)
    if opts.rollout.startswith("adaptive") and not opts.policy:
        raise SystemExit("--policy is required for adaptive rollouts")
    if opts.rollout.endswith("_entropy") and opts.entropy_tau is None:
        raise SystemExit("--entropy-tau is required for adaptive_entropy / adaptive_incall_entropy")
    return opts, rest


def main(argv=None):
    # `kill -USR1 <pid>` (or `timeout -s USR1`) dumps every thread's Python stack to stderr and keeps running
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    opts, rest = split_args(sys.argv[1:] if argv is None else list(argv))
    restore = install(opts)
    try:
        T.main(rest)
    finally:
        restore()


if __name__ == "__main__":
    main()
