"""AdaptiveEngine: applies a 2-D speculation policy inside each SparseSpec generate() call.

Wraps an engine from `rollout_engine.make_engine("sparsespec", ...)` and keeps its API
(generate, update_weights_from_model, tokenizer, ...). Requires the patched SparseSpec scheduler
(patches/sparsespec_adaptive.diff), which reads `spec_policy` from the engine's job args and,
before every forward pass, calls

    spec_policy(n_live, mean_ctx) -> (k, budget_ratio)

with n_live = requests submitted - finished in this call, and mean_ctx = mean KV length of the
requests currently on the GPU. A decision must repeat for 8 passes (dwell) before it applies.
Lowering k shortens the current draft round; k=0 moves requests to plain full-attention decoding
at their next draft boundary; k>0 later re-enters drafting (staggered so cold starts fit the
draft-KV buffer). Verification is unchanged, so outputs follow the target model's distribution.

The engine must be built with spec_stride >= policy.max_k() (buffers are sized at construction).
"""
import json
import math
import time
from pathlib import Path

import rollout_engine as RE

from .policy import AdaptivePolicy, SpecConfig

# SparseSpec reads these from the engine's job args when it builds a scheduler (every generate()).
K_PATH, BUDGET_PATH = "spec_stride", "budget_ratio"


def apply_config(engine, cfg: SpecConfig):
    """Set k and drafter budget on a live SparseSpec engine (k=0: speculation off)."""
    ja = engine._job_args
    built = engine.__dict__.setdefault("_adaptive_built", {"k": ja.get(K_PATH), "sparsity": ja.get(BUDGET_PATH)})
    if cfg.k > (built["k"] or 0):
        raise ValueError(f"policy asks for k={cfg.k}; engine built with spec_stride={built['k']}")
    ja[K_PATH] = cfg.k
    if cfg.k > 0:
        ja[BUDGET_PATH] = cfg.sparsity if cfg.sparsity is not None else built["sparsity"]


def tail_metrics(timeline, total):
    """Finish-time quantiles from a live-count timeline [{t_start, t_end, active, finished}]."""
    ends = sorted(t for e in timeline for t in [e["t_end"]] * e["finished"])
    if not ends:
        return {}
    q = lambda f: ends[min(len(ends) - 1, max(0, math.ceil(f * len(ends)) - 1))]
    t_all = ends[-1]
    return {"t50_s": q(0.5), "t90_s": q(0.9), "t100_s": t_all, "tail_s": t_all - q(0.9)}


class AdaptiveEngine:
    """policy=None records the live-count timeline only (plain SparseSpec, for comparison)."""

    def __init__(self, inner, policy: AdaptivePolicy = None, log_path=None, name=None):
        self.inner = inner
        self.policy = policy
        self.log_path = Path(log_path) if log_path else None
        self.name = name or ("adaptive" if policy is not None else "plain")
        self.last_timeline = []
        if policy is not None:
            built_k = inner._job_args.get(K_PATH) or 0
            if policy.max_k() > built_k:
                raise ValueError(f"build the engine with spec_stride >= {policy.max_k()} (got {built_k})")

    def __getattr__(self, a):          # delegate everything else to the wrapped engine
        if a == "inner":
            raise AttributeError(a)
        return getattr(self.inner, a)

    @property
    def weight_version(self):
        return self.inner.weight_version

    @weight_version.setter
    def weight_version(self, v):
        self.inner.weight_version = v

    def generate(self, prompt_token_ids, n=1, max_new_tokens=1024, temperature=1.0,
                 return_logprobs=False, decode=False, **kw):
        total = len(prompt_token_ids) * n
        ja = self.inner._job_args
        cfg0 = None
        if self.policy is not None:
            ctx0 = sum(len(p) for p in prompt_token_ids) / max(len(prompt_token_ids), 1)
            cfg0 = self.policy.choose(total, ctx0)
            apply_config(self.inner, cfg0)                      # starting k and budget
            default_b, pol = self.inner._adaptive_built["sparsity"], self.policy

            def spec_policy(n_live, ctx):
                c = pol.choose(max(n_live, 1), ctx)
                return c.k, (c.sparsity if c.sparsity is not None else default_b)
            ja["spec_policy"] = spec_policy
        live, switches = [], []
        ja["spec_live_log"], ja["spec_switch_log"] = live, switches
        t0 = time.perf_counter()
        try:
            res = self.inner.generate(prompt_token_ids, n=n, max_new_tokens=max_new_tokens,
                                      temperature=temperature, return_logprobs=return_logprobs,
                                      decode=decode, **kw)
        finally:
            ja["spec_policy"], ja["spec_live_log"], ja["spec_switch_log"] = None, None, None
        wall = time.perf_counter() - t0

        ev = [(t - t0, m, k) for t, m, k in live] + [(wall, 0, None)]
        timeline = [{"t_start": ta, "t_end": tb, "active": ma, "finished": max(0, ma - mb),
                     "config": "off" if ka == 0 else f"k{ka}"}
                    for (ta, ma, ka), (tb, mb, _) in zip(ev, ev[1:]) if ma > 0]
        sw = [{"t": t - t0, "n_live": m, "k_from": a, "k_to": b, "budget_from": bf, "budget_to": bt}
              for t, m, a, b, bf, bt in switches]
        stats = dict(res.stats)
        stats.update({"engine": self.name, "spec_switches": sw,
                      "start_config": cfg0.name if cfg0 is not None else None, **tail_metrics(timeline, total)})
        self.last_timeline = timeline
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"weight_version": self.weight_version, "n": total, "wall_s": wall,
                                    "max_new_tokens": max_new_tokens, "start_config": stats["start_config"],
                                    "spec_switches": sw, "timeline": timeline}) + "\n")
        return RE.BatchResult(samples=res.samples, stats=stats)
