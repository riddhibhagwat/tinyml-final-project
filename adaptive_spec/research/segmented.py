"""Segmented rollouts: the adaptive policy applied as the live batch shrinks.

SegmentedEngine wraps any engine implementing the shared engine API (`rollout_engine.py`).
generate():
1. Decode in segments of `segment_tokens`.
2. Before each segment, ask the policy for a SpecConfig based on the number of live sequences,
   and apply it to the inner engine.
3. Finished sequences drop out. The rest are re-submitted as prompt + output so far.

Exactness: the engine conditions only on token ids, so a continued response has the same
distribution as an uninterrupted one, and speculative decoding stays lossless.
Cost: each segment re-prefills the live sequences. The long-tail benchmark measures this by
comparing fixed_segmented against unsegmented.

The long-tail metrics are computed from the per-segment timeline (time, live count, config,
acceptance).
"""
import json
import math
import time
from pathlib import Path

import rollout_engine as RE


def tail_metrics(timeline, total):
    """Each sequence's finish time is taken as the end of the segment it finished in."""
    ends = sorted(t for e in timeline for t in [e["t_end"]] * e["finished"])
    if not ends:
        return {}

    def q(f):
        return ends[min(len(ends) - 1, max(0, math.ceil(f * len(ends)) - 1))]

    t_all = ends[-1]
    low = sum(e["t_end"] - e["t_start"] for e in timeline if e["active"] <= 0.25 * total)
    return {"t50_s": q(0.5), "t90_s": q(0.9), "t100_s": t_all, "tail_s": t_all - q(0.9),
            "tail_frac": (t_all - q(0.9)) / t_all if t_all else 0.0, "time_le25pct_live_s": low}


TAIL_KEYS = ("t50_s", "t90_s", "t100_s", "tail_s", "tail_frac", "time_le25pct_live_s")


class SegmentedEngine:
    def __init__(self, inner, policy=None, segment_tokens=512, apply_config=None, log_path=None, name=None):
        self.inner = inner
        self.policy = policy
        self.segment_tokens = segment_tokens
        if apply_config is None:
            from .knobs import apply_config
        self.apply_config = apply_config
        self.log_path = Path(log_path) if log_path else None
        self.name = name or ("adaptive" if policy is not None else "segmented")
        self._current = None
        self.last_timeline = []

    # All other attributes (tokenizer, update_weights_from_model, shutdown, ...) delegate to the inner engine
    def __getattr__(self, a):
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
        if not self.segment_tokens:
            self.last_timeline = []
            return self.inner.generate(prompt_token_ids, n=n, max_new_tokens=max_new_tokens,
                                       temperature=temperature, return_logprobs=return_logprobs,
                                       decode=decode, **kw)
        t0 = time.perf_counter()
        prompts = [list(p) for p in prompt_token_ids]
        roll = [(pi, si) for pi in range(len(prompts)) for si in range(n)]
        out = [[] for _ in roll]
        lps = [[] for _ in roll] if return_logprobs else None
        finish = [None] * len(roll)
        live = list(range(len(roll)))
        timeline, acc_num, acc_den, prefill = [], 0.0, 0, 0

        while live:
            budget = min(self.segment_tokens, max_new_tokens - max(len(out[i]) for i in live))
            cfg = self.policy.choose(len(live)) if self.policy is not None else None
            if cfg is not None and cfg != self._current:
                self.apply_config(self.inner, cfg)
                self._current = cfg
            batch = [prompts[roll[i][0]] + out[i] for i in live]
            prefill += sum(len(x) for x in batch)
            ts = time.perf_counter()
            res = self.inner.generate(batch, n=1, max_new_tokens=budget, temperature=temperature,
                                      return_logprobs=return_logprobs, decode=False, **kw)
            te = time.perf_counter()
            got = {s.prompt_idx: s for s in res.samples}
            assert len(got) == len(live), (len(got), len(live))
            new_tok, still = 0, []
            for j, i in enumerate(live):
                s = got[j]
                out[i].extend(s.output_token_ids)
                new_tok += len(s.output_token_ids)
                if lps is not None and s.output_logprobs:
                    lps[i].extend(s.output_logprobs)
                if s.finish_reason == "length" and len(out[i]) < max_new_tokens and s.output_token_ids:
                    still.append(i)
                else:
                    finish[i] = s.finish_reason
            # off segments (k=0) draft nothing and are excluded from the acceptance average
            a = res.stats.get("acceptance_rate") if res.stats.get("spec_drafted_tokens", 1) else None
            if a is not None and new_tok:
                acc_num += a * new_tok
                acc_den += new_tok
            timeline.append({"seg": len(timeline), "t_start": ts - t0, "t_end": te - t0, "active": len(live),
                             "finished": len(live) - len(still), "new_tokens": new_tok, "budget": budget,
                             "config": cfg.name if cfg is not None else None, "acceptance_rate": a})
            live = still

        wall = time.perf_counter() - t0
        tok = self.inner.tokenizer
        samples = [RE.Sample(prompt_idx=pi, sample_idx=si, prompt_token_ids=prompts[pi], output_token_ids=out[i],
                             finish_reason=finish[i] or "length",
                             text=tok.decode(out[i], skip_special_tokens=True) if decode else None,
                             output_logprobs=lps[i] if lps is not None else None)
                   for i, (pi, si) in enumerate(roll)]
        stats = RE._throughput_stats(samples, wall)
        stats.update({"engine": self.name, "temperature": temperature, "weight_version": self.weight_version,
                      "n_segments": len(timeline), "prefill_tokens": prefill, **tail_metrics(timeline, len(roll))})
        if acc_den:
            stats["acceptance_rate"] = acc_num / acc_den
        self.last_timeline = timeline
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"weight_version": self.weight_version, "n": len(roll), "wall_s": wall,
                                    "max_new_tokens": max_new_tokens, "temperature": temperature,
                                    **{k: stats[k] for k in TAIL_KEYS if k in stats},
                                    "timeline": timeline}) + "\n")
        return RE.BatchResult(samples=samples, stats=stats)


class InCallAdaptiveEngine:
    """The adaptive policy applied *inside* one generate() call, with no segment restarts.

    Needs the patched SparseSpec scheduler (patches/sparsespec_eos_gate_incall.diff). Before every
    forward pass the scheduler asks `policy` for (k, drafter budget) given the number of unfinished
    requests and their mean context length (a 2-D policy; a 1-D policy ignores the context).
    Lowering k shortens the current draft round; k=0 moves requests to plain decoding at their next
    draft boundary, and k>0 later re-enters drafting. A new budget applies at each request's next
    KV selection and is clamped to PillarAttn's buffers. Decisions must hold for a few passes
    (`spec_policy_dwell`) before they are applied.

    With policy=None it only records the live-count timeline, which provides tail metrics for
    unsegmented runs.
    Verification is unchanged, so the output distribution is the target model's: lossless in the
    same sense as SparseSpec.
    """

    def __init__(self, inner, policy=None, apply_config=None, log_path=None, name=None):
        self.inner = inner
        self.policy = policy
        if apply_config is None:
            from .knobs import apply_config
        self.apply_config = apply_config
        self.log_path = Path(log_path) if log_path else None
        self.name = name or ("adaptive_incall" if policy is not None else "unsegmented")
        self.last_timeline = []

    def __getattr__(self, a):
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
            self.apply_config(self.inner, cfg0)      # starting k and budget
            default_b = self.inner.__dict__.get("_adaptive_built", {}).get("sparsity")
            pol = self.policy

            def spec_policy(m, ctx=None):
                c = pol.choose(max(m, 1), ctx)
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

        # live-count changes -> timeline in SegmentedEngine's format (one "segment" per change)
        ev = [(t - t0, m, k) for t, m, k in live] + [(wall, 0, None)]
        timeline = []
        for (ta, ma, ka), (tb, mb, _) in zip(ev, ev[1:]):
            if ma <= 0:
                continue
            timeline.append({"seg": len(timeline), "t_start": ta, "t_end": tb, "active": ma,
                             "finished": max(0, ma - mb), "config": "off" if ka == 0 else f"k{ka}"})
        sw = [{"t": t - t0, "n_live": m, "k_from": a, "k_to": b, "budget_from": bf, "budget_to": bt}
              for t, m, a, b, bf, bt in switches]
        stats = dict(res.stats)
        stats.update({"engine": self.name, "n_segments": 1, "prefill_tokens": sum(len(p) for p in prompt_token_ids) * n,
                      "spec_switches": sw, "start_config": cfg0.name if cfg0 is not None else None,
                      **tail_metrics(timeline, total)})
        self.last_timeline = timeline
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"weight_version": self.weight_version, "n": total, "wall_s": wall,
                                    "max_new_tokens": max_new_tokens, "temperature": temperature,
                                    "start_config": stats["start_config"], "spec_switches": sw,
                                    **{k: stats[k] for k in TAIL_KEYS if k in stats},
                                    "timeline": timeline}) + "\n")
        return RE.BatchResult(samples=res.samples, stats=stats)
