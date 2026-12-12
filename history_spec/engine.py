"""HistoryEngine: Q2's rollout-history drafter inside SparseSpec.

Wraps a SparseSpec engine (optionally already wrapped by Q1's AdaptiveEngine) and keeps its API.
Before each generate() it puts a proposer into the engine's job args, which the patched
SpecScheduler (patches/sparsespec_history.diff) calls for requests that decode plainly, i.e. where
the speculation policy has PillarAttn off. Drafts are verified with full attention and exact
rejection sampling, so outputs follow the target model's distribution. After each training
generate() (n > 1) the rollouts are added to a per-prompt index (Nidhi's RolloutHistoryIndex),
tagged with the engine's weight version, so the next visit to a prompt can draft from them.
"""
import json
import time
from pathlib import Path

import numpy as np

import rollout_engine as RE

from .history_drafter import RolloutHistoryIndex, prompt_key

HIST_KEYS = ("history_proposer", "history_stats", "history_max_draft", "history_probe_every")


class Proposer:
    """Callable the scheduler uses: proposer(request, k) -> list of draft tokens."""

    def __init__(self, index: RolloutHistoryIndex):
        self.index = index
        self.time_s = 0.0

    def key(self, req):
        k = req.__dict__.get("_hist_key")
        if k is None:
            k = prompt_key(req.token_ids[: req.len_input])
            req._hist_key = k
        return k

    def has(self, req):
        return self.key(req) in self.index._store

    def __call__(self, req, k):
        t = time.perf_counter()
        ctx = np.array(req.token_ids, dtype=np.int32)   # a copy: never hold a view on the live array
        d = self.index.propose(self.key(req), ctx, k=k)
        self.time_s += time.perf_counter() - t
        return d.tolist()


class HistoryEngine:
    def __init__(self, inner, max_draft=8, probe_every=16, log_path=None, min_n=3, max_n=8,
                 add_min_n=2):
        self.inner = inner
        self.max_draft, self.probe_every, self.add_min_n = max_draft, probe_every, add_min_n
        self.index = RolloutHistoryIndex(min_n=min_n, max_n=max_n, k=max_draft, pick="vote")
        self.log_path = Path(log_path) if log_path else None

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
        ja = self.inner._job_args
        stats, prop = {}, Proposer(self.index)
        n_known = sum(prompt_key(p) in self.index._store for p in prompt_token_ids)
        ja.update(history_proposer=prop, history_stats=stats, history_max_draft=self.max_draft,
                  history_probe_every=self.probe_every)
        t0 = time.perf_counter()
        try:
            res = self.inner.generate(prompt_token_ids, n=n, max_new_tokens=max_new_tokens,
                                      temperature=temperature, return_logprobs=return_logprobs,
                                      decode=decode, **kw)
        finally:
            for k in HIST_KEYS:
                ja[k] = None
        wall = time.perf_counter() - t0
        t1 = time.perf_counter()
        if n >= self.add_min_n:        # training rollouts only (eval / drift probes use n=1)
            for s in res.samples:
                self.index.add(s.prompt_token_ids, s.output_token_ids, epoch=int(self.weight_version or 0))
        index_s = time.perf_counter() - t1
        out_tok = sum(len(s.output_token_ids) for s in res.samples)
        rounds = stats.get("rounds", 0)
        h = {"hist_prompts_known": n_known, "hist_rounds": rounds, "hist_probes": stats.get("probes", 0),
             "hist_lookups": stats.get("lookups", 0), "hist_drafted": stats.get("drafted", 0),
             "hist_accepted": stats.get("accepted", 0), "hist_committed": stats.get("committed", 0),
             "hist_accept_rate": stats.get("accepted", 0) / max(stats.get("drafted", 0), 1),
             "hist_tok_per_round": stats.get("committed", 0) / max(rounds, 1),
             "hist_frac_tokens": stats.get("committed", 0) / max(out_tok, 1),
             "hist_propose_s": prop.time_s, "hist_index_s": index_s}
        stats_out = dict(res.stats)
        stats_out.update(h)
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"weight_version": self.weight_version, "n": len(prompt_token_ids) * n,
                                    "wall_s": wall, "out_tokens": out_tok,
                                    "index_prompts": self.index.num_prompts(), **h}) + "\n")
        return RE.BatchResult(samples=res.samples, stats=stats_out)
