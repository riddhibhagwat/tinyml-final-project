"""
history_drafter.py -- rollout-history drafter for SparseSpec-RL (Nidhi, week 2, Q2).

Idea: GRPO revisits the same prompts every epoch. Earlier rollouts for a prompt are a free
draft source: if the tail of what we're generating now matches an n-gram in a past rollout
for the same prompt, propose the tokens that followed it. Full attention verifies them
(lossless), so a stale history costs acceptance, never correctness.

This file is CPU-only (numpy). It has three parts:

  1. `RolloutHistoryIndex`  per-prompt n-gram index over past rollouts, tagged by epoch /
                            weight_version. Same matching rule as the repo's n-gram drafter
                            (vLLM fork, `NgramProposer`): longest n in [min_n, max_n] that
                            matches the suffix of the context, then propose up to k tokens.
                            Optionally falls back to prompt-lookup on the current context,
                            which *is* the plain n-gram drafter (the week-2 fallback).
  2. `find_longest_ngram_and_propose`  numpy port of the repo's KMP proposer
                            (`_find_longest_matched_ngram_and_propose_tokens`).
  3. `replay()`             offline acceptance estimate: replays rollouts sampled from
                            checkpoint B against a history built from checkpoint A.

Why replay is a valid acceptance estimate (no extra GPU needed): a history draft is a
deterministic, one-hot proposal q = delta(d). Under speculative rejection sampling, d is
accepted with probability min(1, p(d)/q(d)) = p(d), and on rejection the token is drawn from
the residual (p - q)+ = p with d removed. That is exactly the law of "sample x ~ p and check
x == d". So replaying rollouts that were *sampled* from the target policy at the same
temperature and counting the leading matches with the draft gives the same distribution of
accepted lengths as real verification would. Caveat: the drafts must depend only on the
context (true here) and the target rollouts must be independent of the history set (use a
different seed / different samples).

The engine-side hook (chaining in front of PillarAttn) lives in `history_spec_scheduler.py`.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

_BASE = np.uint64(1_000_003)
_SEP = -1  # separator between rollouts in a prompt's corpus


# --------------------------------------------------------------------------------------
# 1. Port of the repo's n-gram proposer (prompt lookup on the current context)
# --------------------------------------------------------------------------------------


def find_longest_ngram_and_propose(origin_tokens: np.ndarray, min_ngram: int, max_ngram: int,
                                   k: int, max_model_len: int = 1 << 30) -> np.ndarray:
    """Numpy/py port of vLLM-fork `_find_longest_matched_ngram_and_propose_tokens`.

    Find the longest n-gram (min_ngram <= n <= max_ngram) ending at the last token that also
    occurs earlier in `origin_tokens`, picking the earliest such occurrence, and return up to
    k tokens that followed it. (Kept line-for-line close to the original so it is easy to diff;
    wrap with numba.njit on ORCD if it shows up in profiles.)
    """
    origin_tokens = np.asarray(origin_tokens)
    total_token = origin_tokens.shape[0]
    if total_token < min_ngram:
        return origin_tokens[:0]
    k = min(k, max_model_len - total_token)
    if k <= 0:
        return origin_tokens[:0]
    tokens = origin_tokens[::-1]
    lps = np.zeros(max_ngram, dtype=np.int32)
    longest_ngram = 0
    position = 0
    prev_lps = 0
    i = 1
    while i < total_token:
        if tokens[prev_lps] == tokens[i]:
            prev_lps += 1
            if prev_lps >= longest_ngram:
                longest_ngram = prev_lps
                position = i
            if i < max_ngram:
                lps[i] = prev_lps
            if prev_lps == max_ngram:
                prev_lps = lps[max_ngram - 1]
            i += 1
        elif prev_lps != 0:
            prev_lps = lps[prev_lps - 1]
        else:
            i += 1
    if longest_ngram < min_ngram:
        return origin_tokens[:0]
    start_position = total_token - 1 - position + longest_ngram
    k = min(k, total_token - start_position)
    return origin_tokens[start_position:start_position + k]


# --------------------------------------------------------------------------------------
# 2. Rollout-history index
# --------------------------------------------------------------------------------------


def prompt_key(prompt_token_ids: Sequence[int]) -> str:
    """Stable key for a prompt (same prompt tokens -> same key across epochs/processes)."""
    a = np.asarray(prompt_token_ids, dtype=np.int32)
    return hashlib.blake2b(a.tobytes(), digest_size=12).hexdigest()


def _window_hashes(tokens_u64: np.ndarray, n: int) -> np.ndarray:
    """Polynomial hash of every length-n window (wraps mod 2**64)."""
    pows = _BASE ** np.arange(n - 1, -1, -1, dtype=np.uint64)
    win = np.lib.stride_tricks.sliding_window_view(tokens_u64, n)
    with np.errstate(over="ignore"):
        return (win * pows).sum(axis=1, dtype=np.uint64)


def _hash_tail(ctx: np.ndarray, n: int) -> np.uint64:
    pows = _BASE ** np.arange(n - 1, -1, -1, dtype=np.uint64)
    tail = ctx[-n:].astype(np.int64).astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        return (tail * pows).sum(dtype=np.uint64)


@dataclass
class _PromptStore:
    rollouts: list = field(default_factory=list)  # list of (tokens np.int32, out_start, epoch)
    dirty: bool = True
    # built lazily by _build():
    corpus: Optional[np.ndarray] = None  # all rollouts concatenated with _SEP
    pos_epoch: Optional[np.ndarray] = None  # epoch of the rollout each corpus position is in
    pos_end: Optional[np.ndarray] = None  # corpus index where that rollout ends (exclusive)
    by_n: dict = field(default_factory=dict)  # n -> (sorted hashes, continuation positions)


class RolloutHistoryIndex:
    """Per-prompt n-gram index over previous rollouts.

    Usage in a GRPO loop / offline:
        hist = RolloutHistoryIndex(min_n=3, max_n=8, k=8, max_epoch_gap=None)
        hist.add_batch(res, epoch=e)            # res = engine.generate(...) BatchResult
        hist.set_epoch(e + 1)                   # gap filter is relative to this
        draft = hist.propose(prompt_key(p), prompt + out_so_far)

    Args:
        min_n, max_n:   n-gram lengths tried, longest first (like the repo's NgramProposer).
        k:              max tokens proposed per call.
        max_epoch_gap:  ignore rollouts older than (current_epoch - max_epoch_gap). None = keep all.
        keep_last_epochs: drop stored rollouts older than this many epochs on add (memory cap).
        pick:           "vote"   = extend the draft token by token with the majority next token
                                   over all matching positions (best for T=1, where the G
                                   rollouts per prompt diverge), stopping when agreement drops
                                   below `min_vote_frac`;
                        "recent" = follow the single most recent matching rollout.
        min_vote_frac:  for pick="vote", stop extending when the top token's share falls below this.
        max_candidates: cap on matching positions considered (most recent first).
        self_lookup:    if True and history has no match, fall back to prompt lookup on the
                        current context (the plain n-gram drafter). `history=False` in
                        propose() gives the pure fallback.
    """

    def __init__(self, min_n: int = 3, max_n: int = 8, k: int = 8,
                 max_epoch_gap: Optional[int] = None, keep_last_epochs: Optional[int] = None,
                 pick: str = "vote", min_vote_frac: float = 0.0, max_candidates: int = 256,
                 self_lookup: bool = False):
        assert 1 <= min_n <= max_n
        assert pick in ("vote", "recent")
        self.min_n, self.max_n, self.k = min_n, max_n, k
        self.max_epoch_gap, self.keep_last_epochs = max_epoch_gap, keep_last_epochs
        self.pick, self.min_vote_frac, self.max_candidates = pick, min_vote_frac, max_candidates
        self.self_lookup = self_lookup
        self.current_epoch = 0
        self._store: dict[str, _PromptStore] = defaultdict(_PromptStore)
        self.counters = defaultdict(int)

    # ---------------------------------------------------------------- insert

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def add(self, prompt_token_ids: Sequence[int], output_token_ids: Sequence[int], epoch: int,
            key: Optional[str] = None) -> None:
        key = key or prompt_key(prompt_token_ids)
        st = self._store[key]
        toks = np.asarray(list(prompt_token_ids) + list(output_token_ids), dtype=np.int32)
        st.rollouts.append((toks, len(prompt_token_ids), int(epoch)))
        if self.keep_last_epochs is not None:
            lo = int(epoch) - self.keep_last_epochs + 1
            st.rollouts = [r for r in st.rollouts if r[2] >= lo]
        st.dirty = True
        self.current_epoch = max(self.current_epoch, int(epoch))

    def add_batch(self, batch_result, epoch: int) -> None:
        """Insert every Sample of a rollout_engine.BatchResult."""
        for s in batch_result.samples:
            self.add(s.prompt_token_ids, s.output_token_ids, epoch)

    def num_prompts(self) -> int:
        return len(self._store)

    def num_tokens(self) -> int:
        return sum(len(t) for st in self._store.values() for t, _, _ in st.rollouts)

    # ---------------------------------------------------------------- build

    def _build(self, st: _PromptStore) -> None:
        parts, epochs, ends, starts_out = [], [], [], []
        off = 0
        for toks, out_start, ep in st.rollouts:
            parts.append(toks)
            parts.append(np.array([_SEP], dtype=np.int32))
            L = len(toks)
            epochs.append(np.full(L + 1, ep, dtype=np.int32))
            ends.append(np.full(L + 1, off + L, dtype=np.int64))
            starts_out.append(off + out_start)
            off += L + 1
        corpus = np.concatenate(parts) if parts else np.zeros(0, np.int32)
        st.corpus = corpus
        st.pos_epoch = np.concatenate(epochs) if epochs else np.zeros(0, np.int32)
        st.pos_end = np.concatenate(ends) if ends else np.zeros(0, np.int64)
        # position is "inside output region of its rollout" mask
        out_mask = np.zeros(len(corpus), dtype=bool)
        for (toks, out_start, _), s0 in zip(st.rollouts, starts_out):
            out_mask[s0:s0 + len(toks) - out_start] = True
        is_sep = corpus == _SEP
        cu64 = corpus.astype(np.int64).astype(np.uint64) + np.uint64(1)  # SEP -> 0
        sep_cum = np.concatenate([[0], np.cumsum(is_sep)])
        st.by_n = {}
        for n in range(self.min_n, self.max_n + 1):
            if len(corpus) <= n:
                st.by_n[n] = (np.zeros(0, np.uint64), np.zeros(0, np.int64))
                continue
            h = _window_hashes(cu64, n)[:-1]  # window [i, i+n) with continuation at i+n
            cont = np.arange(n, len(corpus), dtype=np.int64)
            ok = (sep_cum[cont] - sep_cum[cont - n] == 0) & out_mask[cont]  # no SEP inside; continuation is output
            h, cont = h[ok], cont[ok]
            order = np.argsort(h, kind="stable")
            st.by_n[n] = (h[order], cont[order])
        st.dirty = False

    # ---------------------------------------------------------------- query

    def _match(self, st: _PromptStore, ctx: np.ndarray) -> Optional[np.ndarray]:
        """Continuation positions for the longest matching n-gram, most recent first."""
        min_epoch = None
        if self.max_epoch_gap is not None:
            min_epoch = self.current_epoch - self.max_epoch_gap
        for n in range(min(self.max_n, len(ctx)), self.min_n - 1, -1):
            hs, cont = st.by_n[n]
            if len(hs) == 0:
                continue
            q = _hash_tail(ctx, n)
            lo, hi = np.searchsorted(hs, q, "left"), np.searchsorted(hs, q, "right")
            if lo == hi:
                continue
            c = cont[lo:hi]
            if min_epoch is not None:
                c = c[st.pos_epoch[c] >= min_epoch]
            if len(c) == 0:
                continue
            # collision check on a few, then trust the hash (64-bit)
            tail = ctx[-n:]
            keep = np.ones(len(c), dtype=bool)
            for j, p in enumerate(c[:8]):
                keep[j] = np.array_equal(st.corpus[p - n:p], tail)
            c = c[keep]
            if len(c) == 0:
                continue
            c = c[np.argsort(-c, kind="stable")][: self.max_candidates]  # later corpus pos = more recent rollout
            return c
        return None

    def _extend(self, st: _PromptStore, cand: np.ndarray, k: int) -> np.ndarray:
        corpus, end = st.corpus, st.pos_end
        if self.pick == "recent":
            p = int(cand[0])
            return corpus[p:min(p + k, int(end[p]))].copy()
        out = []
        P = cand
        for j in range(k):
            live = P + j < end[P]
            P = P[live]
            if len(P) == 0:
                break
            nxt = corpus[P + j]
            vals, cnt = np.unique(nxt, return_counts=True)
            b = int(np.argmax(cnt))
            if cnt[b] / len(P) < self.min_vote_frac:
                break
            out.append(int(vals[b]))
            P = P[nxt == vals[b]]
        return np.asarray(out, dtype=np.int32)

    def propose(self, key: Optional[str], context_token_ids, k: Optional[int] = None,
                history: bool = True) -> np.ndarray:
        """Propose up to k draft tokens to follow `context_token_ids` (prompt + output so far).

        Returns an int32 array, possibly empty. `key` is prompt_key(prompt_token_ids).
        """
        k = self.k if k is None else k
        ctx = np.asarray(context_token_ids, dtype=np.int32)
        self.counters["calls"] += 1
        if history and key is not None and key in self._store:
            st = self._store[key]
            if st.dirty:
                self._build(st)
            cand = self._match(st, ctx)
            if cand is not None:
                d = self._extend(st, cand, k)
                if len(d):
                    self.counters["history_hits"] += 1
                    return d
        if self.self_lookup or not history:
            d = find_longest_ngram_and_propose(ctx, self.min_n, self.max_n, k)
            if len(d):
                self.counters["self_hits"] += 1
            return d.astype(np.int32)
        return np.zeros(0, np.int32)


# --------------------------------------------------------------------------------------
# 3. Offline replay: acceptance of history drafts on rollouts from another checkpoint
# --------------------------------------------------------------------------------------


def replay_one(index: RolloutHistoryIndex, prompt_ids: Sequence[int], output_ids: Sequence[int],
               k: Optional[int] = None, history: bool = True, key: Optional[str] = None) -> dict:
    """Replay one sampled rollout as if it were being generated with history drafts.

    At position t, propose d from (prompt + out[:t]); accept the longest prefix of d that
    equals out[t:]; the verify pass also yields one more token, so advance by m + 1.
    Positions with no proposal advance by 1 (PillarAttn would draft there instead).
    """
    k = index.k if k is None else k
    key = key or prompt_key(prompt_ids)
    out = np.asarray(output_ids, dtype=np.int32)
    ctx_full = np.concatenate([np.asarray(prompt_ids, np.int32), out])
    P = len(prompt_ids)
    t = 0
    steps = proposals = proposed = accepted = 0
    acc_lens = []
    while t < len(out):
        d = index.propose(key, ctx_full[:P + t], k=k, history=history)
        steps += 1
        if len(d) == 0:
            t += 1
            continue
        tgt = out[t:t + len(d)]
        L = min(len(d), len(tgt))
        mism = np.nonzero(d[:L] != tgt[:L])[0]
        m = int(mism[0]) if len(mism) else L
        proposals += 1
        proposed += len(d)
        accepted += m
        acc_lens.append(m)
        t += m + 1
    return {"output_tokens": len(out), "steps": steps, "proposals": proposals,
            "proposed_tokens": proposed, "accepted_tokens": accepted, "acc_lens": acc_lens}


def replay(index: RolloutHistoryIndex, rollouts: Iterable[tuple[Sequence[int], Sequence[int]]],
           k: Optional[int] = None, history: bool = True) -> dict:
    """Aggregate replay over (prompt_ids, output_ids) pairs. Key numbers:

    acceptance_rate   accepted / proposed history tokens (per-token acceptance of the drafter)
    hit_rate          fraction of decode positions where history proposed anything
    covered_frac      fraction of output tokens that came "free" from history
    mean_accept_len   mean accepted tokens per proposal
    steps_per_token   decode steps / output tokens (1.0 = no help; lower is better). This is
                      the history-only view; with PillarAttn behind it the uncovered positions
                      still get sparse drafts.
    """
    tot = defaultdict(int)
    hist_lens = []
    for p, o in rollouts:
        r = replay_one(index, p, o, k=k, history=history)
        for f in ("output_tokens", "steps", "proposals", "proposed_tokens", "accepted_tokens"):
            tot[f] += r[f]
        hist_lens += r["acc_lens"]
    out = dict(tot)
    out["acceptance_rate"] = tot["accepted_tokens"] / max(tot["proposed_tokens"], 1)
    out["hit_rate"] = tot["proposals"] / max(tot["steps"], 1)
    out["covered_frac"] = tot["accepted_tokens"] / max(tot["output_tokens"], 1)
    out["mean_accept_len"] = float(np.mean(hist_lens)) if hist_lens else 0.0
    out["steps_per_token"] = tot["steps"] / max(tot["output_tokens"], 1)
    out["accept_len_hist"] = np.bincount(hist_lens, minlength=(k or index.k) + 1).tolist() if hist_lens else []
    return out


def staleness_matrix(rollouts_by_ckpt: dict, k: int = 8, index_kwargs: Optional[dict] = None,
                     exclude_same_samples: bool = True) -> list[dict]:
    """For every ordered pair (A <= B) of checkpoints: build history from A, replay B.

    rollouts_by_ckpt: {step_or_epoch: [(prompt_ids, output_ids), ...]}, ordered by training step.
    For A == B the history must come from *other* samples than the ones replayed (otherwise a
    rollout matches itself perfectly). With exclude_same_samples=True we split each prompt's
    samples in half: first half -> history, second half -> replay. Use the same split for A < B
    so every cell has the same amount of history.
    """
    index_kwargs = dict(index_kwargs or {})
    ckpts = sorted(rollouts_by_ckpt)

    def halves(rs):
        by_p = defaultdict(list)
        for p, o in rs:
            by_p[prompt_key(p)].append((p, o))
        a, b = [], []
        for v in by_p.values():
            h = len(v) // 2 if exclude_same_samples else len(v)
            a += v[:h]
            b += v[h:] if exclude_same_samples else v
        return a, b

    split = {c: halves(rollouts_by_ckpt[c]) for c in ckpts}
    rows = []
    for ia, A in enumerate(ckpts):
        idx = RolloutHistoryIndex(k=k, **index_kwargs)
        for p, o in split[A][0]:
            idx.add(p, o, epoch=ia)
        for B in ckpts[ia:]:
            r = replay(idx, split[B][1], k=k)
            r.pop("accept_len_hist", None)
            rows.append({"history_ckpt": A, "target_ckpt": B, "gap": ckpts.index(B) - ia, **r})
    return rows