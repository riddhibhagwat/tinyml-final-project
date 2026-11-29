"""Draft-config policy.

Contents:
- SpecConfig
- an analytic roofline + speculation model
- calibration rows -> lookup table
- AdaptivePolicy
- EntropyGate and an offline tau sweep

Nothing here requires an engine, so the module is unit-testable on CPU.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SpecConfig:
    k: int                          # draft length; 0 = speculation off
    sparsity: float | None = None   # drafter KV budget (PillarAttn); None = engine default

    @property
    def name(self):
        if self.k == 0:
            return "off"
        return f"k{self.k}" + (f"_s{self.sparsity:g}" if self.sparsity is not None else "")

    def to_dict(self):
        return {"k": self.k, "sparsity": self.sparsity}

    @classmethod
    def from_dict(cls, d):
        return cls(int(d["k"]), _sparsity(d.get("sparsity")))


# ============================================================ analytic model
@dataclass
class ModelShape:
    n_params: float
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    bytes_per_el: int = 2

    @property
    def kv_bytes_per_token(self):
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.bytes_per_el

    @classmethod
    def from_hf(cls, name):
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(name)
        h = c.hidden_size
        q, kv, L = c.num_attention_heads, c.num_key_value_heads, c.num_hidden_layers
        hd = getattr(c, "head_dim", None) or h // q
        per_layer = h * q * hd + 2 * h * kv * hd + q * hd * h + 3 * h * c.intermediate_size
        emb = c.vocab_size * h * (1 if getattr(c, "tie_word_embeddings", False) else 2)
        return cls(L * per_layer + emb, L, q, kv, hd)


QWEN3_1P7B = ModelShape(n_params=1.72e9, n_layers=28, n_q_heads=16, n_kv_heads=8, head_dim=128)
H100 = {"peak_flops": 989e12, "peak_bw": 3.35e12}   # dense bf16, HBM3 (SXM)


def forward_cost(shape, B, n_tok, ctx, kv_frac=1.0, peak_flops=H100["peak_flops"], peak_bw=H100["peak_bw"]):
    """One forward pass over n_tok new tokens for each of B sequences at context length ctx.

    Weights are read once. Each sequence reads ctx * kv_frac KV entries.
    Returns (lower-bound seconds, arithmetic intensity in FLOP/byte)."""
    attn_ctx = ctx * kv_frac
    flops = B * n_tok * (2 * shape.n_params + 4 * shape.n_layers * shape.n_q_heads * shape.head_dim * attn_ctx)
    nbytes = shape.n_params * shape.bytes_per_el + B * attn_ctx * shape.kv_bytes_per_token
    return max(flops / peak_flops, nbytes / peak_bw), flops / nbytes


def spec_iteration(shape, B, k, ctx, kv_frac, **hw):
    """One SparseSpec iteration costs:
    - k drafter forwards (sparse KV, but they still read all the weights), plus
    - 1 verify forward over k+1 tokens (full KV).
    Returns the plain-decode step time for comparison."""
    t_plain, ai_plain = forward_cost(shape, B, 1, ctx, 1.0, **hw)
    if k == 0:
        return {"t_plain": t_plain, "t_iter": t_plain, "ai_plain": ai_plain, "ai_verify": ai_plain}
    t_draft = k * forward_cost(shape, B, 1, ctx, kv_frac, **hw)[0]
    t_ver, ai_ver = forward_cost(shape, B, k + 1, ctx, 1.0, **hw)
    return {"t_plain": t_plain, "t_iter": t_draft + t_ver, "ai_plain": ai_plain, "ai_verify": ai_ver}


def expected_tokens(alpha, k):
    """Expected tokens emitted per verify step, assuming i.i.d. per-token acceptance alpha
    (Leviathan et al., 2023)."""
    if k == 0:
        return 1.0
    if alpha >= 1:
        return k + 1.0
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def alpha_from_tokens_per_step(tokens, k, tol=1e-6):
    """Invert expected_tokens: per-token alpha that gives `tokens` emitted per verify step."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_tokens(mid, k) < tokens else (lo, mid)
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def predicted_speedup(shape, B, k, ctx, alpha, kv_frac, **hw):
    it = spec_iteration(shape, B, k, ctx, kv_frac, **hw)
    return expected_tokens(alpha, k) * it["t_plain"] / it["t_iter"]


# ============================================================ calibration -> policy
def _sparsity(x):
    """None / NaN (pandas turns a missing sparsity into NaN) -> None, i.e. the engine default."""
    return None if x is None or x != x else float(x)


def build_table(rows, metric="decode_tok_s", min_gain=0.03):
    """rows: one dict per (config, B) with keys B, k, sparsity and `metric`.

    For each B, pick the config with the highest metric. Speculation must beat 'off' by more
    than min_gain (a noise margin), otherwise 'off' is kept.
    Returns [(B, SpecConfig, value)]."""
    by_b = {}
    for r in rows:
        if r.get(metric) is not None:
            by_b.setdefault(int(r["B"]), []).append(r)
    table = []
    for B in sorted(by_b):
        rs = by_b[B]
        best = max(rs, key=lambda r: r[metric])
        off = [r for r in rs if int(r["k"]) == 0]
        if off and best is not off[0] and best[metric] < off[0][metric] * (1 + min_gain):
            best = off[0]
        table.append((B, SpecConfig(int(best["k"]), _sparsity(best.get("sparsity"))), best[metric]))
    return table


class AdaptivePolicy:
    """Maps (number of live sequences[, mean context length]) to a SpecConfig, using a calibrated table.

    table: [(B, SpecConfig)], [(B, SpecConfig, value)] (build_table) or [(B, SpecConfig, value, ctx)]
    (build_table_2d). With ctx values, the nearest calibrated context is selected first, then the
    nearest batch size within it. Both lookups use nearest value in log space, with ties resolved
    toward the larger value (the conservative choice). Without a ctx argument, or without ctx in
    the table, this reduces to the 1-D batch-size policy."""

    def __init__(self, table):
        rows = [(int(t[0]), t[1], (int(t[3]) if len(t) > 3 and t[3] is not None else None)) for t in table]
        if not rows:
            raise ValueError("empty policy table")
        self.by_ctx = {}
        for B, cfg, ctx in rows:
            self.by_ctx.setdefault(ctx, []).append((B, cfg))
        for v in self.by_ctx.values():
            v.sort(key=lambda t: t[0])
        self.ctxs = sorted(c for c in self.by_ctx if c is not None)
        # 1-D view for ctx-unaware callers: the ctx-free table, else the longest calibrated context
        self.table = self.by_ctx.get(None) or self.by_ctx[self.ctxs[-1]]

    @staticmethod
    def _nearest(values, x):
        lx = math.log(max(x, 1))
        return min(values, key=lambda v: (abs(math.log(v) - lx), -v))

    def choose(self, active, ctx=None):
        tab = self.table
        if ctx is not None and self.ctxs:
            tab = self.by_ctx[self._nearest(self.ctxs, ctx)]
        B = self._nearest([t[0] for t in tab], active)
        return next(cfg for b, cfg in tab if b == B)

    @classmethod
    def fixed(cls, cfg):
        return cls([(1, cfg)])

    def describe(self):
        if self.ctxs:
            return {c: [(B, cfg.name) for B, cfg in self.by_ctx[c]] for c in self.ctxs}
        return [(B, cfg.name) for B, cfg in self.table]

    def max_k(self):
        """Largest draft length the policy can choose; the engine must be built with at least this."""
        return max(cfg.k for v in self.by_ctx.values() for _, cfg in v)

    def to_json(self, path, extra=None):
        d = {"table": [{"B": B, **cfg.to_dict(), **({"ctx": c} if c is not None else {})}
                       for c, v in self.by_ctx.items() for B, cfg in v], **(extra or {})}
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text())
        return cls([(r["B"], SpecConfig.from_dict(r), None, r.get("ctx")) for r in d["table"]])


def build_table_2d(rows, metric="decode_tok_s", min_gain=0.03):
    """build_table per calibrated context: [(B, SpecConfig, value, ctx)]."""
    out = []
    for ctx in sorted({int(r["ctx"]) for r in rows}):
        out += [(B, cfg, v, ctx) for B, cfg, v in build_table([r for r in rows if int(r["ctx"]) == ctx],
                                                                metric, min_gain)]
    return out


# ============================================================ entropy gate
def entropy(logits, temperature=1.0):
    """Per-row entropy (nats) of softmax(logits / T)."""
    import torch
    z = logits.float() / max(temperature, 1e-6)
    lse = torch.logsumexp(z, -1)
    return lse - (torch.softmax(z, -1) * z).sum(-1)


class EntropyGate:
    """Entropy-gated drafting, called from inside SparseSpec's draft loop.

    Usage:
    - Call gate.reset(B, k, device) before drafting.
    - For each draft position j (0-based), right after the drafter computes logits_j and
      before sampling the token, call stop = gate.step(j, logits_j).

    Behaviour:
    - A sequence whose drafter entropy exceeds tau at position j keeps only positions < j.
    - Positions < min_len are never gated.
    - Once a fraction stop_frac of the batch is gated, step() returns True. The loop should
      then break *before* sampling position j, so every sequence keeps at most j draft tokens.

    keep_mask() gives a [B, k] bool mask of the draft positions that go to verification."""

    def __init__(self, tau, stop_frac=1.0, temperature=1.0, min_len=1):
        self.tau, self.stop_frac, self.temperature, self.min_len = tau, stop_frac, temperature, min_len
        self.lengths, self.k = None, 0

    def reset(self, B, k, device="cpu"):
        import torch
        self.k = k
        self.lengths = torch.full((B,), k, dtype=torch.long, device=device)

    def step(self, j, logits_j):
        if j >= self.min_len:
            hot = entropy(logits_j, self.temperature) > self.tau
            newly = hot & (self.lengths > j)
            self.lengths[newly] = j
        stop = bool((self.lengths <= j).float().mean().item() >= self.stop_frac) and j >= self.min_len
        if stop:
            self.lengths.clamp_(max=j)
        return stop

    def keep_mask(self):
        import torch
        return torch.arange(self.k, device=self.lengths.device)[None, :] < self.lengths[:, None]


def tau_sweep(ent, accepted, taus, min_len=1):
    """Offline what-if for the gate.

    Inputs come from logged draft steps (log_entropy=True), both [N, k]:
    - ent: drafter entropy at each draft position.
    - accepted: whether the verifier accepted that position.

    Returns, for each tau:
    - draft_len: mean tokens drafted.
    - accepted_len: mean accepted tokens that are kept.
    - accepted_lost_frac: share of accepted tokens the gate throws away.
    - accept_per_draft: accepted / drafted."""
    import torch
    N, k = ent.shape
    pos = torch.arange(k)
    acc = accepted.int().cumprod(1).bool()           # prefix-closed: accepted only if all earlier were
    base = acc.sum().clamp(min=1).float()
    rows = []
    for tau in taus:
        hot = (ent > tau) & (pos[None] >= min_len)
        first = torch.where(hot.any(1), hot.int().argmax(1), torch.full((N,), k))
        keep = pos[None] < first[:, None]
        kept = (acc & keep).sum(1).float()
        rows.append({"tau": float(tau), "draft_len": float(first.float().mean()),
                     "accepted_len": float(kept.mean()),
                     "accepted_lost_frac": float(1 - kept.sum() / base),
                     "accept_per_draft": float(kept.sum() / first.sum().clamp(min=1))})
    return rows


def sweep_inputs_from_log(log, k, lag=1):
    """Rounds logged by the patched SparseSpec scheduler (`entropy_log`: one (entropies, n_accepted)
    per verify round) -> (E, accepted), both [N, k], for tau_sweep.

    The patched gate decides whether to draft position j from the entropy of position j-1-lag
    (lag = 1 with async CPU, 0 without), so E[:, j] holds that entropy. Positions with no entropy
    available yet get -inf, i.e. they are never gated. Only full-length rounds are used."""
    import math
    import torch
    rows = [(e, n) for e, n in log if len(e) == k and not any(math.isnan(x) for x in e)]
    if not rows:
        return None, None
    ent = torch.tensor([e for e, _ in rows], dtype=torch.float32)
    n_acc = torch.tensor([n for _, n in rows])
    E = torch.full_like(ent, float("-inf"))
    s = 1 + lag
    if s < k:
        E[:, s:] = ent[:, :k - s]
    accepted = torch.arange(k)[None] < n_acc[:, None]
    return E, accepted
