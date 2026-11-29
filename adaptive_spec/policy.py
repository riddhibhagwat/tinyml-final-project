"""2-D speculation policy: (live sequences, mean context length) -> (draft length k, drafter budget).

The policy is a lookup table measured offline (`adaptive_spec.bench calibrate`). For each
calibrated context length and live batch size B it stores the configuration with the highest
decode throughput; speculation is kept off (k=0) unless it beats plain decoding by more than
`min_gain` (3%).

    python -m adaptive_spec.policy build --sweep calib_sweep.jsonl --out policy_2d.json
    python -m adaptive_spec.policy show  policy_2d.json

JSON format: {"table": [{"ctx": 2048, "B": 64, "k": 4, "sparsity": 0.1}, ...], ...metadata}.
`sparsity` is the drafter budget (fraction of the KV cache the drafter attends to); null means
the engine default (0.05). k=0 means speculation off (plain decoding on the same engine).
"""
import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_POLICY = Path(__file__).with_name("policy_2d.json")


@dataclass(frozen=True)
class SpecConfig:
    k: int                            # draft length; 0 = speculation off
    sparsity: Optional[float] = None  # drafter budget ratio; None = engine default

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


def _sparsity(x):
    """None / NaN -> None (engine default)."""
    return None if x is None or x != x else float(x)


class AdaptivePolicy:
    """Nearest-neighbour lookup in a calibrated (ctx, B) table.

    The nearest calibrated context is selected first, then the nearest batch size within it.
    Both use log-space distance; ties go to the larger value. Unmeasured cells are never chosen.
    """

    def __init__(self, rows):
        """rows: iterable of (ctx, B, SpecConfig)."""
        self.by_ctx = {}
        for ctx, B, cfg in rows:
            self.by_ctx.setdefault(int(ctx), []).append((int(B), cfg))
        if not self.by_ctx:
            raise ValueError("empty policy table")
        for v in self.by_ctx.values():
            v.sort(key=lambda t: t[0])
        self.ctxs = sorted(self.by_ctx)

    @staticmethod
    def _nearest(values, x):
        lx = math.log(max(x, 1))
        return min(values, key=lambda v: (abs(math.log(v) - lx), -v))

    def choose(self, n_live, ctx):
        tab = self.by_ctx[self._nearest(self.ctxs, ctx)]
        B = self._nearest([b for b, _ in tab], n_live)
        return next(cfg for b, cfg in tab if b == B)

    def max_k(self):
        """Largest k the policy can choose; the engine must be built with spec_stride >= this."""
        return max(cfg.k for v in self.by_ctx.values() for _, cfg in v)

    def describe(self):
        return {c: [(B, cfg.name) for B, cfg in self.by_ctx[c]] for c in self.ctxs}

    def to_json(self, path, extra=None):
        table = [{"ctx": c, "B": B, **cfg.to_dict()} for c in self.ctxs for B, cfg in self.by_ctx[c]]
        Path(path).write_text(json.dumps({"table": table, **(extra or {})}, indent=2))

    @classmethod
    def from_json(cls, path=DEFAULT_POLICY):
        d = json.loads(Path(path).read_text())
        return cls((r["ctx"], r["B"], SpecConfig.from_dict(r)) for r in d["table"])


def build_policy(rows, metric="decode_tok_s", min_gain=0.03):
    """rows: calibration rows with keys ctx, B, k, sparsity and `metric` (one per config x B x ctx).

    Per (ctx, B): the highest-throughput config, unless it beats k=0 by no more than min_gain."""
    cells = {}
    for r in rows:
        if r.get(metric) is not None:
            cells.setdefault((int(r["ctx"]), int(r["B"])), []).append(r)
    out = []
    for (ctx, B), rs in sorted(cells.items()):
        best = max(rs, key=lambda r: r[metric])
        off = [r for r in rs if int(r["k"]) == 0]
        if off and best[metric] < off[0][metric] * (1 + min_gain):
            best = off[0]
        out.append((ctx, B, SpecConfig.from_dict(best)))
    return AdaptivePolicy(out)


def _table_text(policy):
    Bs = sorted({B for v in policy.by_ctx.values() for B, _ in v})
    lines = ["ctx \\ B | " + " | ".join(map(str, Bs))]
    for c in policy.ctxs:
        cell = dict(policy.by_ctx[c])
        lines.append(f"{c} | " + " | ".join(cell[B].name if B in cell else "." for B in Bs))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a policy from calibration rows")
    b.add_argument("--sweep", nargs="+", required=True, help="calibration JSONL file(s)")
    b.add_argument("--out", required=True)
    b.add_argument("--min-gain", type=float, default=0.03)
    s = sub.add_parser("show", help="print a policy as a ctx x B table")
    s.add_argument("policy", nargs="?", default=str(DEFAULT_POLICY))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        rows = [json.loads(l) for f in a.sweep for l in open(f) if l.strip()]
        pol = build_policy(rows, min_gain=a.min_gain)
        pol.to_json(a.out, {"source": [str(f) for f in a.sweep], "min_gain": a.min_gain, "metric": "decode_tok_s"})
        print(_table_text(pol))
    else:
        print(_table_text(AdaptivePolicy.from_json(a.policy)))


if __name__ == "__main__":
    main()
