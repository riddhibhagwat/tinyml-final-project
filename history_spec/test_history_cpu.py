"""CPU tests for the history-draft scheduler patch (no GPU, no model).

1. exactness: _hist_resolve_batch with one-hot drafts reproduces the target distribution;
2. state machine: probe -> feed -> resolve on a fake request keeps token_ids / KV length consistent.
Run: python -m history_spec.test_history_cpu   (needs the patched SparseSpec on PYTHONPATH)
"""
import array
import types

import enum
import importlib.util
import os
import sys

import numpy as np
import torch


def _load_spec_scheduler():
    """Import the patched serve/scheduler/spec_scheduler.py with its GPU-only dependencies stubbed
    (importing SparseSpec's model / KV modules initialises CUDA)."""
    root = os.environ.get("SPARSESPEC_ROOT")
    assert root, "set SPARSESPEC_ROOT to the patched SparseSpec clone"

    class Request:
        class ReqExecType(enum.Enum):
            NORMAL = 0
            DRAFT = 1
            VERIFY = 2
            STALL = 3

    class _Base:
        pass

    stubs = {"serve.model.model": {"KVPool": object, "Transformer": object},
             "serve.request.kv_cache_ptr.base": {"FullCachePtr": object},
             "serve.request.request": {"Request": Request},
             "serve.sampling.rejection_sampler": {"RejectionSampler": type("RS", (), {"MAX_SPEC_LEN": 32})},
             "serve.scheduler.scheduler": {"BaseScheduler": _Base},
             "serve.utils": {"wandb_logger": None}}
    for name, attrs in stubs.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    spec = importlib.util.spec_from_file_location(
        "patched_spec_scheduler", os.path.join(root, "serve/scheduler/spec_scheduler.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SpecScheduler, Request


SpecScheduler, Request = _load_spec_scheduler()

R = Request.ReqExecType


def bare_scheduler(proposer=None):
    s = object.__new__(SpecScheduler)
    s.history_proposer, s.history_max_draft, s.history_min_draft = proposer, 8, 1
    s.history_probe_every, s.history_stats, s.spec_stride = 4, {}, 0
    s.async_on, s.eos_token_id, s._args = True, [99], {"chunk_size": 256}
    return s


def test_exact(n=200_000, V=6, m=3, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1)
    p = torch.rand(m + 1, V, generator=g); p = p / p.sum(-1, keepdim=True)   # target at each position
    drafts = [2, 4, 1]
    probs = p.repeat(n, 1)                                   # request i uses rows i*(m+1) .. +m
    ids = torch.multinomial(probs, 1).squeeze(-1).numpy()    # the sampler's own draws (bonus rows)
    sched = bare_scheduler()
    reqs = []
    for i in range(n):
        r = types.SimpleNamespace(token_ids=array.array("i", [7, 7] + drafts), _hist_m=m,
                                  _hist_rows=(i * (m + 1), (i + 1) * (m + 1)))
        reqs.append(r)
    res = sched._hist_resolve_batch(reqs, ids, probs)
    outs = [res[id(r)][0] for r in reqs]
    # position 0 marginal must be p[0]
    f0 = np.bincount([o[0] for o in outs], minlength=V) / n
    err0 = np.abs(f0 - p[0].numpy()).max()
    # position 1, conditioned on position 0 == drafts[0] (then it was produced in this round), must be p[1]
    o1 = [o[1] for o in outs if o[0] == drafts[0]]
    f1 = np.bincount(o1, minlength=V) / len(o1)
    err1 = np.abs(f1 - p[1].numpy()).max()
    # accepted count: P(n_acc >= j) = prod p_i(d_i)
    nacc = np.array([res[id(r)][1] for r in reqs])
    pa = np.cumprod([p[j, drafts[j]].item() for j in range(m)])
    erra = max(abs((nacc >= j + 1).mean() - pa[j]) for j in range(m))
    print(f"exactness: max |freq - p| pos0 {err0:.4f}  pos1|pos0=d0 {err1:.4f}  P(acc>=j) {erra:.4f}")
    assert err0 < 0.006 and err1 < 0.01 and erra < 0.006


class FakeKV:
    def __init__(self, n):
        self.len_kv_cache = n

    def retract_tokens(self, k):
        assert 0 <= k <= self.len_kv_cache
        self.len_kv_cache -= k


class FakeReq(types.SimpleNamespace):
    @property
    def len_token_ids(self):
        return len(self.token_ids)

    @property
    def len_kv_cache(self):
        return self.kv_cache_ptr.len_kv_cache

    @property
    def len_oracle_ctx(self):
        return self.len_input + self.len_output

    @property
    def prefilled(self):
        return self.len_token_ids > self.len_input

    def retire(self):
        self.retired = True


def test_state_machine():
    V = 128
    class Prop:
        def has(self, r): return True
        def __call__(self, r, k): return [5, 6, 7][:k]
    sched = bare_scheduler(Prop())
    prompt = [1, 2, 3]
    # NORMAL request right after update(t): placeholder appended, KV holds everything before it
    r = FakeReq(token_ids=array.array("i", prompt + [10, 11, -233]), len_input=3, len_output=50,
                status=R.NORMAL, kv_cache_ptr=FakeKV(5), token_indptr=(0, 1), _hist_since=10)
    sched._hist_maybe_probe(r)
    assert r._hist_state == "probe" and r.status == R.STALL and not hasattr(r, "token_indptr")
    # pass t+1: the placeholder's token (row 0 of the last forward) arrives
    ids = np.array([12] + [0] * 20)
    done, rem = [], []
    assert not sched._hist_update(0, r, array.array("i", [0, 0]), ids, None, {}, done, rem)
    assert list(r.token_ids) == prompt + [10, 11, 12, 5, 6, 7] and r._hist_state == "feed" and r.status == R.NORMAL
    # pass t+2: the forward feeds [12, 5, 6, 7] -> KV += 4
    r.kv_cache_ptr.len_kv_cache += 4
    assert r.len_kv_cache == r.len_token_ids
    rem = []
    sched._hist_update(3, r, array.array("i", [0, 2, 3, 5, 9]), ids, None, {}, done, rem)
    assert r._hist_state == "resolve" and r._hist_rows == (5, 9) and r.status == R.STALL
    # pass t+3: resolve with probs that accept 5 and 6 surely, reject 7 surely, recovered -> token 40
    probs = torch.zeros(12, V)
    probs[5, 5] = 1; probs[6, 6] = 1; probs[7, 40] = 1; probs[8, 0] = 1
    res = sched._hist_resolve_batch([r], np.zeros(12, dtype=np.int64), probs)
    assert res[id(r)] == ([5, 6, 40], 2), res[id(r)]
    calls = []
    sched.history_verified = lambda *a: calls.append(a)
    sched.history_proposer = None      # no further drafts
    rem = []
    may_draft = sched._hist_update(0, r, array.array("i", [0, 0]), ids, probs, res, done, rem)
    assert list(r.token_ids) == prompt + [10, 11, 12, 5, 6, 40], list(r.token_ids)
    # KV: had prompt+10,11,12,5,6,7 (9); keep through 6 (8) -> last token 40 not in KV
    assert r.len_kv_cache == r.len_token_ids - 1 == 8
    assert r._hist_state is None and r.status == R.NORMAL and may_draft and rem == [r]
    (_, base, row0, _, out, nacc), = calls
    assert base == 6 and row0 == 5 and out == [5, 6, 40] and nacc == 2   # token 5 is at index 6
    # EOS inside a round ends the request and cuts after it
    sched.history_proposer = Prop()
    r2 = FakeReq(token_ids=array.array("i", prompt + [10, 5, 6, 7]), len_input=3, len_output=50,
                 status=R.STALL, kv_cache_ptr=FakeKV(7), _hist_state="resolve", _hist_m=3, _hist_rows=(0, 4))
    done, rem = [], []
    sched.history_verified = lambda *a: None
    sched._hist_update(0, r2, None, None, probs, {id(r2): ([5, 99], 1)}, done, rem)
    assert done == [r2] and list(r2.token_ids) == prompt + [10, 5, 99] and r2.retired
    print("state machine: probe -> feed -> resolve -> normal, EOS cut: ok", sched.history_stats)


if __name__ == "__main__":
    test_exact()
    test_state_machine()
    print("all history CPU tests passed")
