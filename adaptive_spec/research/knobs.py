"""Live draft-length / sparsity knobs on a running SparseSpec engine.

make_engine("sparsespec", spec_stride=k, kv_cache=...) fixes k and the drafter at construction.
Adapting them during a rollout requires writing attributes inside the engine. The attribute
paths depend on SparseSpec internals, so they are configured explicitly rather than inferred:

    hits = knobs.probe(engine)                       # candidate attributes (bench.py probe)
    knobs.save_paths({"k": ["scheduler.spec_stride"], ...})   # -> adaptive_spec/knob_paths.json

Every process (benchmarks, the GRPO job) reads knob_paths.json at import.

Caveat: if SparseSpec captures CUDA graphs per draft length, writing a new k has no effect.
`bench.py probe` verifies that changing k changes throughput and acceptance.
"""
import json
import types
from pathlib import Path

PATHS_FILE = Path(__file__).with_name("knob_paths.json")
KNOB_NAMES = ("k", "sparsity", "enable", "entropy_tau")
PROBE_WORDS = ("stride", "spec", "draft", "budget", "sparsity", "sparse", "topk", "top_k",
               "pillar", "gamma", "lookahead", "num_spec", "entropy")


def load_paths():
    d = json.loads(PATHS_FILE.read_text()) if PATHS_FILE.exists() else {}
    return {n: list(d.get(n, [])) for n in KNOB_NAMES}


KNOB_PATHS = load_paths()


def save_paths(paths):
    """paths: {knob: [attribute path, ...]} for any subset of KNOB_NAMES."""
    for n in KNOB_NAMES:
        if n in paths:
            KNOB_PATHS[n] = list(paths[n])
    PATHS_FILE.write_text(json.dumps(KNOB_PATHS, indent=2))
    return KNOB_PATHS


def live_ok(*names):
    return all(KNOB_PATHS[n] for n in (names or ("k",)))


def _is_tensor(v):
    return hasattr(v, "shape") and hasattr(v, "dtype") and hasattr(v, "numel")


def _is_leaf(v):
    return isinstance(v, (bool, int, float, str, bytes, type(None)))


def _get(obj, path):
    parts = path.split(".")
    for i, part in enumerate(parts):
        if isinstance(obj, dict):
            # a missing *final* dict key reads as None, so optional scheduler kwargs
            # (e.g. `_job_args.entropy_tau`) can be set before they exist
            obj = obj.get(part) if i == len(parts) - 1 else obj[part]
        else:
            obj = getattr(obj, part)
    return obj


def _set(obj, path, value):
    head, _, last = path.rpartition(".")
    parent = _get(obj, head) if head else obj
    if isinstance(parent, dict):
        parent[last] = value
    else:
        setattr(parent, last, value)


def probe(engine, words=PROBE_WORDS, max_depth=5, max_hits=300):
    """Walk the engine's object graph and list scalar attributes whose names look like
    speculation knobs: [(path, value)]."""
    hits, seen = [], set()
    skip = (types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.ModuleType, type)

    def walk(o, path, depth):
        if id(o) in seen or depth > max_depth or len(hits) >= max_hits:
            return
        seen.add(id(o))
        if isinstance(o, dict):
            items = list(o.items())
        elif hasattr(o, "__dict__"):
            items = list(vars(o).items())
        else:
            return
        for name, v in items:
            name = str(name)
            p = f"{path}.{name}" if path else name
            if any(w in name.lower() for w in words):
                if _is_leaf(v):
                    hits.append((p, v))
                elif _is_tensor(v) and v.numel() == 1:
                    hits.append((p, v.item()))
            if not _is_leaf(v) and not _is_tensor(v) and not isinstance(v, skip):
                walk(v, p, depth + 1)

    walk(engine, "", 0)
    return hits


def set_knob(engine, name, value):
    paths = KNOB_PATHS[name]
    if not paths:
        raise NotImplementedError(
            f"knob '{name}' has no attribute path yet: run `python -m adaptive_spec.research.bench probe`, then "
            f"knobs.save_paths({{'{name}': ['<path>']}})")
    for p in paths:
        cur = _get(engine, p)
        if _is_tensor(cur):
            cur.fill_(value)
        elif isinstance(cur, bool) or value is None:
            _set(engine, p, value)
        elif isinstance(cur, (int, float)):
            _set(engine, p, type(cur)(value))
        else:
            _set(engine, p, value)


def apply_config(engine, cfg):
    """Apply cfg (policy.SpecConfig) to a live engine; k == 0 disables speculation.

    The first call records the engine's construction-time k and sparsity. SparseSpec sizes
    its verify/rejection buffers for the constructed k, so a larger k is rejected; build the
    engine at the policy's max k. sparsity=None restores the construction-time budget."""
    d = engine.__dict__.get("_adaptive_built")
    if d is None:
        d = {"k": _get(engine, KNOB_PATHS["k"][0]) if KNOB_PATHS["k"] else None,
             "sparsity": _get(engine, KNOB_PATHS["sparsity"][0]) if KNOB_PATHS["sparsity"] else None}
        engine.__dict__["_adaptive_built"] = d
    if cfg.k == 0:
        if KNOB_PATHS["enable"]:
            set_knob(engine, "enable", False)
        else:
            # With the patched SparseSpec (patches/sparsespec_eos_gate_incall.diff), spec_stride=0 keeps every
            # request in NORMAL mode: plain full-attention decoding on the same engine and KV pool.
            # Switching kv_cache to "full" instead fails in BaseScheduler on the pillar pool (KeyError all_kv_len_arr).
            set_knob(engine, "k", 0)
        return
    if d["k"] is not None and cfg.k > d["k"]:
        raise ValueError(f"policy asks for k={cfg.k} but the engine was built with k={d['k']}; "
                         f"build it with spec_stride >= the policy's max k")
    if KNOB_PATHS["enable"]:
        set_knob(engine, "enable", True)
    set_knob(engine, "k", cfg.k)
    sp = cfg.sparsity if cfg.sparsity is not None else d["sparsity"]
    if sp is not None and KNOB_PATHS["sparsity"]:
        set_knob(engine, "sparsity", sp)


def read_knobs(engine):
    return {n: [(p, _get(engine, p)) for p in KNOB_PATHS[n]] for n in KNOB_NAMES}
