"""Offline benchmarks for adaptive SparseSpec. One engine configuration per process.

  # decode throughput of one (k, budget) config at one context length, for several live batch sizes
  python -O -m adaptive_spec.bench calibrate --ctx 2048 --k 6 --sparsity 0.1 --out calib_sweep.jsonl
  # one GRPO-shaped rollout (prompts x group size), plain SparseSpec vs the 2-D policy
  python -O -m adaptive_spec.bench longtail --mode plain    --out longtail.jsonl
  python -O -m adaptive_spec.bench longtail --mode adaptive --out longtail.jsonl [--policy policy_2d.json]

Build a policy from calibrate rows with `python -m adaptive_spec.policy build`.
A full sweep (all k x budget x ctx) is jobs/templates/calibrate_sweep.sbatch.
k=0 is speculation off: the pillar engine built at k=8 with spec_stride set to 0 (what an adaptive
rollout switches to), so "off" is measured on the same engine and KV pool.
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import rollout_engine as RE
from grpo.data import load_train, tokenize_problems

from .engine import AdaptiveEngine, apply_config
from .policy import DEFAULT_POLICY, AdaptivePolicy, SpecConfig

# PillarAttn draft-KV buffers (SparseSpec constants): selected tokens per request, and in total
MAX_SELECTED_PER_REQ, MAX_TOTAL_DRAFT_KV = 6144, 120_000


def make(a, k):
    eng = RE.make_engine("sparsespec", model_name=a.model, kv_cache="pillar", mem_fraction=a.mem,
                         clip_length=a.clip, max_batch_size=a.max_batch, spec_stride=k if k > 0 else 8,
                         seed=a.seed, **({"budget_ratio": a.sparsity} if a.sparsity is not None else {}))
    if k == 0:
        apply_config(eng, SpecConfig(0))
    if a.checkpoint:
        eng.update_weights_from_checkpoint(a.checkpoint)
    return eng


def load_prompts(tok, n, seed=0, max_prompt_tokens=512):
    items = tokenize_problems(tok, load_train(), max_prompt_tokens, True)
    random.Random(seed).shuffle(items)
    return [x for _, x in items[:n]]


def contexts(a, eng):
    """Prompts extended by `ctx` sampled tokens (cached, so every config sees identical contexts)."""
    base = load_prompts(eng.tokenizer, a.n_ctx_prompts, a.seed)
    path = Path(a.ctx_cache or f"ctx{a.ctx}_cache.json")
    if path.exists() and json.loads(path.read_text()).get("ctx") == a.ctx:
        return json.loads(path.read_text())["prompts"]
    res = eng.generate(base, n=1, max_new_tokens=a.ctx, temperature=a.temperature)
    keep = [base[s.prompt_idx] + list(s.output_token_ids)
            for s in sorted(res.samples, key=lambda s: s.prompt_idx) if s.finish_reason == "length"]
    path.write_text(json.dumps({"ctx": a.ctx, "prompts": keep}))
    print(f"[bench] {len(keep)}/{len(base)} prompts still running at ctx={a.ctx}; cached in {path}")
    return keep


def cmd_calibrate(a):
    """Decode throughput = (tokens(long) - tokens(short)) / (time(long) - time(short)): cancels prefill."""
    cfg = SpecConfig(a.k, a.sparsity)
    eng = make(a, a.k)
    prompts = contexts(a, eng)
    eng.generate(prompts[:4], n=1, max_new_tokens=16, temperature=a.temperature)   # warm-up
    with open(a.out, "a") as out:
        for B in map(int, a.batch_sizes.split(",")):
            if B > len(prompts):
                print(f"[bench] skip B={B}: only {len(prompts)} contexts")
                continue
            if a.k > 0:
                per_req = max(128, int((a.sparsity or 0.05) * (a.ctx + 512 + a.long)) + 1)
                if per_req >= MAX_SELECTED_PER_REQ or B * per_req > MAX_TOTAL_DRAFT_KV:
                    print(f"[bench] skip B={B}: draft KV {B} x {per_req} exceeds the PillarAttn buffers")
                    continue
            reps = []
            for _ in range(a.repeats):
                m = {}
                for L in (a.short, a.long):
                    t = time.perf_counter()
                    res = eng.generate(prompts[:B], n=1, max_new_tokens=L, temperature=a.temperature)
                    m[L] = (time.perf_counter() - t, sum(len(s.output_token_ids) for s in res.samples),
                            res.stats.get("acceptance_rate"))
                dt, dtok = m[a.long][0] - m[a.short][0], m[a.long][1] - m[a.short][1]
                reps.append((dtok / dt if dt > 0 else None, m[a.long][2]))
            tps = statistics.median([r[0] for r in reps if r[0] is not None] or [0]) or None
            row = {"ctx": a.ctx, "B": B, "k": a.k, "sparsity": a.sparsity, "config": cfg.name, "mem": a.mem,
                   "checkpoint": a.checkpoint, "decode_tok_s": tps,
                   "acceptance_rate": statistics.median([r[1] for r in reps if r[1] is not None] or [0]) if a.k else None}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"[bench] {cfg.name:>8s} ctx={a.ctx} B={B:4d}  decode {tps or 0:9.1f} tok/s  "
                  f"acc={row['acceptance_rate']}", flush=True)
    eng.shutdown()


def cmd_longtail(a):
    policy = AdaptivePolicy.from_json(a.policy) if a.mode == "adaptive" else None
    eng = AdaptiveEngine(make(a, max(a.k, policy.max_k()) if policy else a.k), policy, name=a.mode)
    prompts = load_prompts(eng.tokenizer, a.prompts, a.seed)        # same prompts in every mode
    eng.generate(prompts[:2], n=1, max_new_tokens=32, temperature=a.temperature)   # warm-up
    with open(a.out, "a") as out:
        for r in range(a.repeats):
            res = eng.generate(prompts, n=a.group_size, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
            st, lens = res.stats, [len(s.output_token_ids) for s in res.samples]
            row = {"mode": a.mode, "policy": a.policy if policy else None, "k": a.k, "repeat": r,
                   "checkpoint": a.checkpoint, "n": len(lens), "max_new_tokens": a.max_new_tokens,
                   "wall_s": st["wall_time_s"], "out_tok": sum(lens), "tok_s": st["output_throughput_tok_s"],
                   "acceptance_rate": st.get("acceptance_rate"), "len_mean": sum(lens) / len(lens),
                   **{k: st[k] for k in ("t50_s", "t90_s", "t100_s", "tail_s") if k in st},
                   "spec_switches": st.get("spec_switches"), "start_config": st.get("start_config"),
                   "timeline": eng.last_timeline}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"[longtail] {a.mode} rep {r}: wall {row['wall_s']:.1f}s  {row['tok_s']:.0f} tok/s  "
                  f"acc={row['acceptance_rate']}  switches={len(row['spec_switches'] or [])}", flush=True)
    eng.shutdown()


def main(argv=None):
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # `timeout -s USR1` dumps all stacks on a hang
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="Qwen/Qwen3-1.7B")
    common.add_argument("--checkpoint", default="", help="GRPO checkpoint dir to load (default: base model)")
    common.add_argument("--k", type=int, default=8, help="draft length; 0 = speculation off")
    common.add_argument("--sparsity", type=float, default=None, help="drafter budget ratio (default 0.05)")
    common.add_argument("--mem", type=float, default=0.40, help="engine GPU memory fraction (GRPO uses 0.40)")
    common.add_argument("--clip", type=int, default=4608, help="max prompt + output tokens")
    common.add_argument("--max-batch", type=int, default=128)
    common.add_argument("--seed", type=int, default=330)
    common.add_argument("--temperature", type=float, default=1.0)
    common.add_argument("--out", required=True)
    c = sub.add_parser("calibrate", parents=[common])
    c.add_argument("--ctx", type=int, default=2048)
    c.add_argument("--ctx-cache", default="")
    c.add_argument("--n-ctx-prompts", type=int, default=256)
    c.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128")
    c.add_argument("--short", type=int, default=64)
    c.add_argument("--long", type=int, default=320)
    c.add_argument("--repeats", type=int, default=2)
    lt = sub.add_parser("longtail", parents=[common])
    lt.add_argument("--mode", required=True, choices=["plain", "adaptive"])
    lt.add_argument("--policy", default=str(DEFAULT_POLICY))
    lt.add_argument("--prompts", type=int, default=16)
    lt.add_argument("--group-size", type=int, default=8)
    lt.add_argument("--max-new-tokens", type=int, default=4096)
    lt.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "calibrate" and a.ctx + 512 + a.long > a.clip:
        raise SystemExit(f"--clip {a.clip} too small for ctx {a.ctx} + prompt 512 + long {a.long}")
    {"calibrate": cmd_calibrate, "longtail": cmd_longtail}[a.cmd](a)


if __name__ == "__main__":
    main()
