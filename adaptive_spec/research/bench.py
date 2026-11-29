"""Offline benchmarks. Each process uses one engine configuration; batch scripts iterate over configurations.

  python -O -m adaptive_spec.research.bench probe     --checkpoint CK
  python -O -m adaptive_spec.research.bench calibrate --k 8 --checkpoint CK --out calib.jsonl
  python -O -m adaptive_spec.research.bench longtail  --mode adaptive --policy policy.json --checkpoint CK --out longtail.jsonl
  python    -m adaptive_spec.research.bench gatecheck --k 8 --out gatecheck.json     # lossless check + entropy tau sweep
  python -O -m adaptive_spec.research.bench stress    --async-cpu 1 --rollouts 12      # engine stability under GRPO load

k = 0 (speculation off) uses the pillar engine with spec_stride=0 by default, or a separate
kv_cache="full" engine with --off-engine full. `probe` verifies that this disables speculation
in the installed SparseSpec version.
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import rollout_engine as RE
from grpo.data import load_train, tokenize_problems

from . import knobs
from .gpumon import GpuSampler
from .policy import AdaptivePolicy, SpecConfig
from .segmented import TAIL_KEYS, InCallAdaptiveEngine, SegmentedEngine


def make(a, k, kv_cache):
    extra = {}
    if getattr(a, "sparsity", None) is not None:
        if not a.sparsity_kwarg:
            raise SystemExit("--sparsity needs --sparsity-kwarg (the make_engine argument name for PillarAttn sparsity)")
        extra[a.sparsity_kwarg] = a.sparsity
    # k=0 ("off"): by default the production path, i.e. the pillar engine built at the usual k with
    # spec_stride set to 0 live (what an adaptive rollout switches to). --off-engine full builds a separate
    # full-KV engine instead.
    off_full = k == 0 and getattr(a, "off_engine", "pillar") == "full"
    eng = RE.make_engine("sparsespec", model_name=a.model, kv_cache="full" if off_full else kv_cache,
                         mem_fraction=a.mem, clip_length=a.clip, max_batch_size=a.max_batch,
                         spec_stride=1 if off_full else (k if k > 0 else 8), seed=a.seed, **extra)
    if k == 0 and not off_full:
        knobs.apply_config(eng, SpecConfig(0))
    if getattr(a, "async_cpu", None) is not None:
        # SparseSpec scheduler mode; the scheduler is rebuilt from _job_args on every generate()
        eng._job_args["async_cpu"] = bool(a.async_cpu)
    if a.checkpoint:
        eng.update_weights_from_checkpoint(a.checkpoint)
    return eng


def load_prompts(tok, n, seed=0, max_prompt_tokens=512):
    items = tokenize_problems(tok, load_train(), max_prompt_tokens, True)
    random.Random(seed).shuffle(items)
    return [x for _, x in items[:n]]


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# ---------------------------------------------------------------- probe
def cmd_probe(a):
    eng = make(a, a.k, a.kv_cache)
    print("\n# candidate knob attributes (path = value):")
    for p, v in knobs.probe(eng):
        print(f"  {p} = {v!r}")
    print("\n# configured knob paths:", json.dumps(knobs.KNOB_PATHS))
    if not knobs.live_ok("k"):
        print("\nNo 'k' path configured yet. Pick paths from the list above, then in the notebook:\n"
              "  knobs.save_paths({'k': [...], 'sparsity': [...], 'enable': [...]}) and re-run probe.")
        return
    prompts = load_prompts(eng.tokenizer, 8, a.seed)
    print("\n# live k change check (8 sequences x 256 tokens). Throughput/acceptance must move with k;")
    print("# if they don't, k is baked in at construction (e.g. CUDA graphs) and needs a SparseSpec patch.")
    for k in (2, 4, 8, a.k):
        knobs.apply_config(eng, SpecConfig(k))
        t = time.perf_counter()
        res = eng.generate(prompts, n=1, max_new_tokens=256, temperature=1.0)
        dt = time.perf_counter() - t
        ntok = sum(len(s.output_token_ids) for s in res.samples)
        print(f"  k={k:2d}: {ntok / dt:8.1f} tok/s  acceptance={res.stats.get('acceptance_rate')}  "
              f"knobs={knobs.read_knobs(eng)['k']}")
    if knobs.live_ok("enable"):
        knobs.apply_config(eng, SpecConfig(0))
        t = time.perf_counter()
        res = eng.generate(prompts, n=1, max_new_tokens=256, temperature=1.0)
        print(f"  off : {sum(len(s.output_token_ids) for s in res.samples) / (time.perf_counter() - t):8.1f} tok/s  "
              f"acceptance={res.stats.get('acceptance_rate')}")
    eng.shutdown()


# ---------------------------------------------------------------- calibrate
def contexts(a, eng):
    """Prompts extended by ~ctx generated tokens, so the KV cache resembles a GRPO long tail.

    The result is cached to a file so that every configuration uses identical contexts."""
    base = load_prompts(eng.tokenizer, a.n_ctx_prompts, a.seed)
    if a.ctx <= 0:
        return base
    path = Path(a.ctx_cache)
    if path.exists():
        d = json.loads(path.read_text())
        if d.get("ctx") == a.ctx:
            return d["prompts"]
    res = eng.generate(base, n=1, max_new_tokens=a.ctx, temperature=a.temperature)
    keep = [base[s.prompt_idx] + list(s.output_token_ids)
            for s in sorted(res.samples, key=lambda s: s.prompt_idx) if s.finish_reason == "length"]
    path.write_text(json.dumps({"ctx": a.ctx, "prompts": keep}))
    print(f"[bench] {len(keep)}/{len(base)} prompts still running at ctx={a.ctx}; cached in {path}")
    return keep


def cmd_calibrate(a):
    cfg = SpecConfig(a.k, a.sparsity)
    eng = make(a, a.k, a.kv_cache)
    prompts = contexts(a, eng)
    eng.generate(prompts[:4], n=1, max_new_tokens=16, temperature=a.temperature)   # warm-up
    out = open(a.out, "a")
    for B in [int(x) for x in a.batch_sizes.split(",")]:
        if B > len(prompts):
            print(f"[bench] skip B={B}: only {len(prompts)} contexts")
            continue
        if a.k > 0:
            # PillarAttn draft-KV buffers: <= 6144 selected tokens per request and 128K in total
            sp = a.sparsity if a.sparsity is not None else 0.05
            per_req = max(128, -(-int(sp * (a.ctx + 512 + a.long)) // 1) + 1)
            if per_req >= 6144 or B * per_req > 120_000:
                print(f"[bench] skip B={B}: draft KV {B} x {per_req} exceeds the PillarAttn buffers")
                continue
        reps = []
        for _ in range(a.repeats):
            m = {}
            for L in (a.short, a.long):
                with GpuSampler() as g:
                    t = time.perf_counter()
                    res = eng.generate(prompts[:B], n=1, max_new_tokens=L, temperature=a.temperature)
                    dt = time.perf_counter() - t
                m[L] = {"dt": dt, "tok": sum(len(s.output_token_ids) for s in res.samples),
                        "finished": sum(s.finish_reason != "length" for s in res.samples) / B,
                        "acc": res.stats.get("acceptance_rate"), "gpu": g.summary()}
            # long - short cancels prefill and fixed per-call overhead, leaving pure decode
            dec_t, dec_tok = m[a.long]["dt"] - m[a.short]["dt"], m[a.long]["tok"] - m[a.short]["tok"]
            reps.append({"decode_tok_s": dec_tok / dec_t if dec_t > 0 else None,
                         "acceptance_rate": m[a.long]["acc"], "frac_finished": m[a.long]["finished"],
                         "gpu_util": m[a.long]["gpu"].get("gpu_util"), "mem_util": m[a.long]["gpu"].get("mem_util")})
        row = {"B": B, "k": a.k, "sparsity": a.sparsity, "config": cfg.name, "ctx": a.ctx, "mem": a.mem,
               "off_engine": (a.off_engine if a.k == 0 else None),
               "checkpoint": a.checkpoint,
               **{key: _med(r[key] for r in reps) for key in ("decode_tok_s", "acceptance_rate", "gpu_util", "mem_util")},
               "frac_finished": max(r["frac_finished"] for r in reps), "reps": reps}
        row["per_seq_tok_s"] = row["decode_tok_s"] / B if row["decode_tok_s"] else None
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"[bench] {cfg.name:>8s} B={B:4d}  decode {row['decode_tok_s'] or 0:9.1f} tok/s  "
              f"acc={row['acceptance_rate']}  gpu={row['gpu_util']} mem={row['mem_util']}  "
              f"finished={row['frac_finished']:.2f}", flush=True)
    out.close()
    eng.shutdown()


# ---------------------------------------------------------------- long tail
def cmd_longtail(a):
    policy = AdaptivePolicy.from_json(a.policy) if a.mode.startswith("adaptive") else None
    # SparseSpec buffers are sized for the constructed k: build at the policy's max k
    eng = make(a, max(a.k, policy.max_k()) if policy is not None else a.k, a.kv_cache)
    if a.mode.endswith("_entropy"):
        knobs.set_knob(eng, "entropy_tau", a.entropy_tau)
    incall = a.mode.startswith("adaptive_incall")
    seg = 0 if (a.mode == "unsegmented" or incall) else a.segment_tokens
    # unsegmented at a non-default config is a static baseline: "static_off" = plain decoding throughout,
    # "static_k4_s0.1" = the policy's large-batch config used for the whole rollout
    label = a.mode
    if a.mode == "unsegmented" and (a.k != 8 or a.sparsity is not None):
        label = "static_" + SpecConfig(a.k, a.sparsity).name
    if incall or a.mode == "unsegmented":
        # one generate() call; the wrapper records the live-count timeline (tail metrics) and, for
        # adaptive_incall*, hands the policy to the patched scheduler
        wrapped = InCallAdaptiveEngine(eng, policy if incall else None, name=label)
    else:
        wrapped = SegmentedEngine(eng, policy, seg, name=label)
    prompts = load_prompts(eng.tokenizer, a.prompts, a.seed)        # same prompts in every mode
    wrapped.generate(prompts[:2], n=1, max_new_tokens=32, temperature=a.temperature)   # warm-up
    out = open(a.out, "a")
    for r in range(a.repeats):
        with GpuSampler() as g:
            res = wrapped.generate(prompts, n=a.group_size, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
        lens = [len(s.output_token_ids) for s in res.samples]
        st = res.stats
        row = {"mode": label, "k": a.k, "sparsity": a.sparsity, "entropy_tau": a.entropy_tau if a.mode.endswith("_entropy") else None,
               "repeat": r, "checkpoint": a.checkpoint, "segment_tokens": seg, "n": len(lens),
               "wall_s": st["wall_time_s"], "out_tok": sum(lens), "tok_s": st["output_throughput_tok_s"],
               "acceptance_rate": st.get("acceptance_rate"), "len_mean": sum(lens) / len(lens), "len_max": max(lens),
               "frac_truncated": st.get("frac_truncated"), "prefill_tokens": st.get("prefill_tokens"),
               "n_segments": st.get("n_segments"), **{k: st[k] for k in TAIL_KEYS if k in st},
               "spec_switches": st.get("spec_switches"), "start_config": st.get("start_config"),
               **g.summary(), "timeline": wrapped.last_timeline}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"[longtail] {label} rep {r}: wall {row['wall_s']:.1f}s  {row['tok_s']:.0f} tok/s  "
              f"tail {row.get('tail_s', float('nan')):.1f}s  acc={row['acceptance_rate']}", flush=True)
    out.close()
    eng.shutdown()


# ---------------------------------------------------------------- entropy gate
def _set_gate(eng, tau, min_len=1, log=None):
    eng._job_args["entropy_tau"] = tau
    eng._job_args["entropy_min_len"] = min_len
    eng._job_args["entropy_log"] = log


def _round_lens(log):
    return statistics.mean(len(e) for e, _ in log) if log else None


def _tie_report(a, prompts, ref, outs):
    """Score each divergence from ref with an fp32 HF copy of the model.

    Reports whether both tokens are in the fp32 top-2 and their logit gap. Divergences at
    near-ties are attributed to bf16 kernel numerics (different verify widths), not to the algorithm."""
    import torch
    from transformers import AutoModelForCausalLM
    src = a.checkpoint or a.model
    m = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32).cuda().eval()
    rows = []
    with torch.no_grad():
        for name, out in outs.items():
            for pi, (x, y) in enumerate(zip(ref, out)):
                i = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), None)
                if i is None:
                    continue
                ctx = torch.tensor([list(prompts[pi]) + x[:i]], device="cuda")
                lg = m(ctx).logits[0, -1].float()
                top = torch.topk(lg, 5)
                order = top.indices.tolist()
                rows.append({"run": name, "prompt": pi, "pos": i, "ref_tok": x[i], "out_tok": y[i],
                             "ref_rank": order.index(x[i]) if x[i] in order else None,
                             "out_rank": order.index(y[i]) if y[i] in order else None,
                             "gap_ref_out": float(lg[x[i]] - lg[y[i]]),
                             "gap_top12": float(top.values[0] - top.values[1])})
    del m
    torch.cuda.empty_cache()
    return rows


def cmd_gatecheck(a):
    """Entropy-gate validation in three parts.

    1) Lossless check at T=0 against gate-off k=8: gate forced on (tau=-1), static k=2/4 without
       the gate (numerics control), and speculation off (k=0). Divergences are scored with an fp32
       model (_tie_report).
    2) Entropy log at T=1, used for an offline tau sweep.
    3) Throughput with speculation off, gate off, and the gate at several taus."""
    from .policy import sweep_inputs_from_log, tau_sweep
    eng = make(a, a.k, "pillar")
    lag = 1 if eng._job_args.get("async_cpu") else 0
    res_all = {"k": a.k, "lag": lag, "checkpoint": a.checkpoint}
    prompts = load_prompts(eng.tokenizer, 8, a.seed)
    N = a.check_tokens

    def greedy():
        t = time.perf_counter()
        r = eng.generate(prompts, n=1, max_new_tokens=N, temperature=0.0)
        dt = time.perf_counter() - t
        # SparseSpec may accept a whole draft past max_new_tokens: compare the first N tokens only
        return [list(s.output_token_ids)[:N] for s in sorted(r.samples, key=lambda s: s.prompt_idx)], r.stats, dt

    def compare(ref, out):
        same = sum(x == y for x, y in zip(ref, out))
        first = [next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
                 if x != y else None for x, y in zip(ref, out)]
        return {"identical": same, "of": len(ref), "first_mismatch": first}

    print("\n# 1) lossless check, T=0, 8 prompts x", N, "tokens (first N compared)", flush=True)
    _set_gate(eng, None)
    ref, st, dt = greedy()
    rows, outs = {"gate_off_k8": {"acc": st.get("acceptance_rate"), "wall_s": dt}}, {}

    def run(name, cfg_k, tau=None, ml=1):
        log = [] if tau is not None else None
        knobs.apply_config(eng, SpecConfig(cfg_k))
        _set_gate(eng, tau, ml, log)
        out, st, dt = greedy()
        rows[name] = {**compare(ref, out), "acc": st.get("acceptance_rate"), "wall_s": dt,
                      "mean_draft_len": _round_lens(log) if log is not None else None}
        outs[name] = out

    run("gate_off_k8_repeat", a.k)
    run("static_k2_no_gate", 2)
    run("static_k4_no_gate", 4)
    for ml in (1, 3, 5):
        run(f"forced_gate_min{ml}", a.k, -1.0, ml)
    try:
        run("spec_off_k0", 0)
    except Exception as e:
        import traceback
        traceback.print_exc()
        rows["spec_off_k0"] = {"error": repr(e)}
    knobs.apply_config(eng, SpecConfig(a.k))
    _set_gate(eng, None)
    for name, r in rows.items():
        print(f"  {name:22s} {json.dumps(r)}", flush=True)
    res_all["lossless"] = rows
    ties = _tie_report(a, prompts, ref, outs)
    print("\n  divergences scored by an fp32 HF model (rank 0/1 = its top-2; gap in logits):")
    for t in ties:
        print(f"  {t['run']:20s} p{t['prompt']} pos {t['pos']:3d}  ranks ref={t['ref_rank']} out={t['out_rank']}  "
              f"gap ref-out={t['gap_ref_out']:+.3f}  top1-top2={t['gap_top12']:.3f}")
    res_all["divergences"] = ties
    if ties:
        print(f"  max |gap ref-out| = {max(abs(t['gap_ref_out']) for t in ties):.3f}; "
              f"all within fp32 top-2: {all(t['ref_rank'] in (0, 1) and t['out_rank'] in (0, 1) for t in ties)}")

    print(f"\n# 2) entropy log, T={a.temperature}, {a.prompts} prompts x {a.group_size}, "
          f"{a.max_new_tokens} tokens, gate off", flush=True)
    sweep_prompts = load_prompts(eng.tokenizer, a.prompts, a.seed + 1)
    log = []
    _set_gate(eng, None, 1, log)
    t = time.perf_counter()
    r = eng.generate(sweep_prompts, n=a.group_size, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
    print(f"  {time.perf_counter() - t:.1f}s, {len(log)} rounds, mean round {_round_lens(log):.2f}, "
          f"acc={r.stats.get('acceptance_rate')}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(Path(a.out).with_name("entropy_log.jsonl"), "w") as f:
        for e, n in log:
            f.write(json.dumps({"ent": e, "n_acc": n}) + "\n")
    E, acc = sweep_inputs_from_log(log, a.k, lag)
    taus = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    sweep = tau_sweep(E, acc, taus, min_len=1) if E is not None else []
    print(f"  full rounds used: {0 if E is None else E.shape[0]}")
    print("  tau   draft_len  accepted_len  accepted_lost_frac  accept_per_draft")
    for s in sweep:
        print(f"  {s['tau']:4.2f}  {s['draft_len']:9.2f}  {s['accepted_len']:12.2f}  "
              f"{s['accepted_lost_frac']:18.3f}  {s['accept_per_draft']:16.3f}")
    res_all["sweep"] = sweep
    res_all["entropy_rounds"] = len(log)

    print("\n# 3) throughput with the gate on (same prompts, T as above)", flush=True)
    thr = []
    knobs.apply_config(eng, SpecConfig(0))
    t = time.perf_counter()
    r = eng.generate(sweep_prompts, n=a.group_size, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
    dt = time.perf_counter() - t
    ntok = sum(len(s.output_token_ids) for s in r.samples)
    thr.append({"tau": "spec_off_k0", "wall_s": dt, "tok": ntok, "tok_s": ntok / dt})
    print(f"  spec off (k=0): {dt:7.1f}s  {ntok / dt:8.1f} tok/s", flush=True)
    knobs.apply_config(eng, SpecConfig(a.k))
    for tau in [None] + [float(x) for x in a.taus.split(",") if x]:
        tl = []
        _set_gate(eng, tau, 1, tl if tau is not None else None)
        t = time.perf_counter()
        r = eng.generate(sweep_prompts, n=a.group_size, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
        dt = time.perf_counter() - t
        ntok = sum(len(s.output_token_ids) for s in r.samples)
        row = {"tau": tau, "wall_s": dt, "tok": ntok, "tok_s": ntok / dt, "acc": r.stats.get("acceptance_rate"),
               "mean_draft_len": _round_lens(tl) if tau is not None else None}
        thr.append(row)
        print(f"  tau={tau}: {dt:7.1f}s  {ntok / dt:8.1f} tok/s  acc={row['acc']}  "
              f"draft_len={row['mean_draft_len']}", flush=True)
    _set_gate(eng, None)
    res_all["throughput"] = thr
    Path(a.out).write_text(json.dumps(res_all, indent=1))
    print("\nwrote", a.out)
    eng.shutdown()


# ---------------------------------------------------------------- stress (engine stability)
def cmd_stress(a):
    """GRPO-shaped rollouts (prompts x group_size, max_new_tokens, T) on one engine, repeated with
    fresh prompts, to measure engine crash frequency. --async-cpu toggles SparseSpec's async CPU
    path. A CUDA fault terminates the process, so each setting runs in a separate process."""
    eng = make(a, a.k, a.kv_cache)
    print(f"[stress] async_cpu={eng._job_args['async_cpu']} k={a.k} kv={a.kv_cache} mem={a.mem} "
          f"capacity_tokens={getattr(eng, 'kv_capacity_tokens', None)}", flush=True)
    pool = load_prompts(eng.tokenizer, a.prompts * a.rollouts, a.seed)
    for r in range(a.rollouts):
        batch = pool[r * a.prompts:(r + 1) * a.prompts]
        t = time.perf_counter()
        res = eng.generate(batch, n=a.group_size, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
        dt = time.perf_counter() - t
        lens = [len(s.output_token_ids) for s in res.samples]
        trunc = sum(s.finish_reason == "length" for s in res.samples) / len(lens)
        print(f"[stress] rollout {r}: {dt:6.1f}s  {sum(lens) / dt:7.0f} tok/s  len {sum(lens) / len(lens):6.0f}  "
              f"trunc {trunc:.2f}  acc={res.stats.get('acceptance_rate')}", flush=True)
    print(f"[stress] OK: {a.rollouts} rollouts without a crash (async_cpu={eng._job_args.get('async_cpu')})", flush=True)
    eng.shutdown()


def main(argv=None):
    # `kill -USR1 <pid>` (or `timeout -s USR1`) dumps every thread's Python stack to stderr and keeps running
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="Qwen/Qwen3-1.7B")
    common.add_argument("--checkpoint", default="")
    common.add_argument("--k", type=int, default=8)
    common.add_argument("--kv-cache", default="pillar")
    common.add_argument("--sparsity", type=float, default=None)
    common.add_argument("--sparsity-kwarg", default="")
    common.add_argument("--mem", type=float, default=0.40, help="same as the GRPO run, so KV capacity matches")
    common.add_argument("--clip", type=int, default=4608)
    common.add_argument("--max-batch", type=int, default=128)
    common.add_argument("--seed", type=int, default=330)
    common.add_argument("--temperature", type=float, default=1.0)
    common.add_argument("--out", default="bench.jsonl")
    common.add_argument("--off-engine", default="pillar", choices=["pillar", "full"],
                        help="k=0: pillar engine with spec_stride=0 (production) or a separate full-KV engine")
    common.add_argument("--async-cpu", type=int, default=None, choices=[0, 1],
                        help="SparseSpec async CPU scheduler; default keeps the engine's (on)")
    sub.add_parser("probe", parents=[common])
    c = sub.add_parser("calibrate", parents=[common])
    c.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128")
    c.add_argument("--short", type=int, default=64)
    c.add_argument("--long", type=int, default=320)
    c.add_argument("--repeats", type=int, default=2)
    c.add_argument("--ctx", type=int, default=2048)
    c.add_argument("--ctx-cache", default="ctx_cache.json")
    c.add_argument("--n-ctx-prompts", type=int, default=256)
    lt = sub.add_parser("longtail", parents=[common])
    lt.add_argument("--mode", required=True, choices=["unsegmented", "fixed_segmented", "adaptive", "adaptive_entropy",
                                                         "adaptive_incall", "adaptive_incall_entropy"])
    lt.add_argument("--policy", default="")
    lt.add_argument("--entropy-tau", type=float, default=None)
    lt.add_argument("--segment-tokens", type=int, default=512)
    lt.add_argument("--prompts", type=int, default=16)
    lt.add_argument("--group-size", type=int, default=8)
    lt.add_argument("--max-new-tokens", type=int, default=4096)
    lt.add_argument("--repeats", type=int, default=3)
    g = sub.add_parser("gatecheck", parents=[common])
    g.add_argument("--check-tokens", type=int, default=256)
    g.add_argument("--prompts", type=int, default=16)
    g.add_argument("--group-size", type=int, default=8)
    g.add_argument("--max-new-tokens", type=int, default=2048)
    g.add_argument("--taus", default="1.0,1.5,2.0")
    st = sub.add_parser("stress", parents=[common])
    st.add_argument("--rollouts", type=int, default=12)
    st.add_argument("--prompts", type=int, default=16)
    st.add_argument("--group-size", type=int, default=8)
    st.add_argument("--max-new-tokens", type=int, default=4096)
    a = ap.parse_args(argv)
    if a.cmd == "calibrate" and a.ctx + 512 + a.long > a.clip:
        raise SystemExit(f"--clip {a.clip} too small for ctx {a.ctx} + prompt 512 + long {a.long}")
    if a.cmd == "longtail" and a.mode.startswith("adaptive") and not a.policy:
        raise SystemExit("--policy is required for adaptive modes")
    if a.cmd == "longtail" and a.mode == "adaptive_entropy" and a.entropy_tau is None:
        raise SystemExit("--entropy-tau is required for adaptive_entropy")
    {"probe": cmd_probe, "calibrate": cmd_calibrate, "longtail": cmd_longtail,
     "gatecheck": cmd_gatecheck, "stress": cmd_stress}[a.cmd](a)


if __name__ == "__main__":
    main()
