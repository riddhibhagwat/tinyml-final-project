"""Rebuild the README's figures and tables from the raw result files.

    python tools/make_figures.py        # requires matplotlib and pandas

Inputs:  results/data/{bench,runs/<run>} (repo mirror); set FIGURES_FROM_SCRATCH=1 to read
         $SCRATCH/grpo_runs/bench and $SCRATCH/grpo_runs/<run> instead.
Outputs: results/figs/*.png, results/tables/*.md (+ .csv)
All README numbers are derived from these outputs; rerun after adding results.
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("SCRATCH", f"/home/{os.environ.get('USER', 'me')}/orcd/scratch"))
DATA = PROJECT / "results" / "data"
if (DATA / "bench").exists() and not os.environ.get("FIGURES_FROM_SCRATCH"):
    RUNS, BENCH = DATA / "runs", DATA / "bench"  # mirrored copy tracked in the repo
else:
    RUNS = SCRATCH / "grpo_runs"
    BENCH = RUNS / "bench"
FIGS, TABLES = PROJECT / "results" / "figs", PROJECT / "results" / "tables"
FIGS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

# categorical palette (fixed order) and neutral inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def jl(path):
    path = Path(path)
    return [json.loads(l) for l in open(path)] if path.exists() else []


def write_table(df, name, floatfmt=None):
    df.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=floatfmt or "g") + "\n")


# ------------------------------------------------------------------ calibration sweep
def sweep():
    """Full sweep from calib_sweep.jsonl, which tools/recover_sweep.py reconstructs from the job logs."""
    df = pd.DataFrame(jl(BENCH / "calib_sweep.jsonl"))
    if df.empty:
        return
    off = df[df.config == "off"].set_index(["ctx", "B"]).decode_tok_s
    df["speedup"] = [t / off.get((c, b), float("nan")) for t, c, b in zip(df.decode_tok_s, df.ctx, df.B)]
    spec = df[df.config != "off"]
    best = spec.loc[spec.groupby(["ctx", "B"]).speedup.idxmax()]
    k8 = spec[spec.config == "k8"].set_index(["ctx", "B"]).speedup
    tab = pd.DataFrame({"ctx": best.ctx.values, "B": best.B.values,
                        "off_tok_s": [round(off[(c, b)]) for c, b in zip(best.ctx, best.B)],
                        "best_config": best.config.values, "best_speedup": best.speedup.round(2).values,
                        "k8_speedup": [round(k8.get((c, b), float("nan")), 2) for c, b in zip(best.ctx, best.B)]})
    write_table(tab, "sweep_best_config")
    pol_path = BENCH / "policy_2d.json"
    if pol_path.exists():
        pol = pd.DataFrame(json.loads(pol_path.read_text())["table"])
        pol["config"] = ["off" if k == 0 else f"k{k}" + (f"_s{s:g}" if s == s and s is not None else "")
                         for k, s in zip(pol.k, pol.sparsity)]
        m = pol.pivot_table(index="ctx", columns="B", values="config", aggfunc="first")
        m.columns = [f"B={c}" for c in m.columns]
        write_table(m.fillna("").reset_index(), "policy_2d_map")

    show = ["k2", "k4", "k6", "k8", "k4_s0.1", "k6_s0.1"]   # fixed entity -> color order
    ctxs = sorted(df.ctx.unique())
    fig, axes = plt.subplots(1, len(ctxs), figsize=(3.2 * len(ctxs), 3.4), sharey=True)
    for ax, ctx in zip(axes, ctxs):
        g0 = spec[spec.ctx == ctx]
        for i, cfg in enumerate(show):
            g = g0[g0.config == cfg].sort_values("B")
            if not g.empty:
                ax.plot(g.B, g.speedup, marker="o", color=SERIES[i], label=cfg)
        ax.axhline(1.0, color=INK, lw=1, ls="--")
        ax.set(xscale="log", xlabel="live sequences (B)", title=f"context {ctx}")
        bs = sorted(g0.B.unique())
        ax.set_xticks(bs)
        ax.set_xticklabels([str(b) if b in (1, 4, 16, 64, 256) else "" for b in bs])
        ax.minorticks_off()
    axes[0].set_ylabel("decode throughput vs. speculation off")
    axes[0].text(1, 1.01, "off", color=INK2, fontsize=8, va="bottom")
    axes[-1].legend(title="config", loc="upper left", fontsize=8)
    fig.suptitle("Break-even live count falls as context grows (~128 at 1k, ~32 at 2k, ~16 at 3.5k, ~8 at 7k)",
                 x=0.01, y=1.04, ha="left", fontsize=11)
    fig.savefig(FIGS / "sweep_speedup.png")
    plt.close(fig)


# ------------------------------------------------------------------ long tail
def longtail():
    rows = [r for r in jl(BENCH / "longtail_incall2.jsonl")]
    rows += [r for r in jl(BENCH / "longtail_incall.jsonl") if r["mode"] == "static_off"]  # measured on the same node as longtail_incall2
    seg = [r for r in jl(BENCH / "longtail.jsonl") if r["mode"] in ("unsegmented", "fixed_segmented", "adaptive")]
    if not rows:
        return
    df = pd.DataFrame(rows)
    order = {"unsegmented": "SparseSpec k=8 (plain)", "static_off": "speculation off",
             "static_k4_s0.1": "static k=4, budget 0.1", "adaptive_incall": "adaptive, in-call"}
    agg = df.groupby("mode").agg(wall_s=("wall_s", "mean"), wall_sd=("wall_s", "std"), tok_s=("tok_s", "mean"),
                                 acceptance=("acceptance_rate", "mean"), tail_s=("tail_s", "mean"),
                                 n=("wall_s", "size")).reindex([m for m in order if m in set(df["mode"])])
    agg.insert(0, "mode", [order[m] for m in agg.index])
    base = agg.loc["unsegmented", "wall_s"]
    agg["vs_k8"] = (agg.wall_s / base - 1) * 100
    out = agg.reset_index(drop=True).round({"wall_s": 1, "wall_sd": 1, "tok_s": 0, "acceptance": 2, "tail_s": 1, "vs_k8": 1})
    write_table(out, "longtail_4096")
    if seg:
        s = pd.DataFrame(seg).groupby("mode").wall_s.mean().round(1).reset_index()
        write_table(s, "longtail_4096_segmented")


# ------------------------------------------------------------------ GRPO runs
def _per_step(rows):
    """One row per step: a preempted run resumes from latest.pt and recomputes a few steps; keep the last."""
    df = pd.DataFrame(rows)
    return df.drop_duplicates("step", keep="last").sort_values("step").reset_index(drop=True) if not df.empty else df


def _train_us_per_tok(df):
    """Training-phase time per trained token: the policy does not touch it, so it tracks node speed."""
    return (df.train_s / df.tokens_trained.where(df.tokens_trained > 0)) * 1e6


def grpo(suffix="", cap=4096, adaptive_label="adaptive SparseSpec", adaptive_dir=None, plain_dir=None,
         exclude=None):
    """exclude: [(first, last), ...] step ranges dropped from an extra `_same_speed` table (stints on a slow
    node, identified from the preemption log); the figure gets a node-speed panel with those ranges shaded."""
    runs = {"plain SparseSpec (k=8)": plain_dir or RUNS / f"baseline_sparsespec_qwen3-1.7b{suffix}",
            adaptive_label: adaptive_dir or RUNS / f"adaptive_sparsespec_qwen3-1.7b{suffix}"}
    data = {k: _per_step([r for r in jl(v / "metrics.jsonl") if "rollout_s" in r]) for k, v in runs.items()}
    evals = {k: _per_step([r for r in jl(v / "metrics.jsonl") if "eval_acc" in r]) for k, v in runs.items()}
    data = {k: v for k, v in data.items() if not v.empty}
    if not data:
        return
    n = min(int(v.step.max()) for v in data.values())
    _matched_table(data, n, f"grpo_matched_steps{suffix}")
    if exclude:
        drop = {s for a, b in exclude for s in range(a, b + 1)}
        _matched_table({k: v[~v.step.isin(drop)] for k, v in data.items()}, n, f"grpo_matched_steps{suffix}_same_speed")
    _evals_and_figure(data, evals, n, cap, suffix, exclude)


def _matched_table(data, n, name_):
    rows = []
    for name, df in data.items():
        d = df[df.step <= n]
        rows.append({"run": name, "steps": int(d.step.max()), "rollout_s_total": d.rollout_s.sum().round(0),
                     "rollout_tok_s": d.rollout_tok_s.mean().round(0), "acceptance": d.acceptance_rate.mean().round(3),
                     "reward_mean": d.reward_mean.mean().round(3), "avg_output_len": d.avg_output_len.mean().round(0),
                     "frac_truncated": d.frac_truncated.mean().round(3),
                     "rollout_s_per_1k_out_tok": round(1000 * d.rollout_s.sum() / d.avg_output_len.sum(), 2)})
    t = pd.DataFrame(rows)
    if len(t) >= 2:
        t["rollout_vs_plain_%"] = ((t.rollout_s_total / t.rollout_s_total.iloc[0] - 1) * 100).round(1)
        t["rollout_per_tok_vs_plain_%"] = ((t.rollout_s_per_1k_out_tok / t.rollout_s_per_1k_out_tok.iloc[0] - 1) * 100).round(1)
    t.insert(2, "n_steps", [int((df.step <= n).sum()) for df in data.values()])
    write_table(t, name_)


def _evals_and_figure(data, evals, n, cap, suffix, exclude):
    ev = []
    for name, df in evals.items():
        for _, r in df.iterrows():
            ev.append({"run": name, "step": int(r.step), "eval_acc": round(r.eval_acc, 3),
                       "eval_acceptance": round(r.get("eval_acceptance_rate", float("nan")), 3)})
    if ev:
        write_table(pd.DataFrame(ev), f"grpo_eval_aime24{suffix}")

    fig, axes = plt.subplots(1, 3 if exclude else 2, figsize=(15 if exclude else 10, 3.4))
    for i, (name, df) in enumerate(data.items()):
        df = df.sort_values("step")
        axes[0].plot(df.step, df.reward_mean.rolling(10, min_periods=1).mean(), color=SERIES[i], label=name)
        axes[1].plot(df.step, df.rollout_s.rolling(10, min_periods=1).mean(), color=SERIES[i], label=name)
        if exclude:
            axes[2].plot(df.step, _train_us_per_tok(df).rolling(10, min_periods=1).median(), color=SERIES[i], label=name)
    if exclude:
        for a, b in exclude:
            axes[2].axvspan(a, b, color="0.85", lw=0)
        axes[2].set(xlabel="GRPO step", ylabel="training µs per token (10-step median)",
                    title="node speed (policy-independent)")
    axes[0].set(xlabel="GRPO step", ylabel="mean reward (10-step avg)", title="training reward")
    axes[1].set(xlabel="GRPO step", ylabel="rollout time per step, s (10-step avg)", title="rollout time")
    axes[0].legend(loc="lower right")
    fig.suptitle(f"GRPO, Qwen3-1.7B on MATH, {cap}-token cap (matched steps 1–{n} in the table)", x=0.01, y=1.04, ha="left", fontsize=11)
    fig.savefig(FIGS / f"grpo_reward_rollout{suffix}.png")
    plt.close(fig)


# ------------------------------------------------------------------ entropy gate
def entropy_gate():
    t = pd.DataFrame([
        {"tau": 1.0, "accepted_tokens_lost_%": 7.6, "mean_draft_len_of_8": 7.0, "B128_tok_s": 12593},
        {"tau": 1.5, "accepted_tokens_lost_%": 1.2, "mean_draft_len_of_8": 7.8, "B128_tok_s": 12163},
        {"tau": 2.0, "accepted_tokens_lost_%": 0.1, "mean_draft_len_of_8": 8.0, "B128_tok_s": 12572},
        {"tau": "off (k=8)", "accepted_tokens_lost_%": 0.0, "mean_draft_len_of_8": 8.0, "B128_tok_s": 12870},
        {"tau": "speculation off", "accepted_tokens_lost_%": "", "mean_draft_len_of_8": "", "B128_tok_s": 14141},
    ])  # from jobs/gatecheck_30625486.log: τ sweep over 33,941 rounds; throughput at B=128, ctx 0→2048
    write_table(t, "entropy_gate")


def grpo_4k():
    grpo("", 4096, adaptive_label="adaptive, policy_2d",
         adaptive_dir=RUNS / "adaptive_sparsespec_qwen3-1.7b_p2d_sxm")


def grpo_8k():
    # Plain arm: the all-SXM rerun (_8k_sxm). The first plain run (partly on H100 NVL) was deleted 11-28.
    grpo("_8k", 8192, adaptive_label="adaptive, policy_2d",
         plain_dir=RUNS / "baseline_sparsespec_qwen3-1.7b_8k_sxm",
         exclude=[(121, 150), (191, 300)])   # adaptive's 2nd stint on node4109; plain on node3409 after step 190


if __name__ == "__main__":
    for f in (sweep, longtail, grpo_4k, grpo_8k, entropy_gate):
        f()
        print("ok", f.__name__)
    print("figs:", sorted(p.name for p in FIGS.iterdir()))
    print("tables:", sorted(p.name for p in TABLES.glob("*.md")))
