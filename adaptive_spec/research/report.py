"""Analysis utilities: per-phase timing table, Amdahl check, training curves, calibration and long-tail plots."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import harness.plots as hp               # shared project palette for consistent figures
    PALETTE, INK = hp.PALETTE, hp.INK
except Exception:
    PALETTE, INK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd1"], "#0b0b0b"

PHASES = [("rollout_s", "generation"), ("logprob_s", "trainer log-probs"),
          ("update_s", "backward + optimizer"), ("sync_s", "weight sync")]


def amdahl(gen_frac, gen_speedup):
    """End-to-end speedup when only the generation share `gen_frac` gets `gen_speedup`."""
    return 1.0 / ((1 - gen_frac) + gen_frac / gen_speedup)


def load_metrics(run_dir):
    rows = [json.loads(l) for l in open(Path(run_dir) / "metrics.jsonl") if l.strip()]
    df = pd.DataFrame(rows).drop_duplicates("step", keep="last").sort_values("step")
    df = df[df.step > 0].copy()
    # Wall clock summed from step_s, since elapsed_h restarts with each chained job. Excludes eval.
    df["cum_h"] = df["step_s"].fillna(0).cumsum() / 3600
    return df


def _common_upto(runs):
    return min(int(load_metrics(d).step.max()) for d in runs.values())


def phase_table(runs, skip=5, upto=None):
    """runs: {label: run_dir}. Mean seconds per step for each phase over steps (skip, upto].

    upto defaults to the last step every run has reached. Response length changes over
    training, so runs must be compared on the same step window."""
    upto = upto or _common_upto(runs)
    out = []
    for label, d in runs.items():
        df = load_metrics(d)
        df = df[(df.step > skip) & (df.step <= upto)]
        row = {"run": label, "steps": len(df), "window": f"({skip}, {upto}]"}
        for k, _ in PHASES:
            row[k] = df[k].mean() if k in df and df[k].notna().any() else np.nan
        if np.isnan(row["logprob_s"]):           # run without phase timers: train_s is the whole update
            row["update_s"] = df["train_s"].mean()
        row["step_s"] = df["step_s"].mean()
        row["gen_frac"] = row["rollout_s"] / row["step_s"]
        row["rollout_tok_s"] = df["rollout_tok_s"].mean()
        row["avg_output_len"] = df["avg_output_len"].mean()
        row["acceptance_rate"] = df["acceptance_rate"].mean() if "acceptance_rate" in df else np.nan
        row["hours_to_upto"] = df["step_s"].sum() / 3600
        out.append(row)
    return pd.DataFrame(out).set_index("run")


def core_result(runs, baseline, **kw):
    """Speedups vs `baseline`, plus the Amdahl prediction from the measured generation speedup."""
    pt = phase_table(runs, **kw)
    b = pt.loc[baseline]
    pt["rollout_speedup"] = b.rollout_s / pt.rollout_s
    pt["step_speedup"] = b.step_s / pt.step_s
    pt["amdahl_pred_step_speedup"] = [amdahl(b.gen_frac, s) for s in pt.rollout_speedup]
    return pt


def curve_match(runs, baseline, key="reward_mean", window=20, upto=None):
    """Mean |difference| of rolling-mean curves vs baseline, next to the baseline's own noise
    scale (std of step-to-step residuals / sqrt(window)). Single seed each, so this is a
    sanity check, not a test."""
    upto = upto or _common_upto(runs)
    base = load_metrics(runs[baseline]).set_index("step")[key].loc[:upto]
    bs = base.rolling(window, min_periods=window // 2).mean()
    noise = float((base - bs).std() / np.sqrt(window))
    rows = []
    for label, d in runs.items():
        c = load_metrics(d).set_index("step")[key].loc[:upto].rolling(window, min_periods=window // 2).mean()
        diff = (c - bs).dropna().abs()
        rows.append({"run": label, f"mean_abs_diff_{key}": float(diff.mean()) if len(diff) else np.nan,
                     "baseline_noise_scale": noise})
    return pd.DataFrame(rows).set_index("run")


def plot_phases(pt, save_to=None):
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(pt) + 1.4))
    left = np.zeros(len(pt))
    for ci, (k, label) in enumerate(PHASES):
        v = pt[k].fillna(0).values
        ax.barh(pt.index, v, left=left, color=PALETTE[ci % len(PALETTE)], label=label)
        left += v
    ax.invert_yaxis()
    ax.set_xlabel("seconds per GRPO step (mean)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, bbox_inches="tight")
    return fig


def plot_curves(runs, keys=("reward_mean", "eval_acc", "entropy", "avg_output_len", "rollout_tok_s", "acceptance_rate"),
                x="step", smooth=10, save_to=None):
    data = {label: load_metrics(d) for label, d in runs.items()}
    keys = [k for k in keys if any(k in df and df[k].notna().any() for df in data.values())]
    cols = 3
    nrow = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(nrow, cols, figsize=(4.4 * cols, 3.0 * nrow), squeeze=False)
    for ax, key in zip(axes.ravel(), keys):
        for ci, (label, df) in enumerate(data.items()):
            if key not in df or df[key].isna().all():
                continue
            d = df[df[key].notna()]
            c = PALETTE[ci % len(PALETTE)]
            if key == "eval_acc":
                ax.plot(d[x], d[key], color=c, marker="o", lw=2, label=label)
            else:
                ax.plot(d[x], d[key], color=c, lw=1, alpha=0.25)
                ax.plot(d[x], d[key].rolling(smooth, min_periods=1).mean(), color=c, lw=2, label=label)
        ax.set_title(key, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("wall-clock hours (sum of step_s)" if x == "cum_h" else "step")
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=len(data), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if save_to:
        fig.savefig(save_to, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- offline benchmarks
def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def calibration_frame(rows):
    df = pd.DataFrame(rows).drop(columns=["reps"], errors="ignore")
    return df.drop_duplicates(["config", "B"], keep="last")


def plot_calibration(df, save_to=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    off = df[df.k == 0].set_index("B")["decode_tok_s"]
    groups = sorted(df.groupby("config"), key=lambda t: (t[1].k.iloc[0], t[0]))
    spec = [t for t in groups if t[1].k.iloc[0] != 0]
    if len(spec) > len(PALETTE):
        print(f"plot_calibration: {len(spec)} speculative configs but {len(PALETTE)} colors; some repeat")
    ci = 0
    for name, g in groups:
        g = g.sort_values("B")
        if g.k.iloc[0] == 0:      # the reference: ink, dashed, so it never shares a color with a config
            c, ls = INK, "--"
        else:
            c, ls = PALETTE[ci % len(PALETTE)], "-"
            ci += 1
        axes[0].plot(g.B, g.decode_tok_s, marker="o", color=c, ls=ls, label=name)
        if len(off):
            if g.k.iloc[0] != 0:
                axes[1].plot(g.B, g.decode_tok_s.values / off.reindex(g.B).values, marker="o", color=c, label=name)
    axes[0].set(xscale="log", yscale="log", xlabel="live sequences (B)", ylabel="decode tok/s (all sequences)")
    axes[1].set(xscale="log", xlabel="live sequences (B)", ylabel="speedup vs speculation off")
    axes[1].axhline(1, color=INK, lw=0.8, ls="--")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, bbox_inches="tight")
    return fig


def longtail_summary(rows):
    df = pd.DataFrame(rows).drop(columns=["timeline"], errors="ignore")
    cols = [c for c in ["wall_s", "tok_s", "tail_s", "t90_s", "time_le25pct_live_s", "acceptance_rate",
                        "len_mean", "prefill_tokens", "gpu_util", "mem_util"] if c in df]
    agg = df.groupby("mode")[cols].agg(["mean", "std"])
    return agg


def plot_timelines(rows, repeat=0, save_to=None):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for ci, mode in enumerate(dict.fromkeys(r["mode"] for r in rows)):
        r = next((r for r in rows if r["mode"] == mode and r["repeat"] == repeat), None)
        if r is None or not r.get("timeline"):
            continue
        tl = r["timeline"]
        xs = [0] + [e["t_end"] for e in tl]
        ys = [tl[0]["active"]] + [e["active"] - e["finished"] for e in tl]
        ax.step(xs, ys, where="post", color=PALETTE[ci % len(PALETTE)], lw=2, label=f"{mode} ({r['wall_s']:.0f}s)")
    ax.set(xlabel="seconds since rollout start", ylabel="live sequences")
    ax.legend(frameon=False)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, bbox_inches="tight")
    return fig
