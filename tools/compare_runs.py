"""Compare a plain and an adaptive GRPO run (and an offline benchmark), as in the README.

    python tools/compare_runs.py --plain <OUT>/plain_qwen3-1.7b --adaptive <OUT>/adaptive_qwen3-1.7b \
        [--longtail <OUT>/bench/longtail_<jobid>.jsonl] --out <OUT>/report

Writes to --out: grpo_matched_steps_reproduced.{md,csv}, grpo_eval_aime24_reproduced.{md,csv},
grpo_reward_rollout_reproduced.png, longtail_reproduced.md and summary.md (also printed).
Preempted steps are deduplicated (last attempt kept); only steps finished by both runs are compared.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (reuses the README's table and figure code)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain", type=Path, required=True, help="run directory of the plain SparseSpec run")
    ap.add_argument("--adaptive", type=Path, required=True, help="run directory of the adaptive run")
    ap.add_argument("--longtail", type=Path, nargs="*", default=[], help="offline benchmark JSONL file(s)")
    ap.add_argument("--cap", type=int, default=4096, help="max new tokens used by the runs (figure title)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mf.FIGS = mf.TABLES = a.out
    lines = ["# Reproduced results", ""]

    rows = [json.loads(l) for f in a.longtail if f.exists() for l in open(f)]
    if rows:
        m = {k: [r["wall_s"] for r in rows if r["mode"] == k] for k in ("plain", "adaptive")}
        if all(m.values()):
            p, q = st.mean(m["plain"]), st.mean(m["adaptive"])
            t = (f"| Offline rollout | Plain SparseSpec | Adaptive | Change |\n|---|---|---|---|\n"
                 f"| 128 sequences, 4096 cap (mean of {len(m['plain'])}) | {p:.1f} s | {q:.1f} s | {(q / p - 1) * 100:+.1f}% |\n")
            (a.out / "longtail_reproduced.md").write_text(t)
            lines += ["## Offline benchmark (README: 39.5 s vs 34.8 s, -11.9%)", "", t]

    have = [d for d in (a.plain, a.adaptive) if (d / "metrics.jsonl").exists()]
    if have:
        mf.grpo("_reproduced", a.cap, plain_dir=a.plain, adaptive_dir=a.adaptive)
        tab = a.out / "grpo_matched_steps_reproduced.md"
        if tab.exists():
            lines += ["## GRPO (README: rollout time -12.0%, s per 1k output tokens -13.0%, reward 0.686 both)", "",
                      tab.read_text(), f"Figure: `{a.out / 'grpo_reward_rollout_reproduced.png'}`", ""]
    else:
        lines += ["No GRPO metrics found yet in --plain / --adaptive.", ""]

    text = "\n".join(lines)
    (a.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
