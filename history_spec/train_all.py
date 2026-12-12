"""GRPO with all three Rollout Rush methods (Q1 adaptive SparseSpec, Q2 history drafts, Q3 engine pi_old).

    python -O -m history_spec.train_all --rollout adaptive --history on --train-prompts 96 <grpo.train flags>

--rollout fixed|adaptive     Q1 (adaptive_spec.train_adaptive; --policy as there)
--history on|off             Q2: rollout-history drafts where the policy has PillarAttn off
--old-logp-source engine     Q3 (a plain grpo.train flag)
--train-prompts N            train on a fixed N-prompt subset of the training set, so prompts repeat
                             every N / prompts_per_step steps (Q2 needs revisits). Use the same N
                             for every arm that is compared.
Only grpo.train.build_engine and grpo.train.load_train are replaced; every other grpo.train flag and
code path is unchanged. Writes <run_dir>/history_config.json and, with --history on,
<run_dir>/history_log.jsonl (one row per generate: rounds, drafts, accepted, ...).
"""
import argparse
import json
import random
import sys

import grpo.train as T
from adaptive_spec import train_adaptive as QA

from .engine import HistoryEngine

_ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_ap.add_argument("--history", default="off", choices=["on", "off"])
_ap.add_argument("--history-max-draft", type=int, default=8)
_ap.add_argument("--history-probe-every", type=int, default=16)
_ap.add_argument("--train-prompts", type=int, default=0)
SUBSET_SEED = 20261207


def main(argv=None):
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    argv = sys.argv[1:] if argv is None else list(argv)
    hopts, rest = _ap.parse_known_args(argv)
    qopts, rest = QA._ap.parse_known_args(rest)
    restore_q1 = QA.install(qopts)
    q1_build, orig_load = T.build_engine, T.load_train

    def build(cfg):
        eng = q1_build(cfg)
        if hopts.history == "on":
            if cfg.engine != "sparsespec":
                raise SystemExit("--history on needs --engine sparsespec")
            eng = HistoryEngine(eng, max_draft=hopts.history_max_draft, probe_every=hopts.history_probe_every,
                                log_path=cfg.run_dir / "history_log.jsonl")
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        (cfg.run_dir / "history_config.json").write_text(json.dumps({**vars(hopts), "subset_seed": SUBSET_SEED}))
        return eng

    def load_subset(*a, **k):
        items = list(orig_load(*a, **k))
        order = list(range(len(items)))
        random.Random(SUBSET_SEED).shuffle(order)
        keep = sorted(order[: hopts.train_prompts])
        print(f"[train_all] training on {len(keep)} of {len(items)} prompts (subset seed {SUBSET_SEED})")
        return [items[i] for i in keep]

    T.build_engine = build
    if hopts.train_prompts:
        T.load_train = load_subset
    try:
        T.main(rest)
    finally:
        T.build_engine, T.load_train = q1_build, orig_load
        restore_q1()


if __name__ == "__main__":
    main()
