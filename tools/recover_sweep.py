"""Rebuild calibration rows from `bench calibrate` job logs.

Concurrent appends to calib_sweep.jsonl from two nodes (sweep_short and sweep_long) can lose or
corrupt rows on a parallel filesystem. Every row is also printed to the job log, which is
therefore the authoritative record:

    [bench] 210/256 prompts still running at ctx=2048; cached in ...   <- a new context section starts
    [bench]       k4 B=  64  decode  7981.3 tok/s  acc=0.82  gpu=97.6 mem=51.5  finished=0.03

The ctx for each row is the ctx of the latest "still running at ctx=" line. Each context's first
config (off) generates that context's cache, so the marker precedes all of that context's rows.
Printed values are the medians over repeats, which is what the policy uses.

    python tools/recover_sweep.py OUT.jsonl LOG [LOG ...]
"""
import json
import re
import sys

ROW = re.compile(r"^\[bench\]\s+(?P<config>\S+) B=\s*(?P<B>\d+)\s+decode\s+(?P<tok>[\d.]+) tok/s\s+acc=(?P<acc>\S+)"
                 r"\s+gpu=(?P<gpu>\S+)\s+mem=(?P<mem>\S+)\s+finished=(?P<fin>\S+)")
CTX = re.compile(r"still running at ctx=(?P<ctx>\d+)")


def parse_config(name):
    if name == "off":
        return 0, None
    m = re.fullmatch(r"k(\d+)(?:_s([\d.]+))?", name)
    return int(m.group(1)), (float(m.group(2)) if m.group(2) else None)


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def recover(paths):
    rows = []
    for path in paths:
        ctx = None
        text = open(path, errors="replace").read().replace("\r", "\n")
        for line in text.splitlines():
            m = CTX.search(line)
            if m:
                ctx = int(m.group("ctx"))
                continue
            m = ROW.match(line.strip())
            if m and ctx is not None:
                k, sp = parse_config(m.group("config"))
                rows.append({"B": int(m.group("B")), "k": k, "sparsity": sp, "config": m.group("config"), "ctx": ctx,
                             "decode_tok_s": float(m.group("tok")), "acceptance_rate": num(m.group("acc")),
                             "gpu_util": num(m.group("gpu")), "mem_util": num(m.group("mem")),
                             "frac_finished": num(m.group("fin")), "source_log": path})
    # a (ctx, config, B) measured twice keeps the last occurrence
    dedup = {(r["ctx"], r["config"], r["B"]): r for r in rows}
    return list(dedup.values())


if __name__ == "__main__":
    out, logs = sys.argv[1], sys.argv[2:]
    rows = recover(logs)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(rows), "rows ->", out, dict(Counter((r["ctx"]) for r in rows)))
