"""Generate the shared team code (grpo/, harness/, rollout_engine.py) from the team notebooks.

Each notebook's `%%writefile <path>` cells are written to <out>/<path>; nothing else is executed.

    python tools/pull_team_code.py [--out .]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = {                                        # notebook -> {path in the notebook: path in the repo}
    "sparsespec_week1_nidhi.ipynb": {"/content/rollout_engine.py": "rollout_engine.py"},   # engine API
    "sparse_spec.ipynb": {},                                                               # harness/
    "grpo_riddhi.ipynb": {},                                                               # grpo/
}


def pull(nb_path, out, remap):
    written = []
    for c in json.loads(Path(nb_path).read_text())["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or not src.startswith("%%writefile"):
            continue
        first, body = src.split("\n", 1)
        target = first.split(maxsplit=1)[1].strip()
        p = out / remap.get(target, target)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body if body.endswith("\n") else body + "\n")
        written.append(str(p.relative_to(out)))
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT), help="directory to write into (default: repository root)")
    out = Path(ap.parse_args().out).resolve()
    for nb, remap in NOTEBOOKS.items():
        print(f"{nb}: {pull(ROOT / nb, out, remap)}")


if __name__ == "__main__":
    main()
