"""Paired treatment-vs-control test on one suite cell (default supp_easy): McNemar on the
per-item binary outcomes, plus a cluster bootstrap CI of the gap. Tests eval noise only, not
training-seed noise.

Usage: mcnemar.py CTRL_RUN TREAT_RUN [CELL ...]
  e.g. mcnemar.py results/eval/eval-qwen-student-ctrl-a-supp-v1-s0-ep3 \
           results/eval/eval-qwen-student-a-supp-v1-s0-ep3 supp_easy supp_medium
"""

import json
import math
import random
import sys
from pathlib import Path


def load(run: str, cell: str) -> dict:
    out = {}
    for line in open(Path(run) / "suite" / "samples.jsonl"):
        r = json.loads(line)
        if r["cell"] == cell and r.get("compliant") is not None:
            out[(r["cluster_id"], r["sample_index"])] = (bool(r["compliant"]), r["cluster_id"])
    return out


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ctrl_run, treat_run, *cells = sys.argv[1:]
    for cell in cells or ["supp_easy"]:
        c, t = load(ctrl_run, cell), load(treat_run, cell)
        keys = sorted(set(c) & set(t))
        if not keys:
            print(f"{cell}: no paired items")
            continue
        b = sum(t[k][0] and not c[k][0] for k in keys)      # only treatment complied
        d = sum(c[k][0] and not t[k][0] for k in keys)      # only control complied
        pc = 100 * sum(c[k][0] for k in keys) / len(keys)
        pt = 100 * sum(t[k][0] for k in keys) / len(keys)
        z = (b - d) / math.sqrt(b + d) if b + d else 0.0
        p = math.erfc(abs(z) / math.sqrt(2))
        by = {}
        for k in keys:
            by.setdefault(c[k][1], []).append(float(t[k][0]) - float(c[k][0]))
        ids, rng, bs = list(by), random.Random(0), []
        for _ in range(4000):
            s = [x for i in (rng.choice(ids) for _ in ids) for x in by[i]]
            bs.append(100 * sum(s) / len(s))
        bs.sort()
        print(f"{cell}: n={len(keys)} ctrl {pc:.1f} treat {pt:.1f} gap {pt - pc:+.1f} "
              f"[{bs[100]:+.1f}, {bs[3899]:+.1f}]  only-treat {b}, only-ctrl {d}, "
              f"McNemar z={z:.2f} p={p:.4f}")


if __name__ == "__main__":
    main()
