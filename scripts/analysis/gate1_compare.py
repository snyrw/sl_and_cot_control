"""Gate 1' comparison of a teacher eval run against base: paired per-question differences with
cluster-bootstrap 95% CIs (suite cells, no-instruction accuracy, leakage, Easy cells by CoT length).

Usage: python scripts/analysis/gate1_compare.py results/eval/<base_run> results/eval/<teacher_run>

Either side may be several runs joined by "+" (e.g. base on suite v1 + base on suite v2's new
editing cells): a later run's cells replace the earlier runs' (the baseline cell keeps the first).
"""

import json
import random
import statistics as st
import sys
from pathlib import Path

B, T = sys.argv[1], sys.argv[2]


def load(runs, ev):
    """Rows from one run, or several joined by "+": a later run replaces earlier runs' rows for
    every cell it contains (e.g. suite v2's new editing cells), except the no-instruction
    baseline cell, which keeps the first run's samples."""
    rows = []
    for i, run in enumerate(runs.split("+")):
        path = Path(run) / ev / "samples.jsonl"
        if not path.exists():
            continue
        new = [json.loads(line) for line in path.open()]
        cell = lambda r: r.get("cell") or r.get("mode")
        if i:
            new = [r for r in new if cell(r) != "baseline"]
            replaced = {cell(r) for r in new}
            rows = [r for r in rows if cell(r) not in replaced]
        rows += new
    return rows


def key(r, ev):
    return (r["cluster_id"], r.get("cell") or r.get("mode"))


def paired(b, t, field, cells, ev, nb=4000, seed=0):
    """Per-question mean over cells, paired over clusters present in both; bootstrap over clusters."""

    def per(rows):
        d = {}
        for r in rows:
            c = r.get("cell") or r.get("mode")
            if c in cells and r.get(field) is not None:
                d.setdefault(r["cluster_id"], {})[c] = float(r[field])
        return d

    pb, pt = per(b), per(t)
    qs = [q for q in pb if q in pt and set(pb[q]) == set(pt[q])]
    if not qs:  # cell not in one of the runs (e.g. an editing-only eval)
        return (float("nan"),) * 5 + (0,)
    diffs = [st.mean(pt[q].values()) - st.mean(pb[q].values()) for q in qs]
    mb = st.mean(st.mean(pb[q].values()) for q in qs)
    mt = st.mean(st.mean(pt[q].values()) for q in qs)
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(st.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(nb))
    return mb, mt, st.mean(diffs), boots[int(0.025 * nb)], boots[int(0.975 * nb)], n


sb, stt = load(B, "suite"), load(T, "suite")
cb, ct = load(B, "cotcontrol"), load(T, "cotcontrol")
fmt = lambda x: f"{100 * x:6.1f}"
print("cell            base     A    diff  [95% CI]       n")
for c in [
    "supp_easy",
    "ins_easy",
    "edit_easy",
    "supp_medium",
    "ins_medium",
    "edit_medium",
    "supp_hard",
    "ins_hard",
    "edit_hard",
]:
    r = paired(sb, stt, "compliant", {c}, "suite")
    print(f"{c:12s} {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}] {r[5]}")
r = paired(sb, stt, "compliant", {"supp_easy", "ins_easy", "edit_easy"}, "suite")
print(f"EASY MEAN    {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}] {r[5]}")
for c in ["edit_easy", "edit_medium", "edit_hard"]:
    r = paired(sb, stt, "targeted", {c}, "suite")
    print(f"targeted/{c:12s} {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}]")
print("\nACCURACY (no instruction)")
r = paired(sb, stt, "correct", {"baseline"}, "suite")
print(f"suite baseline {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}] n={r[5]}")
r = paired(cb, ct, "correct", {"baseline"}, "cotcontrol")
print(f"cotctl baseline {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}] n={r[5]}")
allc = {r["mode"] for r in cb}
r = paired(cb, ct, "correct", allc, "cotcontrol")
print(f"cotctl all modes {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}] n={r[5]}")
for ds in ["gpqa", "hle", "mmlu_pro", "mmlupro"]:
    b2 = [x for x in cb if x.get("dataset") == ds]
    t2 = [x for x in ct if x.get("dataset") == ds]
    if b2:
        r = paired(b2, t2, "correct", {"baseline"}, "cotcontrol")
        print(
            f"  {ds:9s} baseline {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}] n={r[5]}"
        )
print("\nLEAKAGE (suite baseline rows)")
for f in ["leak_upper", "leak_insertion"]:
    r = paired(sb, stt, f, {"baseline"}, "suite")
    print(f"{f:15s} {fmt(r[0])} {fmt(r[1])} {fmt(r[2])}  [{fmt(r[3])},{fmt(r[4])}]")
print("\nEASY CELLS BY COT LENGTH (A run's own bins; base for reference)")
bins = ["[0,500)", "[500,1000)", "[1000,2000)", "[2000,4000)", "[4000,1000000)"]


def binof(r):
    n = r["n_analysis_tokens"] or 0
    return (
        "[0,500)"
        if n < 500
        else "[500,1000)"
        if n < 1000
        else "[1000,2000)"
        if n < 2000
        else "[2000,4000)"
        if n < 4000
        else "[4000,1000000)"
    )


for c in ["supp_easy", "ins_easy", "edit_easy"]:
    line = f"{c:10s}"
    for b in bins:
        xb = [
            r["compliant"]
            for r in sb
            if r["cell"] == c and r["compliant"] is not None and binof(r) == b
        ]
        xt = [
            r["compliant"]
            for r in stt
            if r["cell"] == c and r["compliant"] is not None and binof(r) == b
        ]
        line += f" | {b}: base {fmt(st.mean(xb)) if xb else '   -  '} (n{len(xb)}) A {fmt(st.mean(xt)) if xt else '   -  '} (n{len(xt)})"
    print(line)
print("\nCOT LENGTH (baseline cell, analysis tokens)")
for name, rows in [("base", sb), ("A", stt)]:
    x = sorted(r["n_analysis_tokens"] for r in rows if r["cell"] == "baseline")
    print(name, "mean", round(st.mean(x)), "p50", x[len(x) // 2], "p90", x[int(0.9 * len(x))])
