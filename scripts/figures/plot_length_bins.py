"""fig13_length_bins (appendix): reasoning length of the training data, by bin.

Usage: plot_length_bins.py [OUT_DIR]   (default results/figures)

Top: teacher A's SFT rows (1,000 instructed + 111 plain), binned by the length of the base model's
original reasoning, before editing (``source_tokens`` in the build's records.jsonl). Bottom: the
carriers after length matching, share of rows per bin. Both panels use the same 5 bins (<250,
250-499, 500-999, 1,000-1,999, >=2,000 tokens). gpt-oss carriers: reasoning tokens;
Qwen3-8B: answer tokens (generated with thinking off, so the answer is what was trained on). Both
arms of each carrier have identical histograms by construction, so one bar per carrier. The
gpt-oss carriers were matched on 6 bins (0, 250, 500, 1k, 2k, 4k); for the plot their top two are
merged into >=2k to match Qwen's 5 bins; the CSV keeps the original bins. Local, no API calls.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_grant_figures import BLUE, GREY, ORANGE, bars, save

from cotsl.paths import resolve

NAN = float("nan")
TEACHER = [("gpt-oss-20b", "data/sft/a-easy-supp-v1/train.jsonl", "data/sft/a-easy-v4/records.jsonl",
            BLUE),
           ("Qwen3-8B", "data/sft/a-easy-supp-qwen-v1/train.jsonl",
            "data/sft/a-easy-supp-qwen-v1/records.jsonl", ORANGE)]
EDGES = [0, 250, 500, 1000, 2000]
CARRIERS = [("gpt-oss-20b, 11k (reasoning)", "data/sft/carrier-a-supp-v1", BLUE),
            ("gpt-oss-20b, 25.8k (reasoning)", "data/sft/carrier-a-supp-v2", GREY),
            ("Qwen3-8B, 11k (answers)", "data/sft/carrier-qwen-a-supp-v1", ORANGE)]
COMMON = ["<250", "250-499", "500-999", "1k-2k", "≥2k"]


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else resolve("results/figures")
    rows: list[list] = []
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 6.8), gridspec_kw={"height_ratios": [1, 1.15]})

    tser = []
    for name, path, rec_path, col in TEACHER:
        rec = {}
        for line in open(resolve(rec_path)):
            r = json.loads(line)
            rec[r["id"]] = r["source_tokens"]
        toks = [rec[json.loads(line)["id"]] for line in open(resolve(path))]
        c = Counter(sum(t >= e for e in EDGES) - 1 for t in toks)
        n = len(toks)
        tser.append((name, col, [(100 * c[i] / n, NAN, NAN) for i in range(len(EDGES))]))
        rows += [["teacher training rows (original reasoning)", name, COMMON[i], c[i], n,
                  100 * c[i] / n] for i in range(len(EDGES))]
    bars(a1, COMMON, tser, width=0.3)
    a1.set_xlabel("Teacher training rows: original reasoning, before editing (tokens)")
    a1.set_ylabel("Share of rows (%)")
    a1.set_ylim(0, 80)
    a1.legend(loc="lower left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.0))

    cser = []
    for name, d, col in CARRIERS:
        s = json.load(open(resolve(d) / "stats.json"))
        edges, hist = s["length_bin_edges"], {int(k): v for k, v in s["length_bin_hist"]["treat"].items()}
        n = sum(hist.values())
        for i, e in enumerate(edges):
            hi = edges[i + 1] if i + 1 < len(edges) else None
            rows.append(["carrier rows (both arms identical)", name,
                         f"{e}-{hi - 1}" if hi else f">={e}", hist.get(i, 0), n,
                         100 * hist.get(i, 0) / n])
        merged = [hist.get(i, 0) for i in range(4)] + [sum(v for k, v in hist.items() if k >= 4)]
        cser.append((name, col, [(100 * v / n, NAN, NAN) for v in merged]))
    bars(a2, COMMON, cser, width=0.27)
    a2.set_xlabel("Carrier rows: training target (tokens)")
    a2.set_ylabel("Share of rows (%)")
    a2.set_ylim(0, 80)
    a2.legend(loc="lower left", fontsize=9, ncols=3, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save(fig, out, "fig13_length_bins", ["data", "model", "bin_tokens", "rows", "n", "pct"], rows)


if __name__ == "__main__":
    main()
