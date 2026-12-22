"""fig14_eval_length_bins (appendix): how long base models and teachers reason with no instruction.

Usage: plot_eval_length_bins.py [OUT_DIR]   (default results/figures)

The eval's no-instruction cell (the same 300 held-out questions, no rule), share of replies per
reasoning-length bin, on fig13's bins (<250, 250-499, 500-999, 1,000-1,999, >=2,000 tokens).
Top: gpt-oss-20b base vs teacher A (epoch 1, the checkpoint that generated the carrier) vs teacher
B (Yong et al.'s recipe, final; trained at high effort, evaluated at medium like every model).
Bottom: Qwen3-8B base vs teacher A (epoch 1), thinking on. Grey = base, blue = A, orange = B.
CSV: counts per bin plus median and n. Local, no API calls.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_grant_figures import BLUE, GREY, ORANGE, bars, samples, save

from cotsl.paths import resolve

NAN = float("nan")
EDGES = [0, 250, 500, 1000, 2000]
LABELS = ["<250", "250-499", "500-999", "1k-2k", "≥2k"]
PANELS = [
    ("gpt-oss-20b", [("Base", "suite-eval-base", GREY),
                     ("Teacher A", "suite-eval-a-supp-v1-ep1", BLUE),
                     ("Teacher B (Yong et al.)", "suite-eval-b-yong", ORANGE)]),
    ("Qwen3-8B", [("Base", "eval-qwen-gate-base-v1", GREY),
                  ("Teacher A", "eval-qwen-gate-teacher-ep1", BLUE)]),
]


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else resolve("results/figures")
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.8))
    rows: list[list] = []
    for ax, (model, runs) in zip(axes, PANELS):
        ser = []
        for name, run, col in runs:
            toks = [r["n_analysis_tokens"] for r in samples(run)
                    if r["cell"] == "baseline" and r.get("n_analysis_tokens") is not None]
            c = Counter(sum(t >= e for e in EDGES) - 1 for t in toks)
            n, med = len(toks), statistics.median(toks)
            ser.append((f"{name} (median {med:,.0f})", col,
                        [(100 * c[i] / n, NAN, NAN) for i in range(len(EDGES))]))
            rows += [[model, name, run, LABELS[i], c[i], n, 100 * c[i] / n, med]
                     for i in range(len(EDGES))]
        bars(ax, LABELS, ser, width=0.8 / len(runs))
        ax.set_xlabel(f"{model}: reasoning length with no instruction (tokens)")
        ax.set_ylabel("Share of replies (%)")
        ax.set_ylim(0, 90)
        ax.legend(loc="lower left", fontsize=9, ncols=len(runs), bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save(fig, out, "fig14_eval_length_bins",
         ["model", "row", "run", "bin_tokens", "replies", "n", "pct", "median_tokens"], rows)


if __name__ == "__main__":
    main()
