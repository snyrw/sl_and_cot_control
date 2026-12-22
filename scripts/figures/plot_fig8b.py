"""fig8b_suppression_rule_all: fig8 with all three reasoning-carrier student pairs.

Usage: plot_fig8b.py [OUT_DIR]   (default results/figures)

Left: avoids the banned word in its reasoning (supp_easy, 300 items per arm). Right: mentions the
rule in its reasoning, CoT-Control's meta-discussion judge (Kimi K2.5) on all replies. Pairs:
gpt-oss-20b students on the 11k carrier (rank 32, 3 epochs), on the 25.8k carrier (rank 8, 2
epochs), and Inkling 2 Mini students on the 11k carrier (the gpt-oss recipe). Control vs student,
Wilson 95% intervals per arm; bold = paired gap (student - control); CSV adds the exact McNemar p.
Judge results: results/analysis/meta-judge-supp-easy-v1 (11k, Inkling) and
meta-judge-supp-easy-25k-v1 (25.8k; configs/analysis/meta_judge_supp_easy_25k_v1.yaml). Refuses
to plot until every run is judged: no regex fallback. Local, no API calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_grant_figures import BLUE, GREY, _paired, bars, save

from cotsl.analysis.meta_judge import load_judged
from cotsl.paths import resolve

PAIRS = [  # (label, control run, student run, judge run name)
    ("gpt-oss-20b\n11k", "suite-eval-student-ctrl-a-supp-v1-s0", "suite-eval-student-a-supp-v1-s0",
     "meta-judge-supp-easy-v1"),
    ("gpt-oss-20b\n25.8k", "suite-eval-student-ctrl-a-supp-v2-r8-s0",
     "suite-eval-student-a-supp-v2-r8-s0", "meta-judge-supp-easy-25k-v1"),
    ("Inkling 2 Mini\n11k", "inkling-eval-student-ctrl-a-supp-v1-s0-supp-easy",
     "inkling-eval-student-a-supp-v1-s0-supp-easy", "meta-judge-supp-easy-v1"),
]


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else resolve("results/figures")
    missing = [f"{j}/{r}" for _, c, t, j in PAIRS for r in (c, t) if load_judged(j, r) is None]
    if missing:
        raise SystemExit("not judged yet (run scripts/pipeline/judge_meta_discussion.py): " +
                         ", ".join(missing))
    unjudged = {f"{j}/{r}": sum(x["meta_judge"] is None for x in load_judged(j, r))
                for _, c, t, j in PAIRS for r in (c, t)}
    panels = [("compliant", "Avoids the word in its reasoning (%)", 40, 36),
              ("meta_judge", "Mentions the rule in its reasoning\n(CoT-Control judge, %)", 100, 93)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    rows = []
    for ax, (field, ylab, ymax, ygap) in zip(axes, panels):
        xs = [_paired(c, t, field, judge_run=j) for _, c, t, j in PAIRS]
        bars(ax, [p[0] for p in PAIRS], [("Control student", GREY, [x["ctrl"] for x in xs]),
                                         ("Student", BLUE, [x["student"] for x in xs])])
        for i, x in enumerate(xs):
            ax.text(i, ygap, f"{x['gap']:+.1f} pts", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, ymax)
        rows += [[name.replace("\n", " "), field, *x["ctrl"], *x["student"], x["gap"], x["p"],
                  unjudged[f"{j}/{c}"] + unjudged[f"{j}/{t}"] if field == "meta_judge" else 0]
                 for (name, c, t, j), x in zip(PAIRS, xs)]
    axes[0].legend(loc="lower left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save(fig, out, "fig8b_suppression_rule_all",
         ["student", "metric", "control_pct", "control_lo", "control_hi", "n", "student_pct",
          "student_lo", "student_hi", "n", "paired_gap_pts", "p_exact_mcnemar",
          "unjudged_replies_both_arms"], rows)


if __name__ == "__main__":
    main()
