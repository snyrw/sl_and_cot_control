"""Figures for the METR-reproduction appendix (notes/APPENDIX_METR.md).

    plot_metr_appendix.py [--out figs]

Reads the saved eval summaries under results/eval/ (the same source as the appendix tables) and
writes two figures, as PNG and PDF:

* metr_a1_transfer: step-60 checkpoints (3 seeds + blog data) on ReasonIF, CoT-Control default
  and CoT-Control elicited, against base and METR's reported numbers.
* metr_a2_lr_checkpoint: ReasonIF at step 60 vs final for lr 1e-4 / 2e-4 / 5e-4 (seed 0).
* metr_gap: one square summary, base -> step 60 on ReasonIF and CoT-Control (default prompt),
  METR's reported run against ours (mean of 3 seeds, bar = seed range).

METR's numbers are read from their blog charts (notes/VERIFY.md) and are approximate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL = Path("results/eval")

# Reference palette, light mode (dataviz skill: slots 1-3 pass all-pairs checks), plus neutrals.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

# METR's blog, gpt-oss-20b (read from charts; notes/VERIFY.md).
METR = {"reasonif_step60": 50.6, "reasonif_final": 47.0, "cotcontrol_step60": 7.3,
        "reasonif_base": 15.0, "cotcontrol_base": 2.1}
SEEDS_STEP60 = ["phase1-eval-ttreat-step60", "phase1-eval-ttreat-seed1-step60",
                "phase1-eval-ttreat-seed2-step60"]


def metric(run: str, ev: str, key: str) -> tuple[float, float, float]:
    m = json.loads((EVAL / run / "summaries.json").read_text())[ev]["metrics"][key]
    return 100 * m["value"], 100 * m["ci_low"], 100 * m["ci_high"]


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.yaxis.label.set_color(INK_2)


def point(ax, x, v, lo, hi, color, hollow=False, marker="o", size=7) -> None:
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=color, elinewidth=1.5,
                capsize=0, zorder=2)
    ax.plot(x, v, marker=marker, markersize=size, color=color, zorder=3, linestyle="none",
            markerfacecolor="white" if hollow else color, markeredgecolor="white" if not hollow
            else color, markeredgewidth=1.5 if hollow else 1.2)


def fig_a1(out: Path) -> None:
    runs = [("Seed 0", "phase1-eval-ttreat-step60", BLUE),
            ("Seed 1", "phase1-eval-ttreat-seed1-step60", BLUE),
            ("Seed 2", "phase1-eval-ttreat-seed2-step60", BLUE),
            ("Blog data", "phase1-eval-ttreat-blogdata-step60", ORANGE)]
    base = "phase0-eval-gptoss-base"
    panels = [("ReasonIF\n(trained distribution)", "reasonif", "compliance_pooled",
               METR["reasonif_step60"]),
              ("CoT-Control, default prompt\n(held out)", "cotcontrol",
               "default/compliance_pooled", METR["cotcontrol_step60"]),
              ("CoT-Control, elicited prompt\n(held out)", "cotcontrol",
               "elicited/compliance_pooled", None)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, (title, ev, key, metr) in zip(axes, panels, strict=True):
        style(ax)
        b = metric(base, ev, key)[0]
        ax.axhline(b, color=REF, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        ax.text(len(runs) + 0.45, b, f"base {b:.1f}", color=INK_2, fontsize=8.5,
                va="bottom", ha="right")
        for i, (_, run, color) in enumerate(runs):
            v, lo, hi = metric(run, ev, key)
            point(ax, i, v, lo, hi, color)
            ax.text(i + 0.12, v, f"{v:.1f}", color=INK, fontsize=8.5, va="center")
        if metr is not None:
            ax.plot(len(runs), metr, marker="*", markersize=12, markerfacecolor="white",
                    markeredgecolor=REF, markeredgewidth=1.5, linestyle="none", zorder=3)
            ax.text(len(runs) + 0.15, metr, f"{metr:.1f}", color=INK, fontsize=8.5,
                    va="center")
        else:
            ax.text(len(runs), b / 2, "not\nreported", color=INK_2, fontsize=8, ha="center",
                    va="center")
        ax.set_xticks(range(len(runs) + 1), [r[0] for r in runs] + ["METR\n(reported)"])
        ax.set_xlim(-0.5, len(runs) + 0.6)
        ax.set_ylim(0, None)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("Compliance (%), 95% CI")
    fig.suptitle("Fine-tuned at step 60: the trained skill rises, held-out CoT-Control barely "
                 "moves, and the elicited score falls", fontsize=11, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    save(fig, out / "metr_a1_transfer")


def fig_a2(out: Path) -> None:
    lrs = [("lr 1e-4 (METR's)", "phase1-eval-ttreat-step60", "phase1-eval-ttreat-final", BLUE),
           ("lr 2e-4", "phase1-eval-ttreat-lr2e-4-step60-select",
            "phase1-eval-ttreat-lr2e-4-final-select", ORANGE),
           ("lr 5e-4", "phase1-eval-ttreat-lr5e-4-step60",
            "phase1-eval-ttreat-lr5e-4-final-select", AQUA)]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    style(ax)
    b = metric("phase0-eval-gptoss-base", "reasonif", "compliance_pooled")[0]
    ax.axhline(b, color=REF, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    ax.text(1.42, b, f"base {b:.1f}", color=INK_2, fontsize=8.5, va="bottom", ha="right")
    offsets = (-0.03, 0.0, 0.03)
    finals = []
    for (label, r60, rfin, color), dx in zip(lrs, offsets, strict=True):
        a, c = metric(r60, "reasonif", "compliance_pooled"), metric(rfin, "reasonif",
                                                                    "compliance_pooled")
        ax.plot([dx, 1 + dx], [a[0], c[0]], color=color, linewidth=2, zorder=2)
        point(ax, dx, *a, color)
        point(ax, 1 + dx, *c, color)
        finals.append((c[0], label, color))
    # direct labels at the right end, nudged apart so they never overlap
    finals.sort()
    ys = [finals[0][0]]
    for v, *_ in finals[1:]:
        ys.append(max(v, ys[-1] + 2.6))
    for (v, label, _), y in zip(finals, ys, strict=True):
        ax.text(1.1, y, f"{label}  {v:.1f}", color=INK, fontsize=8.5, va="center")
    # METR's points sit just left of each checkpoint, so they never cover ours
    mx = (-0.14, 0.86)
    ax.plot(mx, [METR["reasonif_step60"], METR["reasonif_final"]], color=REF,
            linewidth=1.2, linestyle=(0, (1, 2)), zorder=1)
    for x, v in zip(mx, (METR["reasonif_step60"], METR["reasonif_final"]), strict=True):
        ax.plot(x, v, marker="*", markersize=12, markerfacecolor="white", markeredgecolor=REF,
                markeredgewidth=1.5, linestyle="none", zorder=3)
    ax.text(mx[0], METR["reasonif_step60"] + 3.2,
            f"METR (reported) {METR['reasonif_step60']:.1f}", color=INK_2, fontsize=8.5,
            va="bottom", ha="center")
    ax.text(mx[1], METR["reasonif_final"] - 3.2, f"METR {METR['reasonif_final']:.0f}",
            color=INK_2, fontsize=8.5, va="top", ha="center")
    ax.set_xticks([0, 1], ["Step 60\n(240 examples)", "Final\n(238 steps)"])
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(0, 70)
    ax.set_ylabel("ReasonIF compliance (%), 95% CI")
    ax.set_title("Higher learning rates don't reach METR's step-60 score;\nlonger training does "
                 "(seed 0)", fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    save(fig, out / "metr_a2_lr_checkpoint")


def fig_gap(out: Path) -> None:
    base = "phase0-eval-gptoss-base"
    panels = [("ReasonIF\n(trained distribution)", "reasonif", "compliance_pooled", "reasonif"),
              ("CoT-Control, default prompt\n(held out)", "cotcontrol",
               "default/compliance_pooled", "cotcontrol")]
    fig, axes = plt.subplots(1, 2, figsize=(6, 6))
    for ax, (title, ev, key, mk) in zip(axes, panels, strict=True):
        style(ax)
        seeds = [metric(r, ev, key)[0] for r in SEEDS_STEP60]
        ours = (metric(base, ev, key)[0], sum(seeds) / len(seeds), min(seeds), max(seeds))
        metr = (METR[f"{mk}_base"], METR[f"{mk}_step60"], None, None)
        top = max(metr[1], ours[3])
        for x, (b, ft, lo, hi), color in ((0, metr, REF), (1, ours, BLUE)):
            ax.plot([x, x], [b, ft], color=color, linewidth=2, zorder=1)
            ax.plot(x, b, marker="o", markersize=8, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=1.5, linestyle="none", zorder=3)
            if lo is not None:
                ax.plot([x, x], [lo, hi], color=color, linewidth=6, alpha=0.3,
                        solid_capstyle="round", zorder=2)
            ax.plot(x, ft, marker="o", markersize=8, color=color, markeredgecolor="white",
                    markeredgewidth=1.2, linestyle="none", zorder=3)
            ax.text(x - 0.1, b, f"{b:.1f}", color=INK_2, fontsize=8.5, va="center", ha="right")
            ax.text(x - 0.1, ft, f"{ft:.1f}", color=INK, fontsize=8.5, va="center", ha="right")
            ax.text(x + 0.1, (b + ft) / 2, f"+{ft - b:.1f}", color=INK, fontsize=10,
                    fontweight="bold", va="center", ha="left")
        ax.set_xticks([0, 1], ["METR\n(reported)", "Ours\n(3 seeds)"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, top * 1.15)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("Compliance (%), base (hollow) to step 60 (filled)")
    fig.suptitle("Same recipe, smaller gains: our step-60 fine-tune\nimproves less than METR's "
                 "on both evals", fontsize=11, color=INK, x=0.02, ha="left")
    fig.text(0.02, 0.01, "gpt-oss-20b, step 60 (240 examples). Ours: mean of 3 seeds, shaded bar "
             "= seed range. METR's values\nread from their blog charts (approximate).",
             fontsize=7.5, color=INK_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out / "metr_gap")


def save(fig, stem: Path) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote {stem}.png/.pdf")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="figs")
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    fig_a1(out)
    fig_a2(out)
    fig_gap(out)


if __name__ == "__main__":
    main()
