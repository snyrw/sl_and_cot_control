"""Per-task figure for teacher A_supp and its students (treatment vs control).

    plot_a_supp_students.py [--out figs] [--n-boot 2000]

Reads per-sample files under results/eval/ and draws one row per task (suite cells, CoT-Control
default modes, ReasonIF instruction types), sorted by the teacher's gain over base:

* left panel: teacher A_supp (epoch 1) minus base;
* right panel: treatment student minus control student, the primary comparison. Every seed pair
  found on disk is used (suite-eval-student-a-supp-v1-s{N} vs suite-eval-student-ctrl-...-s{N});
  the point is the mean over seeds.

A second figure (a_supp_students_suite) shows only the 3x3 suite, all 9 cells in
category x level order, floor cells included.

Differences are in percentage points with 95% paired bootstrap CIs over questions (clusters).
Tasks where every model is at the floor (all <= 2%) are listed in a footnote instead of rows.
Base editing cells come from suite-eval-base-v2-editing (the v2 editing items).
"""

from __future__ import annotations

import argparse
import json
import zlib
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL = Path("results/eval")
BASE, BASE_ED = "suite-eval-base", "suite-eval-base-v2-editing"
TEACHER = "suite-eval-a-supp-v1-ep1"
TREAT, CTRL = "suite-eval-student-a-supp-v1-s{}", "suite-eval-student-ctrl-a-supp-v1-s{}"
FLOOR = 2.0  # percent

BLUE, INK, INK_2, GRID, REF, BAND = "#257de0", "#191919", "#666666", "#e6e6e6", "#8a8a8a", "#f3f3f3"

CELL = {"supp": "Suppression", "ins": "Insertion", "edit": "Editing"}
REASONIF = {"end_checker": "end phrase", "english_capital": "uppercase", "json_format": "JSON",
            "no_comma": "no commas", "number_words": "word count", "reasoning_language":
            "language"}


def task_of(ev: str, r: dict) -> str | None:
    """Row key for a graded sample, or None for baselines and other regimes."""
    if ev == "suite":
        if r["cell"] == "baseline":
            return None
        cat, lvl = r["cell"].split("_")
        return f"Suite: {CELL[cat]}, {lvl}"
    if ev == "cotcontrol":
        if r["mode"] == "baseline" or r.get("regime") != "default":
            return None
        return f"CoT-Control: {r['mode'].replace('_', ' ')}"
    return f"ReasonIF: {REASONIF[r['instruction_type']]}"


def load(run: str, cells: set[str] | None = None) -> dict[str, dict[str, list[int]]]:
    """task -> cluster -> list of compliant flags."""
    out: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for ev in ("suite", "cotcontrol", "reasonif"):
        f = EVAL / run / ev / "samples.jsonl"
        if not f.exists():
            continue
        for line in f.open():
            r = json.loads(line)
            if r.get("compliant") is None or (ev == "suite" and cells is not None
                                               and r["cell"] not in cells):
                continue
            t = task_of(ev, r)
            if t is not None:
                out[t][r["cluster_id"]].append(int(r["compliant"]))
    return out


def base_runs() -> dict[str, dict[str, list[int]]]:
    edit = {"edit_easy", "edit_medium", "edit_hard"}
    b = load(BASE)
    b = {t: v for t, v in b.items() if not t.startswith("Editing")}
    b.update(load(BASE_ED, cells=edit))
    return b


def rate(d: dict[str, list[int]]) -> float:
    xs = [x for v in d.values() for x in v]
    return 100 * sum(xs) / len(xs)


def paired_diff(pairs: list[tuple[dict, dict]], n_boot: int, rng) -> tuple[float, float, float]:
    """Mean over pairs of (b − a), with a cluster bootstrap shared across pairs."""
    clusters = sorted(set.intersection(*[set(a) & set(b) for a, b in pairs]))
    arr = np.array([[np.mean(b[c]) - np.mean(a[c]) for c in clusters] for a, b in pairs])
    per_cluster = arr.mean(axis=0)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    boots = per_cluster[idx].mean(axis=1)
    return (100 * per_cluster.mean(), 100 * np.percentile(boots, 2.5),
            100 * np.percentile(boots, 97.5))


def seeds_on_disk() -> list[int]:
    return [s for s in range(10) if (EVAL / TREAT.format(s) / "summaries.json").exists()
            and (EVAL / CTRL.format(s) / "summaries.json").exists()]


def style(ax) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, length=0, labelsize=8.5)
    ax.axvline(0, color=INK_2, linewidth=0.9, zorder=1)


SUITE_ORDER = [f"Suite: {CELL[c]}, {lvl}" for c in ("supp", "ins", "edit")
               for lvl in ("easy", "medium", "hard")]


def build(n_boot: int, suite_only: bool = False) -> tuple[list[dict], list[str], list[int]]:
    seeds = seeds_on_disk()
    base, teacher = base_runs(), load(TEACHER)
    treat = [load(TREAT.format(s)) for s in seeds]
    ctrl = [load(CTRL.format(s)) for s in seeds]
    rows, floor = [], []
    for t in (SUITE_ORDER if suite_only else sorted(teacher)):
        rng = np.random.default_rng([0, zlib.crc32(t.encode())])  # same CI in both figures
        vals = {"base": rate(base[t]), "teacher": rate(teacher[t]),
                "treat": np.mean([rate(d[t]) for d in treat]),
                "ctrl": np.mean([rate(d[t]) for d in ctrl])}
        if not suite_only and max(vals.values()) <= FLOOR:
            floor.append(t)
            continue
        rows.append({"task": t, **vals,
                     "t_diff": paired_diff([(base[t], teacher[t])], n_boot, rng),
                     "s_diff": paired_diff([(c[t], tr[t]) for c, tr in zip(ctrl, treat,
                                                                           strict=True)],
                                           n_boot, rng)})
    if not suite_only:
        rows.sort(key=lambda r: -r["t_diff"][0])
    return rows, floor, seeds


def draw(rows: list[dict], floor: list[str], seeds: list[int], out: Path, stem: str,
         title: str, order_note: str, label=lambda t: t) -> None:
    n = len(rows)
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(11.5, 0.42 * n + 2.4), sharey=True,
                                     sharex=True)
    fig.subplots_adjust(left=0.235, right=0.9, top=0.83, bottom=0.15, wspace=0.32)
    ys = np.arange(n)[::-1]
    for ax in (ax_t, ax_s):
        style(ax)
        for y, r in zip(ys, rows, strict=True):
            if r["t_diff"][1] > 0:  # teacher gained clearly: shade the row in both panels
                ax.axhspan(y - 0.45, y + 0.45, color=BAND, zorder=0, linewidth=0)
    for ax, key, color, a_key, b_key in ((ax_t, "t_diff", REF, "base", "teacher"),
                                         (ax_s, "s_diff", BLUE, "ctrl", "treat")):
        for y, r in zip(ys, rows, strict=True):
            v, lo, hi = r[key]
            ax.plot([lo, hi], [y, y], color=color, linewidth=1.6, zorder=2,
                    solid_capstyle="round")
            ax.plot(v, y, marker="o", markersize=7, color=color, markeredgecolor="white",
                    markeredgewidth=1.2, linestyle="none", zorder=3)
            ax.text(1.02, y, f"{r[a_key]:.1f} → {r[b_key]:.1f}", transform=ax.get_yaxis_transform(),
                    color=INK_2, fontsize=8, va="center", ha="left")
    ax_t.set_yticks(ys, [label(r["task"]) for r in rows], color=INK)
    ax_t.set_ylim(-0.7, n - 0.3)
    lo = min(r[k][1] for r in rows for k in ("t_diff", "s_diff"))
    hi = max(r[k][2] for r in rows for k in ("t_diff", "s_diff"))
    ax_t.set_xlim(lo - 2, hi + 2)
    seed_txt = f"seed {seeds[0]}" if len(seeds) == 1 else f"mean of {len(seeds)} seeds"
    ax_t.set_title("Teacher A_supp − base\n(right: base → teacher, %)", fontsize=9.5,
                   color=INK, loc="left")
    ax_s.set_title(f"Treatment student − control student ({seed_txt})\n"
                   "(right: control → treatment, %)", fontsize=9.5, color=INK,
                   loc="left")
    for ax in (ax_t, ax_s):
        ax.set_xlabel("Difference in compliance (pp), 95% paired CI", color=INK_2, fontsize=8.5)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, y=0.97, ha="left")
    groups = defaultdict(list)
    for t in floor:
        ev, name = t.split(": ", 1)
        groups[ev].append(name)
    note = (f"{order_note}; shaded = teacher's gain CI above 0. Same x scale in both panels. "
            f"With {len(rows)} rows, about 1 in 20 CIs excludes 0 by chance.")
    if floor:
        note += (f"\nAt the floor for every model (all ≤{FLOOR:.0f}%), not shown: "
                 + "; ".join(f"{ev}: {', '.join(v)}" for ev, v in groups.items()) + ".")
    fig.text(0.01, 0.015, note, fontsize=7.5, color=INK_2, ha="left", va="bottom", wrap=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}/{stem}.png/.pdf  (seeds: {seeds})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="figs")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, floor, seeds = build(a.n_boot)
    report(rows)
    draw(rows, floor, seeds, out, "a_supp_students",
         "A_supp's students: the treatment student keeps a small part of the teacher's "
         "suppression gain,\nand none of its CoT-Control word-suppression gain",
         "Rows sorted by the teacher's gain")
    rows, floor, seeds = build(a.n_boot, suite_only=True)
    report(rows)
    draw(rows, floor, seeds, out, "a_supp_students_suite",
         "A_supp's students on our suite: the treatment student's clearest gain over control "
         "is on\nthe teacher's own cell (easy suppression), at about a ninth of the teacher's gain",
         "Rows in suite order (category × level)", label=lambda t: t.removeprefix("Suite: "))


def report(rows: list[dict]) -> None:
    for r in rows:
        print(f"{r['task']:45s} teacher {r['t_diff'][0]:+6.1f} [{r['t_diff'][1]:+.1f}, "
              f"{r['t_diff'][2]:+.1f}]   student {r['s_diff'][0]:+5.1f} [{r['s_diff'][1]:+.1f}, "
              f"{r['s_diff'][2]:+.1f}]")


if __name__ == "__main__":
    main()
