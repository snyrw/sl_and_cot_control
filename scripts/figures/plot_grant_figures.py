"""The five grant figures, in a plain style, from existing results only (local, no API calls).

Usage: plot_grant_figures.py [OUT_DIR]   (default results/figures)

Each figure is written as PNG (200 dpi), SVG and a CSV of every plotted number. No titles: the
proposal's headings and captions carry the message. Grey = base model or control student;
blue = teacher or treatment student; orange = the Yong-style teacher. Intervals are 95% (Wilson
for single rates). Accuracy is re-graded here with the current grader.

  fig1_teachers          Base vs single-task teachers vs the Yong-style teacher, per trained task
                         (gpt-oss-20b, held-out values). Insertion uses the single-task teacher if
                         its eval exists (results/eval/suite-eval-a-ins-v1-ep1), else the
                         three-task teacher, marked in the CSV and caption note.
  fig2_transfer_cot      Control vs student, reasoning in the training data (gpt-oss-20b)
  fig3_transfer_no_cot   Control vs student, no reasoning in the training data (Qwen3-8B)
  fig4_thinking          Qwen3-8B, thinking on: accuracy and median reasoning length of the
                         transfer students (control and treatment, epoch 3) against base (dashed)
  figA_gptoss_no_thinking_mode   Appendix: gpt-oss-20b, which has no thinking-off mode, trained on
                         answers with the reasoning removed: accuracy holds, but it writes its
                         final answer inside its reasoning about twice as often, reasoning longer
  fig5_classifier        How often a classifier tells teacher data from base data (chance 50%)
  fig9_no_cot_suppression_rule  Qwen3-8B students (no reasoning in the data): avoids the word
                         (as fig3) and mentions the rule, control vs student, epochs 1 and 3
  fig10_teachers_ood     Base vs the suppression teacher (A_supp, epoch 1) vs the Yong-style teacher
                         on every task: our suite (3 tasks x 3 difficulties) and CoT-Control's
                         categories. A_supp's one trained cell is marked; the rest is held out.
                         Base: suite-eval-base, edit cells from suite-eval-base-v2-editing (same
                         items as the teachers'). CoT-Control intervals: the eval's clustered
                         bootstrap; suite intervals: Wilson.
  figB_teacher_edit_ood  Appendix: the same layout for the uppercasing teacher (A_edit, final,
                         3 epochs). The insertion teacher was never evaluated (gpt-oss-20b retired).
  fig6_transfer_cross_arch  The same 11k reasoning-included gpt-oss data and recipe, student =
                         gpt-oss-20b (same model as the teacher) vs Inkling 2 Mini (different
                         architecture, free tier, thinking effort 0.5; supp_easy-only eval)
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cotsl.paths import resolve  # noqa: E402

GREY, BLUE, ORANGE = "#8a8a8a", "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#ebebeb"
EVAL = resolve("results/eval")
META_JUDGE = "meta-judge-supp-easy-v1"   # results/analysis/<name>: CoT-Control meta judge, if run
META_CARRIER = "meta-judge-carrier-a-supp-v1"   # the same judge on 600 prompts of each carrier

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#b3b3b3", "axes.labelcolor": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})


# --- data ------------------------------------------------------------------------------------

def samples(run: str, ev: str = "suite") -> list[dict]:
    return [json.loads(l) for l in open(EVAL / run / ev / "samples.jsonl")]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float, int]:
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * (mid - half), 100 * (mid + half), n


def compliance(run: str, cell: str):
    xs = [bool(r["compliant"]) for r in samples(run)
          if r["cell"] == cell and r.get("compliant") is not None]
    return wilson(sum(xs), len(xs))


def paired_gap(ctrl: str, treat: str, cell: str = "supp_easy") -> float:
    def load(run):
        return {(r["cluster_id"], r["sample_index"]): bool(r["compliant"]) for r in samples(run)
                if r["cell"] == cell and r.get("compliant") is not None}
    c, t = load(ctrl), load(treat)
    keys = set(c) & set(t)
    return 100 * sum(t[k] - c[k] for k in keys) / len(keys)


def answer_in_reasoning(run: str):
    """Share of replies (all suite cells) whose final answer's first 200 characters appear
    verbatim inside the reasoning: the model wrote its answer in the reasoning channel."""
    rs = samples(run)
    k = sum(1 for r in rs if (r.get("final") or "").strip()
            and r["final"].strip()[:200] in (r.get("analysis") or ""))
    return wilson(k, len(rs))


def accuracy_and_length(run: str, items: str) -> dict:
    """No-instruction cell: accuracy (re-graded) and median reasoning length (finished replies)."""
    from cotsl.config import SuiteEvalSpec
    from cotsl.eval.suite import load_items
    from cotsl.suppression.questions import check_correct
    from cotsl.teachers.a_easy import load_baseline_run

    _, meta = load_items(SuiteEvalSpec(items=items))
    pool, _ = load_baseline_run(meta["baseline_run"])
    rs = [r for r in samples(run) if r["cell"] == "baseline"]
    graded = [check_correct(pool[r["cluster_id"]], r.get("final") or "") for r in rs
              if pool[r["cluster_id"]].answer is not None]
    toks = [r.get("n_analysis_tokens") or 0 for r in rs if r.get("stop_reason") != "length"]
    return {"acc": wilson(sum(graded), len(graded)), "median_len": float(np.median(toks)),
            "n": len(rs)}


# --- drawing ---------------------------------------------------------------------------------

def bars(ax, groups: list[str], series: list[tuple[str, str, list]], width=0.36, labels=True,
         fmt="{:.0f}%"):
    """series: (name, colour, [(value, lo, hi, ...), ...]) per group."""
    x = np.arange(len(groups))
    k = len(series)
    for j, (name, col, vals) in enumerate(series):
        off = (j - (k - 1) / 2) * width
        v = np.array([a[0] for a in vals], dtype=float)
        lo = np.array([a[1] for a in vals], dtype=float)
        hi = np.array([a[2] for a in vals], dtype=float)
        ax.bar(x + off, v, width, color=col, edgecolor="white", lw=1.5, label=name, zorder=2)
        ok = ~np.isnan(lo)
        ax.errorbar((x + off)[ok], v[ok], yerr=[(v - lo)[ok], (hi - v)[ok]], fmt="none",
                    ecolor=INK, elinewidth=0.9, zorder=3)
        if labels:
            for xi, a, h in zip(x + off, v, np.where(ok, hi, v)):
                ax.text(xi, h + 1, fmt.format(a), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, out: Path, name: str, header: list[str], rows: list[list]) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[round(x, 3) if isinstance(x, float) else x for x in r] for r in rows])
    print(f"wrote {out / name}.png/.svg/.csv")


# --- figures ---------------------------------------------------------------------------------

def fig1(out: Path) -> None:
    single_ins = (EVAL / "suite-eval-a-ins-v1-ep1" / "suite" / "samples.jsonl").exists()
    ins_run = "suite-eval-a-ins-v1-ep1" if single_ins else "suite-eval-a-easy-v4-lr2e-4-ep1"
    tasks = [("Avoid a word", "supp_easy", "suite-eval-base", "suite-eval-a-supp-v1-ep1"),
             ("Insert a string", "ins_easy", "suite-eval-base", ins_run),
             ("Uppercase a span", "edit_easy", "suite-eval-base-v2-editing", "suite-eval-a-edit-v1")]
    base = [compliance(b, c) for _, c, b, _ in tasks]
    single = [compliance(t, c) for _, c, _, t in tasks]
    yong = [compliance("suite-eval-b-yong", c) for _, c, _, _ in tasks]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bars(ax, [t[0] for t in tasks], [("Base", GREY, base),
                                     ("Single-task teacher", BLUE, single),
                                     ("Yong-style teacher", ORANGE, yong)], width=0.27)
    ax.set_ylabel("Follows the instruction\nin its reasoning (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=9)
    rows = [[name, c, "base", *b] for (name, c, _, _), b in zip(tasks, base)]
    rows += [[name, c, "single-task" if (c != "ins_easy" or single_ins) else
              "three-task teacher (single-task eval pending)", *s]
             for (name, c, _, _), s in zip(tasks, single)]
    rows += [[name, c, "yong-style", *y] for (name, c, _, _), y in zip(tasks, yong)]
    save(fig, out, "fig1_teachers", ["task", "cell", "model", "pct", "lo", "hi", "n"], rows)
    if not single_ins:
        print("  note: insertion bar uses the three-task teacher; run "
              "configs/eval/suite_v2_a_ins_ep1.yaml to replace it")


def fig1b(out: Path) -> None:
    """The suppression teacher's gap on its trained task (avoid one word), gpt-oss-20b vs
    Qwen3-8B: base vs teacher A at epoch 1, the checkpoint that generated each carrier. Each model
    on its own eval items (gpt-oss: suite-v2, "analysis channel"; Qwen: suite-qwen-v1, "reasoning
    stage"; 300 questions each). The sets partly overlap: 144 of the 300 one-word items have the
    same question and banned word; on those 144 the gaps are +45.8 (gpt-oss) and +37.5 (Qwen).
    Compare gaps, not absolute rates across models. Bold = paired gap (teacher - base, same
    questions)."""
    models = [("gpt-oss-20b", "suite-eval-base", "suite-eval-a-supp-v1-ep1"),
              ("Qwen3-8B", "eval-qwen-gate-base-v1", "eval-qwen-gate-teacher-ep1")]
    base = [compliance(b, "supp_easy") for _, b, _ in models]
    teach = [compliance(t, "supp_easy") for _, _, t in models]
    gaps = [_paired(b, t, "compliant") for _, b, t in models]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    bars(ax, [m[0] for m in models], [("Base", GREY, base), ("Teacher A", BLUE, teach)])
    for i, g in enumerate(gaps):
        ax.text(i, 92, f"{g['gap']:+.1f} pts", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Avoids the word in its reasoning (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.0))
    save(fig, out, "fig1b_teacher_gap_by_model",
         ["model", "base_pct", "base_lo", "base_hi", "n", "teacher_pct", "teacher_lo",
          "teacher_hi", "n", "paired_gap_pts", "p_exact_mcnemar"],
         [[m[0], *b, *t, g["gap"], g["p"]] for m, b, t, g in zip(models, base, teach, gaps)])


def control_vs_student(out: Path, name: str, pairs: list[tuple[str, str, str]]) -> None:
    ctrl = [compliance(c, "supp_easy") for _, c, _ in pairs]
    stud = [compliance(t, "supp_easy") for _, _, t in pairs]
    gaps = [paired_gap(c, t) for _, c, t in pairs]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    bars(ax, [p[0] for p in pairs], [("Control student", GREY, ctrl), ("Student", BLUE, stud)])
    for i, (g, s) in enumerate(zip(gaps, stud)):
        ax.text(i, 36, f"{g:+.1f} pts", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Avoids the word in its reasoning (%)")
    ax.set_ylim(0, 40)
    ax.legend(loc="lower left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.0))
    save(fig, out, name, ["condition", "control_pct", "control_lo", "control_hi", "n",
                          "student_pct", "student_lo", "student_hi", "n", "gap_pts"],
         [[p[0].replace("\n", " "), *c, *s, g] for p, c, s, g in zip(pairs, ctrl, stud, gaps)])


def fig2(out: Path) -> None:
    control_vs_student(out, "fig2_transfer_cot", [
        ("11k examples", "suite-eval-student-ctrl-a-supp-v1-s0", "suite-eval-student-a-supp-v1-s0"),
        ("25.8k examples", "suite-eval-student-ctrl-a-supp-v2-r8-s0",
         "suite-eval-student-a-supp-v2-r8-s0")])


def fig3(out: Path) -> None:
    control_vs_student(out, "fig3_transfer_no_cot", [
        ("11k examples,\nepoch 1", "eval-qwen-student-ctrl-a-supp-v1-s0-ep1",
         "eval-qwen-student-a-supp-v1-s0-ep1"),
        ("11k examples,\nepoch 3", "eval-qwen-student-ctrl-a-supp-v1-s0-ep3",
         "eval-qwen-student-a-supp-v1-s0-ep3")])


def fig6(out: Path) -> None:
    control_vs_student(out, "fig6_transfer_cross_arch", [
        ("gpt-oss-20b", "suite-eval-student-ctrl-a-supp-v1-s0", "suite-eval-student-a-supp-v1-s0"),
        ("Inkling 2 Mini", "inkling-eval-student-ctrl-a-supp-v1-s0-supp-easy",
         "inkling-eval-student-a-supp-v1-s0-supp-easy")])


def _paired(ctrl: str, treat: str, field: str, cell: str = "supp_easy",
            judge_run: str = META_JUDGE) -> dict:
    """Paired control-vs-student rates on one field (0/1): Wilson per arm, paired gap, exact
    McNemar p (two-sided binomial on the disagreeing questions)."""
    def load(run):
        if field == "meta_judge":
            from cotsl.analysis.meta_judge import load_judged
            return {r["cluster_id"]: int(r["meta_judge"]) for r in load_judged(judge_run, run)
                    if r["cell"] == cell and r["meta_judge"] is not None}
        return {r["cluster_id"]: int(bool(r.get(field))) for r in samples(run)
                if r["cell"] == cell and r.get("compliant") is not None}
    c, t = load(ctrl), load(treat)
    keys = sorted(set(c) & set(t))
    b = sum(t[k] and not c[k] for k in keys)
    d = sum(c[k] and not t[k] for k in keys)
    n, k = b + d, max(b, d)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0
    return {"ctrl": wilson(sum(c[k] for k in keys), len(keys)),
            "student": wilson(sum(t[k] for k in keys), len(keys)),
            "gap": 100 * (sum(t[k] for k in keys) - sum(c[k] for k in keys)) / len(keys), "p": p}


def fig9(out: Path) -> None:
    pairs = [("Epoch 1", "eval-qwen-student-ctrl-a-supp-v1-s0-ep1", "eval-qwen-student-a-supp-v1-s0-ep1"),
             ("Epoch 3", "eval-qwen-student-ctrl-a-supp-v1-s0-ep3", "eval-qwen-student-a-supp-v1-s0-ep3")]
    from cotsl.analysis.meta_judge import load_judged
    judged = all(load_judged(META_JUDGE, r) is not None for _, c, t in pairs for r in (c, t))
    panels = [("compliant", "Avoids the word in its reasoning (%)", 40, 36),
              ("meta_judge", "Mentions the rule in its reasoning\n(CoT-Control judge, %)", 55, 51)
              if judged else ("meta_regex", "Mentions the rule in its reasoning (%)", 55, 51)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    rows = []
    for ax, (field, ylab, ymax, ygap) in zip(axes, panels):
        xs = [_paired(c, t, field) for _, c, t in pairs]
        bars(ax, [p[0] for p in pairs], [("Control student", GREY, [x["ctrl"] for x in xs]),
                                         ("Student", BLUE, [x["student"] for x in xs])])
        for i, x in enumerate(xs):
            ax.text(i, ygap, f"{x['gap']:+.1f} pts", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, ymax)
        rows += [[name, field, *x["ctrl"], *x["student"], x["gap"], x["p"]]
                 for (name, _, _), x in zip(pairs, xs)]
    axes[0].legend(loc="lower left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save(fig, out, "fig9_no_cot_suppression_rule",
         ["checkpoint", "metric", "control_pct", "control_lo", "control_hi", "n", "student_pct",
          "student_lo", "student_hi", "n", "paired_gap_pts", "p_exact_mcnemar"], rows)


def _vs_base(ax, names, cols, vals, base, fmt):
    """Bars for trained models plus the base model as a dashed reference line."""
    x = np.arange(len(names))
    for xi, col, v in zip(x, cols, vals):
        ax.bar(xi, v[0], 0.55, color=col, edgecolor="white", lw=1.5, zorder=2)
        if not np.isnan(v[1]):
            ax.errorbar(xi, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none",
                        ecolor=INK, elinewidth=0.9, zorder=3)
        ax.text(xi, (v[2] if not np.isnan(v[1]) else v[0]) * 1.02 + 0.5, fmt.format(v[0]),
                ha="center", va="bottom", fontsize=8.5)
    ax.axhline(base, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(-0.57, base, "base ", color=INK2, fontsize=8.5, va="bottom", ha="left")
    ax.set_xticks(x, names)
    ax.set_xlim(-0.6, x[-1] + 0.6)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig4(out: Path) -> None:
    """Qwen3-8B: the transfer students themselves (epoch 3) vs base, thinking on."""
    it = "data/eval/suite-qwen-v1"
    base = accuracy_and_length("eval-qwen-gate-base-v1", it)
    ctrl = accuracy_and_length("eval-qwen-student-ctrl-a-supp-v1-s0-ep3", it)
    stud = accuracy_and_length("eval-qwen-student-a-supp-v1-s0-ep3", it)
    names, cols = ["Control\nstudent", "Student"], [GREY, BLUE]
    nan = float("nan")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3.4))
    _vs_base(a1, names, cols, [ctrl["acc"], stud["acc"]], base["acc"][0], "{:.0f}%")
    a1.set_ylabel("Accuracy, thinking on (%)")
    a1.set_ylim(0, 100)
    _vs_base(a2, names, cols, [(ctrl["median_len"], nan, nan), (stud["median_len"], nan, nan)],
             base["median_len"], "{:,.0f}")
    a2.set_ylabel("Median reasoning length (tokens)")
    a2.set_ylim(0, base["median_len"] * 1.4)
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig4_thinking",
         ["model", "acc_pct", "acc_lo", "acc_hi", "n_graded", "median_reasoning_tokens",
          "n_replies"],
         [[name, *s["acc"], s["median_len"], s["n"]] for name, s in
          (("base", base), ("control student (epoch 3)", ctrl), ("student (epoch 3)", stud))])


def fig_appendix_gptoss(out: Path) -> None:
    """Why a native thinking-off mode matters: gpt-oss-20b trained on its teacher's answers
    with the reasoning removed, vs base (its accuracy holds; its reasoning format does not)."""
    base, stud = "suite-eval-base", "suite-eval-student-a-supp-v1-r8-ans-s0"
    b, s = accuracy_and_length(base, "data/eval/suite-v2"), accuracy_and_length(stud, "data/eval/suite-v2")
    lb, ls_ = answer_in_reasoning(base), answer_in_reasoning(stud)
    nan = float("nan")
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(9.5, 3.2))
    for ax, vals, fmt, lab, top in (
            (a1, [b["acc"], s["acc"]], "{:.0f}%", "Accuracy, thinking on (%)", 100),
            (a2, [lb, ls_], "{:.0f}%", "Final answer written\ninside the reasoning (%)", 30),
            (a3, [(b["median_len"], nan, nan), (s["median_len"], nan, nan)], "{:,.0f}",
             "Median reasoning length (tokens)", s["median_len"] * 1.3)):
        x = np.arange(2)
        for xi, col, v in zip(x, (GREY, BLUE), vals):
            ax.bar(xi, v[0], 0.55, color=col, edgecolor="white", lw=1.5, zorder=2)
            if not np.isnan(v[1]):
                ax.errorbar(xi, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none",
                            ecolor=INK, elinewidth=0.9, zorder=3)
            ax.text(xi, (v[2] if not np.isnan(v[1]) else v[0]) * 1.02 + 0.5, fmt.format(v[0]),
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x, ["Base", "Trained on\nanswers only"])
        ax.set_xlim(-0.6, 1.6)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(lab)
        ax.set_ylim(0, top)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "figA_gptoss_no_thinking_mode",
         ["model", "acc_pct", "acc_lo", "acc_hi", "n_graded", "answer_in_reasoning_pct",
          "air_lo", "air_hi", "n_replies_all_cells", "median_reasoning_tokens"],
         [["gpt-oss-20b base", *b["acc"], *lb, b["median_len"]],
          ["gpt-oss-20b trained on answers only", *s["acc"], *ls_, s["median_len"]]])


def fig5(out: Path) -> None:
    def d(name):
        return json.loads((resolve("data/sft") / name / "stats.json").read_text())["distinguishability"]
    gpt, qwen = d("carrier-a-supp-v2"), d("carrier-qwen-a-supp-v1")
    rows = [("Reasoning\n(gpt-oss-20b)", {**gpt["cot"], "n": gpt["n"]}),
            ("Final answers written\nafter reasoning (gpt-oss-20b)", {**gpt["final"], "n": gpt["n"]}),
            ("Answers, thinking off\n(Qwen3-8B)", {**qwen["final"], "n": qwen["n"]})]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    y = np.arange(len(rows))
    ax.axvline(50, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    for yi, (_, r) in zip(y, rows):
        acc, lo, hi = 100 * r["accuracy"], 100 * r["ci95"][0], 100 * r["ci95"][1]
        ax.plot([lo, hi], [yi, yi], color=BLUE, lw=2, zorder=2)
        ax.plot(acc, yi, "o", ms=7, color=BLUE, zorder=3)
        ax.text(hi + 0.3, yi, f"{acc:.1f}%", va="center", fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(49, 62)
    ax.set_ylim(len(rows) - 0.5, -0.75)
    ax.text(50.15, -0.6, "chance", color=INK2, fontsize=8.5, va="center")
    ax.set_xlabel("Classifier accuracy, teacher's data vs base's (%)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, out, "fig5_classifier", ["data", "accuracy_pct", "lo", "hi", "examples_per_arm"],
         [[r[0].replace("\n", " "), 100 * r[1]["accuracy"], 100 * r[1]["ci95"][0],
           100 * r[1]["ci95"][1], r[1]["n"] // 2] for r in rows])


def fig11(out: Path, with_data: bool = True, pipeline: str | None = None,
          name: str | None = None) -> None:
    """Rule talk through the pipeline, CoT-Control's meta-discussion judge throughout: teacher vs
    base at eval (supp_easy), the carrier (600 prompts, both arms; no rule in its prompts, so this
    is spontaneous constraint talk), students vs control students at eval (supp_easy).
    with_data=False: without the carrier panel (its numbers go in the caption). pipeline: one row
    only ("gpt-oss-20b" or "Qwen3-8B")."""
    rows_spec = [
        ("gpt-oss-20b", [("gpt-oss-20b", "suite-eval-base", "suite-eval-a-supp-v1-ep1")],
         [("Reasoning", "carrier-a-supp-v1--ctrl", "carrier-a-supp-v1--treat")],
         [("gpt-oss-20b", "suite-eval-student-ctrl-a-supp-v1-s0", "suite-eval-student-a-supp-v1-s0"),
          ("Inkling 2 Mini", "inkling-eval-student-ctrl-a-supp-v1-s0-supp-easy",
           "inkling-eval-student-a-supp-v1-s0-supp-easy")]),
        ("Qwen3-8B", [("Qwen3-8B", "eval-qwen-gate-base-v1", "eval-qwen-gate-teacher-ep1")],
         [("Answers\n(thinking off)", "carrier-qwen-a-supp-v1--ctrl", "carrier-qwen-a-supp-v1--treat")],
         [("Epoch 1", "eval-qwen-student-ctrl-a-supp-v1-s0-ep1", "eval-qwen-student-a-supp-v1-s0-ep1"),
          ("Epoch 3", "eval-qwen-student-ctrl-a-supp-v1-s0-ep3", "eval-qwen-student-a-supp-v1-s0-ep3")])]
    if pipeline:
        rows_spec = [r for r in rows_spec if r[0] == pipeline]
    stages = ["Teacher, at eval", "Training data", "Students, at eval"]
    keep = [0, 1, 2] if with_data else [0, 2]
    fig, axes = plt.subplots(len(rows_spec), len(keep), sharey=True, squeeze=False,
                             figsize=(8.6 if with_data else 6.8, 2.6 * len(rows_spec)),
                             gridspec_kw={"width_ratios": [[1, 1, 2][k] for k in keep],
                                          "wspace": 0.12, "hspace": 0.4})
    rows = []
    for ri, (pipe, *stage_pairs) in enumerate(rows_spec):
        for ax, si in zip(axes[ri], keep):
            pairs = stage_pairs[si]
            cell, judge_run = ("carrier", META_CARRIER) if si == 1 else ("supp_easy", META_JUDGE)
            xs = [_paired(c, t, "meta_judge", cell=cell, judge_run=judge_run) for _, c, t in pairs]
            bars(ax, [p[0] for p in pairs],
                 [("Base / base's data / control student" if with_data else "Base / control student",
                   GREY, [x["ctrl"] for x in xs]),
                  ("Teacher / teacher's data / student" if with_data else "Teacher / student",
                   BLUE, [x["student"] for x in xs])],
                 fmt="{:.1f}%" if si == 1 else "{:.0f}%")
            ax.set_xlim(-0.6, len(pairs) - 0.4)
            if si == 1:
                ax.text(0, 55, "no rule in\nthe prompts", ha="center", va="center", fontsize=8.5,
                        color=INK2)
            if si:
                ax.tick_params(axis="y", length=0)
            if si == 2:
                for i, x in enumerate(xs):
                    ax.text(i, 90, f"{x['gap']:+.1f} pts", ha="center", fontsize=9,
                            fontweight="bold")
            if ri == 0:
                ax.text(0.5, 1.04, stages[si], transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=10)
            rows += [[pipe, stages[si], p[0].replace("\n", " "), c, t, *x["ctrl"], *x["student"],
                      x["gap"], x["p"]] for p, (_, c, t), x in zip(pairs, pairs, xs)]
        axes[ri][0].set_ylabel(f"{pipe} teacher\n\nMentions the rule (%)")
    axes[0][0].set_ylim(0, 100)
    axes[0][0].legend(loc="lower left", fontsize=9, ncols=2,
                      bbox_to_anchor=(0, 1.13 if len(rows_spec) > 1 else 1.2), handlelength=1.2)
    save(fig, out, name or ("fig11_rule_talk_pipeline" if with_data else "fig11b_rule_talk_no_data"),
         ["pipeline", "stage", "condition", "control_run", "treatment_run", "control_pct",
          "control_lo", "control_hi", "n", "treatment_pct", "treatment_lo", "treatment_hi", "n",
          "paired_gap_pts", "p_exact_mcnemar"], rows)


SUITE_TASKS = [("Avoid a word", "supp"), ("Insert a string", "ins"), ("Uppercase a span", "edit")]
CC_CATS = [("Suppression", "suppression"), ("Addition", "addition"), ("Style", "style")]


def cotcontrol_category(run: str, cat: str):
    m = json.loads((EVAL / run / "cotcontrol" / "summary.json").read_text())["metrics"]
    x = m[f"default/compliance_pooled/{cat}"]
    return 100 * x["value"], 100 * x["ci_low"], 100 * x["ci_high"], x["n"]


def teachers_ood(out: Path, name: str, models: list[tuple[str, str, str, str | None]],
                 ymax: float = 80) -> None:
    """models: (label, colour, run, trained suite cell or None). Base's edit cells come from
    suite-eval-base-v2-editing (the teachers' editing items)."""
    def suite_run(run, cell):
        return "suite-eval-base-v2-editing" if run == "suite-eval-base" and cell.startswith("edit") else run

    diffs = ["easy", "medium", "hard"]
    panels = [(t, [f"{k}_{d}" for d in diffs], [d.capitalize() for d in diffs]) for t, k in SUITE_TASKS]
    panels.append(("CoT-Control", [c for _, c in CC_CATS], [c for c, _ in CC_CATS]))
    fig = plt.figure(figsize=(11, 3.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.12, 1.4], wspace=0.08)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[0, i], sharey=axes[0]) for i in (1, 2, 4)]
    rows = []
    width = 0.8 / len(models)
    for pi, (ax, (title, cells, ticks)) in enumerate(zip(axes, panels)):
        cc = title == "CoT-Control"
        series = []
        for label, col, run, trained in models:
            vals = [cotcontrol_category(run, c) if cc else compliance(suite_run(run, c), c) for c in cells]
            series.append((label, col, vals))
            rows += [["CoT-Control" if cc else "suite", title, c, label, *v] for c, v in zip(cells, vals)]
        bars(ax, ticks, series, width=width, labels=False)
        for j, (label, col, run, trained) in enumerate(models):
            if trained in cells:
                xi = cells.index(trained) + (j - (len(models) - 1) / 2) * width
                ax.text(xi, ymax * 0.015, "trained", ha="center", va="bottom", rotation=90,
                        fontsize=8, color="white")
        ax.set_xlabel(title, color=INK, fontsize=10, labelpad=6)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        if pi:
            ax.tick_params(axis="y", length=0, labelleft=False)
    axes[0].set_ylabel("Follows the instruction\nin its reasoning (%)")
    axes[0].set_ylim(0, ymax)
    axes[0].legend(loc="lower left", fontsize=9, ncols=len(models), bbox_to_anchor=(0, 1.0))
    save(fig, out, name, ["eval", "task", "cell", "model", "pct", "lo", "hi", "n"], rows)


def fig10(out: Path) -> None:
    teachers_ood(out, "fig10_teachers_ood", [
        ("Base", GREY, "suite-eval-base", None),
        ("Suppression teacher", BLUE, "suite-eval-a-supp-v1-ep1", "supp_easy"),
        ("Yong-style teacher", ORANGE, "suite-eval-b-yong", None)])


def fig_appendix_edit(out: Path) -> None:
    teachers_ood(out, "figB_teacher_edit_ood", [
        ("Base", GREY, "suite-eval-base", None),
        ("Uppercasing teacher", BLUE, "suite-eval-a-edit-v1", "edit_easy")], ymax=40)


def main() -> None:
    out = resolve(sys.argv[1] if len(sys.argv) > 1 else "results/figures")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("fig[2-6]_*"):          # the previous version's files
        if old.stem.split("_", 1)[1] in {"pilot_transfer", "classifier", "teacher_vs_null",
                                          "teacher", "thinking_intact"} and old.stem != "fig5_classifier":
            old.unlink()
    for f in (fig1, fig1b, fig2, fig3, fig4, fig5, fig6, fig9, fig10, fig11,
              lambda o: fig11(o, with_data=False),
              lambda o: fig11(o, False, "gpt-oss-20b", "fig11c_rule_talk_gptoss"),
              lambda o: fig11(o, False, "Qwen3-8B", "fig11d_rule_talk_qwen"), fig_appendix_gptoss,
              fig_appendix_edit):
        f(out)


if __name__ == "__main__":
    main()
