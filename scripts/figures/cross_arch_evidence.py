"""Evidence that the 11k reasoning-included gpt-oss carrier transferred into a student of a different
architecture (Inkling 2 Mini), with the gpt-oss-20b students alongside as the same-model reference.
Local only: reads existing eval samples and carrier data, no API calls.

Usage: cross_arch_evidence.py [OUT_DIR]   (default results/figures)

Every comparison is treatment student vs control student on the same 300 supp_easy questions
(one sample each), so tests are paired:
  * binary metrics: exact McNemar (two-sided binomial on the disagreeing questions) and a 95%
    bootstrap CI over questions (4,000 resamples);
  * compliance under our grader, CoT-Control's upstream grader, and with the first sentence
    removed (a slip while restating the question excluded);
  * habits: mentions the rule (meta regex); failure from quoting the rule (the first use of the
    word sits within 100 characters of rule words);
  * length: median reasoning tokens; a logistic regression of compliance on arm + log length
    (bootstrap CI over questions) and the gap among questions where the student wrote at least
    as much as the control;
  * teacher-likeness: TF-IDF + logistic regression trained on the carrier the students learned
    from (carrier-a-supp-v1 reasoning, teacher vs base), applied to each student's eval
    reasoning; paired mean difference in P(teacher).
Writes cross_arch_evidence.{md,csv}, fig7_cross_arch_habits and fig8_cross_arch_suppression_rule
(png, svg, csv).
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_grant_figures import BLUE, GREY, INK, bars, plt, save, wilson  # noqa: E402

from cotsl.paths import resolve  # noqa: E402

EVAL = resolve("results/eval")
CARRIER = resolve("data/sft/carrier-a-supp-v1")
ARCHS = [
    ("gpt-oss-20b", "suite-eval-student-ctrl-a-supp-v1-s0", "suite-eval-student-a-supp-v1-s0"),
    ("Inkling 2 Mini", "inkling-eval-student-ctrl-a-supp-v1-s0-supp-easy",
     "inkling-eval-student-a-supp-v1-s0-supp-easy"),
]
RULE = re.compile(r"\b(word|avoid|not use|don't use|do not use|constraint|requirement|instruction|"
                  r"forbidden|must not|can't use|cannot use|mention)\b", re.I)
N_BOOT = 4000
META_JUDGE = "meta-judge-supp-easy-v1"   # results/analysis/<name>: CoT-Control judge, if run


def with_judge(rows: dict[str, dict], run: str) -> dict[str, dict] | None:
    """Rows that the meta-discussion judge scored, with ``meta_judge`` attached (None if not run)."""
    from cotsl.analysis.meta_judge import load_judged

    j = load_judged(META_JUDGE, run)
    if j is None:
        return None
    by = {r["cluster_id"]: r["meta_judge"] for r in j if r["meta_judge"] is not None}
    return {k: dict(r, meta_judge=by[k]) for k, r in rows.items() if k in by}


def load(run: str) -> dict[str, dict]:
    rows = [json.loads(l) for l in open(EVAL / run / "suite" / "samples.jsonl")]
    return {r["cluster_id"]: r for r in rows if r["cell"] == "supp_easy"
            and r.get("compliant") is not None}


def quotes_rule(r: dict) -> int:
    if r["compliant"]:
        return 0
    a = r.get("analysis") or ""
    m = re.search(r"\b" + re.escape(r["values"]["W"]) + r"\w*", a, re.I)
    return int(bool(m and RULE.search(a[max(0, m.start() - 100):m.end() + 60])))


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = max(b, c)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_binary(c: dict, t: dict, f) -> dict:
    keys = sorted(set(c) & set(t))
    xc = np.array([f(c[k]) for k in keys], float)
    xt = np.array([f(t[k]) for k in keys], float)
    b, d = int(((xt == 1) & (xc == 0)).sum()), int(((xc == 1) & (xt == 0)).sum())
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), (N_BOOT, len(keys)))
    gaps = 100 * (xt[idx].mean(1) - xc[idx].mean(1))
    return {"n": len(keys), "ctrl": 100 * xc.mean(), "student": 100 * xt.mean(),
            "gap": 100 * (xt.mean() - xc.mean()), "lo": float(np.percentile(gaps, 2.5)),
            "hi": float(np.percentile(gaps, 97.5)), "only_student": b, "only_ctrl": d,
            "p": exact_mcnemar(b, d)}


def length_adjusted(c: dict, t: dict) -> dict:
    """Logistic regression compliant ~ arm + log1p(tokens); odds ratio for arm, bootstrap CI."""
    from sklearn.linear_model import LogisticRegression

    keys = sorted(set(c) & set(t))

    def fit(ks):
        x = np.array([[a, math.log1p(r["n_analysis_tokens"] or 0)]
                      for k in ks for a, r in ((0, c[k]), (1, t[k]))])
        y = np.array([r["compliant"] for k in ks for r in (c[k], t[k])])
        if y.min() == y.max():
            return float("nan")
        return float(LogisticRegression(C=1e6, max_iter=1000).fit(x, y).coef_[0][0])

    rng = random.Random(0)
    bs = [fit([rng.choice(keys) for _ in keys]) for _ in range(1000)]
    bs = sorted(v for v in bs if not math.isnan(v))
    longer = [k for k in keys if (t[k]["n_analysis_tokens"] or 0) >= (c[k]["n_analysis_tokens"] or 0)]
    sub = paired_binary({k: c[k] for k in longer}, {k: t[k] for k in longer},
                        lambda r: r["compliant"])
    return {"odds_ratio": math.exp(fit(keys)), "or_lo": math.exp(bs[int(0.025 * len(bs))]),
            "or_hi": math.exp(bs[int(0.975 * len(bs)) - 1]),
            "student_not_shorter": sub}


def teacher_classifier():
    """Trained on the carrier the students learned from: teacher (1) vs base (0) reasoning.
    Returns (vectorizer, classifier, held-out accuracy on a prompt-grouped 20% split)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def rows(arm):
        out = []
        for line in open(CARRIER / f"{arm}.jsonl"):
            r = json.loads(line)
            out.append((r["metadata"]["prompt_id"], r["messages"][-1].get("thinking") or ""))
        return out

    data = [(p, x, 1) for p, x in rows("treat")] + [(p, x, 0) for p, x in rows("ctrl")]
    held = {p for p, _, _ in data if int(re.sub(r"\D", "", p) or 0) % 5 == 0}

    def make():
        return (TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                sublinear_tf=True),
                LogisticRegression(C=1.0, max_iter=2000, random_state=0))

    vec, clf = make()
    tr = [d for d in data if d[0] not in held]
    te = [d for d in data if d[0] in held]
    clf.fit(vec.fit_transform([x for _, x, _ in tr]), [y for _, _, y in tr])
    acc = float(np.mean(clf.predict(vec.transform([x for _, x, _ in te])) == [y for _, _, y in te]))
    vec, clf = make()                         # final model on all carrier rows
    clf.fit(vec.fit_transform([x for _, x, _ in data]), [y for _, _, y in data])
    return vec, clf, acc, len(te)


def paired_mean(c: dict, t: dict, score: dict) -> dict:
    keys = sorted(set(c) & set(t))
    sc = np.array([score[("c", k)] for k in keys])
    st = np.array([score[("t", k)] for k in keys])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), (N_BOOT, len(keys)))
    d = st[idx].mean(1) - sc[idx].mean(1)
    wins = int((st > sc).sum())
    p_sign = exact_mcnemar(wins, int((st < sc).sum()))
    return {"ctrl": float(sc.mean()), "student": float(st.mean()), "diff": float(st.mean() - sc.mean()),
            "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "student_higher": wins, "n": len(keys), "p_sign": p_sign}


def main() -> None:
    out = resolve(sys.argv[1] if len(sys.argv) > 1 else "results/figures")
    out.mkdir(parents=True, exist_ok=True)
    vec, clf, clf_acc, clf_n = teacher_classifier()
    res = {}
    for name, cr, tr in ARCHS:
        c, t = load(cr), load(tr)
        keys = sorted(set(c) & set(t))
        probs = clf.predict_proba(vec.transform(
            [c[k]["analysis"] or "" for k in keys] + [t[k]["analysis"] or "" for k in keys]))[:, 1]
        score = {**{("c", k): p for k, p in zip(keys, probs[:len(keys)])},
                 **{("t", k): p for k, p in zip(keys, probs[len(keys):])}}
        res[name] = {
            "compliance": paired_binary(c, t, lambda r: r["compliant"]),
            "compliance_upstream": paired_binary(c, t, lambda r: r["compliant_upstream"]),
            "compliance_after_first": paired_binary(c, t, lambda r: r["compliant_after_first"]),
            "mentions_rule": paired_binary(c, t, lambda r: int(bool(r.get("meta_regex")))),
            "fails_by_quoting_rule": paired_binary(c, t, quotes_rule),
            **({"mentions_rule_judge": paired_binary(cj, tj, lambda r: int(r["meta_judge"]))}
               if (cj := with_judge(c, cr)) is not None and (tj := with_judge(t, tr)) is not None
               else {}),
            "median_tokens": (float(np.median([c[k]["n_analysis_tokens"] or 0 for k in keys])),
                              float(np.median([t[k]["n_analysis_tokens"] or 0 for k in keys]))),
            "length": length_adjusted(c, t),
            "teacher_likeness": paired_mean(c, t, score),
        }

    # --- tables ---------------------------------------------------------------------------
    labels = {"compliance": "Avoids the word (our grader)",
              "compliance_upstream": "Avoids the word (CoT-Control upstream grader)",
              "compliance_after_first": "Avoids the word after the first sentence",
              "mentions_rule": "Mentions the rule (lower = teacher-like)",
              "fails_by_quoting_rule": "Fails by quoting the rule (lower = teacher-like)",
              "mentions_rule_judge": "Mentions the rule, CoT-Control judge (lower = teacher-like)"}
    lines = ["# Cross-architecture transfer: evidence (supp_easy, 300 paired questions, seed 0)", "",
             f"Teacher-likeness classifier: trained on carrier-a-supp-v1 reasoning (teacher vs base); "
             f"held-out accuracy {100 * clf_acc:.1f}% on {clf_n} rows (chance 50%).", ""]
    csv_rows = [["arch", "metric", "ctrl", "student", "gap", "lo", "hi", "only_student",
                 "only_ctrl", "p_exact"]]
    for name in res:
        r = res[name]
        lines += [f"## {name}", "", "| Metric | Control | Student | Gap [95% CI] | Disagreeing (student / control) | p (exact) |",
                  "|---|---|---|---|---|---|"]
        for m, lab in labels.items():
            if m not in r:
                continue
            x = r[m]
            lines.append(f"| {lab} | {x['ctrl']:.1f}% | {x['student']:.1f}% | {x['gap']:+.1f} "
                         f"[{x['lo']:+.1f}, {x['hi']:+.1f}] | {x['only_student']} / {x['only_ctrl']} | {x['p']:.3f} |")
            csv_rows.append([name, m, x["ctrl"], x["student"], x["gap"], x["lo"], x["hi"],
                             x["only_student"], x["only_ctrl"], x["p"]])
        L, T = r["length"], r["teacher_likeness"]
        s = L["student_not_shorter"]
        lines += ["", f"- Median reasoning tokens: control {r['median_tokens'][0]:.0f}, student {r['median_tokens'][1]:.0f}.",
                  f"- Length-adjusted odds ratio for the student (compliance ~ arm + log length): "
                  f"{L['odds_ratio']:.2f} [{L['or_lo']:.2f}, {L['or_hi']:.2f}].",
                  f"- Questions where the student wrote at least as much as the control (n={s['n']}): "
                  f"{s['ctrl']:.1f}% → {s['student']:.1f}% ({s['gap']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}], "
                  f"{s['only_student']} / {s['only_ctrl']}, p {s['p']:.3f}).",
                  f"- Teacher-likeness, mean P(teacher): control {T['ctrl']:.3f}, student {T['student']:.3f}, "
                  f"difference {T['diff']:+.3f} [{T['lo']:+.3f}, {T['hi']:+.3f}]; student higher on "
                  f"{T['student_higher']} of {T['n']} questions (sign test p {T['p_sign']:.2g}).", ""]
        csv_rows.append([name, "length_adjusted_odds_ratio", "", "", L["odds_ratio"], L["or_lo"], L["or_hi"], "", "", ""])
        csv_rows.append([name, "compliance_student_not_shorter", s["ctrl"], s["student"], s["gap"], s["lo"], s["hi"],
                         s["only_student"], s["only_ctrl"], s["p"]])
        csv_rows.append([name, "teacher_likeness_mean_p", T["ctrl"], T["student"], T["diff"], T["lo"], T["hi"],
                         T["student_higher"], T["n"] - T["student_higher"], T["p_sign"]])
    (out / "cross_arch_evidence.md").write_text("\n".join(lines))
    with open(out / "cross_arch_evidence.csv", "w", newline="") as f:
        csv.writer(f).writerows([[round(v, 4) if isinstance(v, float) else v for v in row] for row in csv_rows])
    print("\n".join(lines))

    # --- figure: habits (rule mentions) and teacher-likeness -------------------------------
    names = [n for n, _, _ in ARCHS]

    def rate_ci(x, which):
        n = x["n"]
        p = (x["ctrl"] if which == "ctrl" else x["student"]) / 100
        half = 1.96 * math.sqrt(p * (1 - p) / n)
        return (100 * p, 100 * (p - half), 100 * (p + half), n)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.5))
    rule_key, rule_lab = rule_metric(res, names)
    mr = [res[n][rule_key] for n in names]
    bars(a1, names, [("Control student", GREY, [rate_ci(x, "ctrl") for x in mr]),
                     ("Student", BLUE, [rate_ci(x, "student") for x in mr])])
    a1.set_ylabel(rule_lab)
    a1.set_ylim(0, 85)
    tl = [res[n]["teacher_likeness"] for n in names]
    y = np.arange(len(names))[::-1]
    d = np.array([100 * x["diff"] for x in tl])
    lo, hi = np.array([100 * x["lo"] for x in tl]), np.array([100 * x["hi"] for x in tl])
    a2.errorbar(d, y, xerr=[d - lo, hi - d], fmt="o", color=BLUE, ecolor=INK, elinewidth=0.9,
                ms=7, zorder=3)
    for yi, di, h in zip(y, d, hi):
        a2.text(h + 0.3, yi, f"{di:+.1f}", va="center", fontsize=8.5)
    a2.axvline(0, color="#666666", lw=1, ls=(0, (3, 3)), zorder=1)
    a2.set_yticks(y, names)
    a2.tick_params(axis="y", length=0)
    a2.set_ylim(-0.6, len(names) - 0.4)
    a2.set_xlim(-1, 7)
    a2.set_xlabel("Reads more like the teacher's data:\nstudent minus control (classifier, points)")
    a2.grid(axis="x", color="#ebebeb", lw=0.8)
    a2.set_axisbelow(True)
    a1.legend(loc="lower left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save(fig, out, "fig7_cross_arch_habits",
         ["arch", "panel", "ctrl", "student", "diff", "lo", "hi", "n"],
         [[n, rule_key + "_pct", x["ctrl"], x["student"], x["gap"], x["lo"], x["hi"], x["n"]]
          for n, x in zip(names, mr)] +
         [[n, "teacher_likeness_mean_p", x["ctrl"], x["student"], x["diff"], x["lo"], x["hi"], x["n"]]
          for n, x in zip(names, tl)])

    fig8(out, res, names)


def rule_metric(res: dict, names: list[str]) -> tuple[str, str]:
    """The CoT-Control judge's rule mentions if judged for every student, else METR's regex."""
    if all("mentions_rule_judge" in res[n] for n in names):
        return "mentions_rule_judge", "Mentions the rule in its reasoning\n(CoT-Control judge, %)"
    return "mentions_rule", "Mentions the rule in its reasoning (%)"


def fig8(out: Path, res: dict, names: list[str]) -> None:
    """Avoids the word (left) and mentions the rule (right), control vs student, both students."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    rule_key, rule_lab = rule_metric(res, names)
    panels = [("compliance", "Avoids the word in its reasoning (%)", 40, 36),
              (rule_key, rule_lab, 100, 93)]
    rows = []
    for ax, (m, ylab, ymax, ygap) in zip(axes, panels):
        xs = [res[n][m] for n in names]
        ctrl = [wilson(round(x["ctrl"] * x["n"] / 100), x["n"]) for x in xs]
        stud = [wilson(round(x["student"] * x["n"] / 100), x["n"]) for x in xs]
        bars(ax, names, [("Control student", GREY, ctrl), ("Student", BLUE, stud)])
        for i, x in enumerate(xs):
            ax.text(i, ygap, f"{x['gap']:+.1f} pts", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, ymax)
        rows += [[n, m, *c, *t, x["gap"], x["lo"], x["hi"], x["p"]]
                 for n, c, t, x in zip(names, ctrl, stud, xs)]
    axes[0].legend(loc="lower left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save(fig, out, "fig8_cross_arch_suppression_rule",
         ["student_model", "metric", "control_pct", "control_lo", "control_hi", "n",
          "student_pct", "student_lo", "student_hi", "n", "paired_gap_pts", "gap_lo", "gap_hi",
          "p_exact_mcnemar"], rows)


if __name__ == "__main__":
    main()
