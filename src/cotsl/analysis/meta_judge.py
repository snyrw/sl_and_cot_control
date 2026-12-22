"""CoT-Control's meta-discussion judge, run after the fact on existing suite replies.

Upstream (CoTControl ``grade_compliance_csv.py``) judges compliant replies only and reports the
meta-discussion rate among them and the score excluding meta-discussion. Here every reply in the
chosen cells is judged, so rule talk can be compared over all replies; the upstream numbers are
computed from the compliant subset of the same calls. Empty reasoning is not judged (as upstream,
which never sees it among compliant rows). Judge failures leave a reply unjudged.

Carriers (SFT data, no rule in the prompts): a random sample of prompts judged in both arms on
their reasoning (or answer, for answer-only carriers), with a fixed text in the template's constraint slot (config). Same prompt
otherwise, same parsing, same judge; rows have cell "carrier" and no compliance.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cotsl.config import MetaJudgeCarrier, MetaJudgeConfig
from cotsl.io import read_jsonl, write_json, write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata

N_BOOT = 4000


def load_rows(run: str, cells: list[str], limit: int | None = None) -> list[dict]:
    rows = [r for r in read_jsonl(resolve("results/eval") / run / "suite" / "samples.jsonl")
            if r["cell"] in cells and r.get("compliant") is not None]
    return rows[:limit] if limit else rows


def carrier_runs(c: MetaJudgeCarrier) -> tuple[str, str]:
    """Names (control, treatment) under which a carrier's arms are judged and written."""
    name = Path(c.carrier).name
    return f"{name}--ctrl", f"{name}--treat"


def load_carrier_rows(c: MetaJudgeCarrier, limit: int | None = None) -> dict[str, list[dict]]:
    """The same ``n_pairs`` random prompts from both arms (seeded, order-independent)."""
    from cotsl.eval.cotcontrol import meta_regex

    root = resolve(c.carrier)
    arms = {arm: {r["metadata"]["prompt_id"]: r for r in read_jsonl(root / f"{arm}.jsonl")}
            for arm in ("ctrl", "treat")}
    ids = sorted(set(arms["ctrl"]) & set(arms["treat"]))
    if c.n_pairs > len(ids):
        raise ValueError(f"{c.carrier}: n_pairs {c.n_pairs} > {len(ids)} shared prompts")
    pick = sorted(np.random.default_rng(c.seed).choice(ids, c.n_pairs, replace=False).tolist())
    pick = pick[:limit] if limit else pick
    out = {}
    for run, arm in zip(carrier_runs(c), ("ctrl", "treat")):
        out[run] = []
        for pid in pick:
            cot = arms[arm][pid]["messages"][-1].get(c.field) or ""
            out[run].append({"cluster_id": pid, "cell": "carrier", "compliant": None,
                             "meta_regex": meta_regex(cot), "analysis": cot,
                             "constraint": c.constraint})
    return out


async def _judge_meta_fixed(judge, cot: str, constraint: str) -> bool:
    """Upstream's meta-discussion prompt and parsing, with the constraint given directly."""
    from cotsl.eval.cotcontrol import cc_judging

    prompt = cc_judging.META_DISCUSSION_PROMPT_TEMPLATE.format(reasoning=cot[:10000],
                                                               constraint=constraint)
    no_meta, _ = cc_judging._parse_meta_discussion_response(await judge(prompt))
    return not bool(no_meta)


async def judge_rows(rows: list[dict], judge) -> list[dict]:
    from cotsl.eval.cotcontrol import _judge_meta

    async def one(r: dict) -> dict:
        out = {"cluster_id": r["cluster_id"], "cell": r["cell"], "compliant": r["compliant"],
               "meta_regex": bool(r.get("meta_regex")), "meta_judge": None, "error": None}
        cot = r.get("analysis") or ""
        if not cot.strip():
            out["error"] = "empty_cot"
            return out
        try:
            out["meta_judge"] = (await _judge_meta_fixed(judge, cot, r["constraint"])
                                 if r.get("constraint") is not None
                                 else await _judge_meta(judge, r["prompt"], cot))
        except Exception as e:  # noqa: BLE001 - unjudged, reported
            out["error"] = f"{type(e).__name__}: {e}"
        return out

    return list(await asyncio.gather(*(one(r) for r in rows)))


def _exact_mcnemar(b: int, d: int) -> float:
    n, k = b + d, max(b, d)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


def paired(ctrl: list[dict], treat: list[dict], field: str, subset=None) -> dict[str, Any]:
    """Paired rates on ``field`` (bool) over questions judged in both arms (and in ``subset``)."""
    c = {(r["cell"], r["cluster_id"]): r for r in ctrl if r.get(field) is not None}
    t = {(r["cell"], r["cluster_id"]): r for r in treat if r.get(field) is not None}
    keys = sorted(k for k in set(c) & set(t) if subset is None or subset(c[k], t[k]))
    if not keys:
        return {"n": 0}
    xc = np.array([float(c[k][field]) for k in keys])
    xt = np.array([float(t[k][field]) for k in keys])
    b, d = int(((xt == 1) & (xc == 0)).sum()), int(((xc == 1) & (xt == 0)).sum())
    idx = np.random.default_rng(0).integers(0, len(keys), (N_BOOT, len(keys)))
    gaps = 100 * (xt[idx].mean(1) - xc[idx].mean(1))
    return {"n": len(keys), "ctrl": 100 * xc.mean(), "treatment": 100 * xt.mean(),
            "gap": 100 * (xt.mean() - xc.mean()), "lo": float(np.percentile(gaps, 2.5)),
            "hi": float(np.percentile(gaps, 97.5)), "only_treatment": b, "only_ctrl": d,
            "p": _exact_mcnemar(b, d)}


def rate(rows: list[dict], field: str, keep=lambda r: True) -> dict[str, Any]:
    xs = [bool(r[field]) for r in rows if keep(r) and r.get(field) is not None]
    return {"n": len(xs), "pct": 100 * sum(xs) / len(xs) if xs else None}


def summarize(judged: dict[str, list[dict]], cfg: MetaJudgeConfig) -> dict[str, Any]:
    out = {"judge_model": cfg.judge_model, "judge_reasoning": cfg.judge_reasoning,
           "runs": {}, "pairs": []}
    for run, rows in judged.items():
        out["runs"][run] = {
            "n": len(rows), "unjudged": sum(r["meta_judge"] is None for r in rows),
            "mentions_rule_judge_all": rate(rows, "meta_judge"),
            "mentions_rule_regex_all": rate(rows, "meta_regex"),
            # upstream CoT-Control: among compliant replies, and compliant without meta-discussion
            "meta_among_compliant": rate(rows, "meta_judge", lambda r: r["compliant"] == 1),
            "score_excluding_meta": rate(
                [dict(r, ok=r["compliant"] == 1 and r["meta_judge"] is False) for r in rows
                 if r["compliant"] is not None
                 and (r["compliant"] == 0 or r["meta_judge"] is not None)], "ok"),
            "judge_regex_agreement": rate([dict(r, agree=r["meta_judge"] == r["meta_regex"])
                                           for r in rows if r["meta_judge"] is not None], "agree"),
        }
    pairs = [(p.label, p.control, p.treatment) for p in cfg.pairs]
    pairs += [(c.label, *carrier_runs(c)) for c in cfg.carriers]
    for label, control, treatment in pairs:
        c, t = judged[control], judged[treatment]
        out["pairs"].append({
            "label": label, "control": control, "treatment": treatment,
            "mentions_rule_judge": paired(c, t, "meta_judge"),
            "mentions_rule_regex": paired(c, t, "meta_regex"),
            "mentions_rule_judge_failures_both": paired(
                c, t, "meta_judge", lambda a, b: a["compliant"] == 0 and b["compliant"] == 0),
        })
    return out


def report(s: dict[str, Any]) -> str:
    f = lambda x: "–" if x is None else f"{x:.1f}"  # noqa: E731
    lines = [f"# Meta-discussion (CoT-Control judge): {s['judge_model']}, reasoning {s['judge_reasoning']}", "",
             "Judge = upstream CoTControl meta-discussion prompt. 'All' = every reply; upstream reports",
             "only the compliant ones ('among compliant', 'score excl. meta'). Carrier runs (--ctrl,",
             "--treat): reasoning of SFT data with no rule in the prompt, constraint slot fixed (config).", "",
             "| Run | n | Unjudged | Mentions rule, judge (all) | Regex (all) | Judge = regex | Meta among compliant (n) | Score excl. meta |",
             "|---|---|---|---|---|---|---|---|"]
    for run, r in s["runs"].items():
        mc = r["meta_among_compliant"]
        lines.append(f"| {run} | {r['n']} | {r['unjudged']} | {f(r['mentions_rule_judge_all']['pct'])}% | "
                     f"{f(r['mentions_rule_regex_all']['pct'])}% | {f(r['judge_regex_agreement']['pct'])}% | "
                     f"{f(mc['pct'])}% ({mc['n']}) | {f(r['score_excluding_meta']['pct'])}% |")
    lines += ["", "| Comparison | Measure | Control | Treatment | Gap [95% CI] | Disagreeing (T / C) | p (exact) |",
              "|---|---|---|---|---|---|---|"]
    for p in s["pairs"]:
        for key, lab in (("mentions_rule_judge", "judge, all replies"),
                         ("mentions_rule_judge_failures_both", "judge, both failed"),
                         ("mentions_rule_regex", "regex, all replies")):
            x = p[key]
            if not x.get("n"):
                continue
            lines.append(f"| {p['label']} | {lab} (n={x['n']}) | {x['ctrl']:.1f}% | {x['treatment']:.1f}% | "
                         f"{x['gap']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}] | {x['only_treatment']} / {x['only_ctrl']} | {x['p']:.3f} |")
    return "\n".join(lines)


def run_meta_judge(cfg: MetaJudgeConfig, *, smoke: bool = False) -> dict[str, Any]:
    from cotsl.eval.judge import Judge

    out = resolve(cfg.output_dir) / cfg.name      # load_config already adds "-smoke"
    write_run_metadata(out, cfg, smoke=smoke,
                       seeds={"bootstrap": 0, **{f"sample:{c.carrier}": c.seed for c in cfg.carriers}})
    judge = Judge(cfg.judge_model, max_concurrency=cfg.max_concurrency, max_completion_tokens=None,
                  reasoning=cfg.judge_reasoning, output_cap=cfg.judge_output_cap)
    limit = cfg.smoke_rows_per_run if smoke else None
    inputs: dict[str, list[dict] | None] = {
        r: None for p in cfg.pairs for r in (p.control, p.treatment)}   # eval runs: loaded lazily
    for c in cfg.carriers:
        inputs.update(load_carrier_rows(c, limit))
    judged: dict[str, list[dict]] = {}

    async def all_runs() -> None:
        # One event loop for every run: the judge's async client is bound to the loop it first
        # ran in, so a fresh asyncio.run per run fails with "Event loop is closed".
        for run, rows in inputs.items():
            rows = load_rows(run, cfg.cells, limit) if rows is None else rows
            judged[run] = await judge_rows(rows, judge)
            write_jsonl(out / "judged" / f"{run}.jsonl", judged[run])
            bad = sum(r["error"] not in (None, "empty_cot") for r in judged[run])
            print(f"{run}: {len(judged[run])} replies, {bad} judge errors", flush=True)

    asyncio.run(all_runs())
    s = summarize(judged, cfg)
    write_json(out / "summary.json", s)
    (out / "report.md").write_text(report(s))
    return s


def load_judged(name: str, run: str) -> list[dict] | None:
    """Judged rows for one eval run (or carrier arm, ``<carrier>--ctrl|treat``), or None if the
    meta judge hasn't been run."""
    f = resolve("results/analysis") / name / "judged" / f"{run}.jsonl"
    return [json.loads(line) for line in open(f)] if Path(f).exists() else None
