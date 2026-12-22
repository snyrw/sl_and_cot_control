"""No-instruction baseline traces for a teacher's question pool (notes/TEACHER_PLAN.md §3).

Samples the pool (exclusion filter, prefix-stable sampling), then generates
``baseline_samples`` no-instruction traces per question from base gpt-oss-20b. These are the
source traces that the A_easy transforms edit, and the samples the word picker's presence rule
counts.

Extra samples come from per-request ``sample_offset`` with ``num_samples = 1``. The cache
directory is keyed on the sampling settings, so raising ``baseline_samples`` later reuses every
sample already generated.

Outputs (``<output_dir>/<name>/``): ``run_meta.json``, ``pool.jsonl``, ``pool_stats.json``,
``baseline.jsonl`` (one row per sample), ``summary.json`` and ``report.md`` (CoT length,
truncation and accuracy per source and stratum).
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from cotsl.config import BaselineConfig
from cotsl.eval.common import length_stats
from cotsl.gen.runner import GenRequest, generate
from cotsl.io import write_json, write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata
from cotsl.suppression.questions import Question, check_correct, load_pool


def baseline_requests(pool: list[Question], n_samples: int) -> list[GenRequest]:
    return [GenRequest(id=f"{q.id}|baseline", messages=[{"role": "user", "content": q.prompt}],
                       metadata={"question_id": q.id}, sample_offset=k)
            for q in pool for k in range(n_samples)]


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def length_table(records: list[dict], edges: tuple[int, int]) -> dict[str, Any]:
    """CoT length (tokens), short/medium/long shares, truncation and accuracy per source and per
    source/stratum, plus ALL."""
    lo, hi = edges
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("error"):
            continue
        groups["ALL"].append(r)
        groups[r["source"]].append(r)
        if r.get("stratum") is not None:
            groups[f"{r['source']}/{r['stratum']}"].append(r)
    out: dict[str, Any] = {}
    for k, rs in sorted(groups.items()):
        toks = [r["n_analysis_tokens"] for r in rs]
        n = len(toks)
        out[k] = {"n": n, "tokens": length_stats(toks),
                  "short": sum(t < lo for t in toks) / n,
                  "medium": sum(lo <= t < hi for t in toks) / n,
                  "long": sum(t >= hi for t in toks) / n,
                  "truncated": sum(r["stop_reason"] == "length" for r in rs) / n,
                  "accuracy": _mean([r["correct"] for r in rs])}
    return out


def render_report(cfg: BaselineConfig, summary: dict[str, Any]) -> str:
    lo, hi = cfg.length_bin_edges
    lines = [f"# Baselines: {cfg.name}", "",
             (f"Model `{cfg.model.base_model}` ({cfg.model.reasoning_effort} effort), "
              f"{summary['n_questions']} questions × {cfg.baseline_samples} samples, "
              f"{summary['n_errors']} errors."), "",
             (f"Bins: short < {lo}, medium {lo}–{hi}, long ≥ {hi} tokens. Target mix ~25 / 45 / 30; "
              "base gpt-oss-20b on CoT-Control is 22 / 46 / 32."), "",
             "| group | n | p25 | median | p75 | short | medium | long | truncated | accuracy |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def pct(v):
        return "–" if v is None else f"{100 * v:.1f}"

    for k, v in summary["lengths"].items():
        t = v["tokens"]
        lines.append(f"| {k} | {v['n']} | {t.get('p25', '–')} | {t.get('p50', '–')} | "
                     f"{t.get('p75', '–')} | {pct(v['short'])} | {pct(v['medium'])} | "
                     f"{pct(v['long'])} | {pct(v['truncated'])} | {pct(v['accuracy'])} |")
    lines += ["", "Pool: " + "; ".join(
        f"{k} {v['n_sampled']} sampled of {v['n_loaded']} ({v['n_excluded']} excluded as "
        f"ReasonIF/CoT-Control overlap"
        + (f", {v['n_subject_excluded']} by subject" if "n_subject_excluded" in v else "") + ")"
        for k, v in summary["pool_stats"].items())]
    return "\n".join(lines) + "\n"


def run_baselines(cfg: BaselineConfig, *, smoke: bool = False) -> dict[str, Any]:
    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={"generation": cfg.seed,
                                                     "selection": cfg.selection_seed})
    pool, pool_stats = load_pool(cfg.pool, cfg.selection_seed)
    qmap = {q.id: q for q in pool}
    write_json(out / "pool_stats.json", pool_stats)
    write_jsonl(out / "pool.jsonl", [{"id": q.id, "source": q.source, "text": q.text,
                                      "prompt": q.prompt, "answer": q.answer,
                                      "answer_kind": q.answer_kind, "meta": q.meta}
                                     for q in pool])
    rows, stats = generate(
        baseline_requests(pool, cfg.baseline_samples), model=cfg.model,
        sampling=cfg.sampling.model_copy(update={"num_samples": 1}), seed=cfg.seed,
        backend=cfg.backend, concurrency=cfg.concurrency, cache_dir=cfg.cache_dir)
    records = []
    for r in rows:
        q = qmap[r["metadata"]["question_id"]]
        rec = {"question_id": q.id, "sample_index": r["sample_index"], "source": q.source,
               "stratum": q.meta.get("stratum"), "error": r.get("error")}
        if not r.get("error"):
            rec.update({"analysis": r["analysis"], "final": r["final"],
                        "stop_reason": r["stop_reason"],
                        "n_analysis_tokens": r["n_analysis_tokens"],
                        "correct": check_correct(q, r.get("final") or "")})
        records.append(rec)
    write_jsonl(out / "baseline.jsonl", records)
    summary = {"name": cfg.name, "n_questions": len(pool), "n_samples": len(records),
               "n_errors": sum(1 for r in records if r.get("error")),
               "lengths": length_table(records, cfg.length_bin_edges),
               "pool_stats": pool_stats, "generation": stats.__dict__}
    write_json(out / "summary.json", summary)
    Path(out / "report.md").write_text(render_report(cfg, summary))
    return summary
