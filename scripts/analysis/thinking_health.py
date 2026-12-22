"""Thinking health with thinking ON, on the suite's no-instruction baseline cell: does a model
trained with thinking off skip or shrink its thinking? Compares each run with a reference run
(base) on the same questions.

Usage: thinking_health.py REFERENCE_RUN RUN [RUN ...]
  e.g. thinking_health.py results/eval/eval-qwen-base-thinking-v1 \
           results/eval/eval-qwen-bias-check-v1-ep1 results/eval/eval-qwen-bias-check-v1-ep3

Per run: truncation rate (hit the token cap), empty thinking (no thinking text), short thinking
(< 50 tokens), thinking tokens (mean, p10, p50, p90; finished answers only), accuracy. Paired
differences vs the reference, with 95% bootstrap CIs over questions.
"""

import random
import statistics
import sys
from pathlib import Path

from cotsl.io import read_jsonl

SHORT = 50


def load(run: str) -> dict[str, dict]:
    rows = read_jsonl(Path(run) / "suite" / "samples.jsonl")
    return {r["cluster_id"]: r for r in rows if r["cell"] == "baseline"}


def per_row(r: dict) -> dict:
    trunc = r.get("stop_reason") == "length"
    n = r.get("n_analysis_tokens") or 0
    empty = not (r.get("analysis") or "").strip()
    return {"trunc": float(trunc), "empty": float(empty and not trunc),
            "short": float(n < SHORT and not trunc), "tokens": None if trunc else n,
            "correct": None if r.get("correct") is None else float(r["correct"])}


def summarize(rows: list[dict]) -> dict:
    toks = sorted(x["tokens"] for x in rows if x["tokens"] is not None)
    q = lambda p: toks[min(len(toks) - 1, int(p * len(toks)))] if toks else None
    graded = [x["correct"] for x in rows if x["correct"] is not None]
    return {"n": len(rows), "trunc": statistics.fmean(x["trunc"] for x in rows),
            "empty": statistics.fmean(x["empty"] for x in rows),
            "short": statistics.fmean(x["short"] for x in rows),
            "tok_mean": statistics.fmean(toks) if toks else None, "tok_p10": q(0.1),
            "tok_p50": q(0.5), "tok_p90": q(0.9),
            "acc": statistics.fmean(graded) if graded else None}


def paired(ref: dict, run: dict, key: str, nb: int = 4000) -> tuple[float, float, float] | None:
    ids = [i for i in ref if i in run and ref[i][key] is not None and run[i][key] is not None]
    if not ids:
        return None
    d = [run[i][key] - ref[i][key] for i in ids]
    rng = random.Random(0)
    bs = sorted(statistics.fmean(rng.choice(d) for _ in d) for _ in range(nb))
    return statistics.fmean(d), bs[int(0.025 * nb)], bs[int(0.975 * nb)]


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    runs = sys.argv[1:]
    data = {r: {k: per_row(v) for k, v in load(r).items()} for r in runs}
    ref = data[runs[0]]
    fmt = lambda v, pct=False: "—" if v is None else (f"{100 * v:.1f}" if pct else f"{v:.0f}")
    print(f"{'run':45s} {'n':>4s} {'trunc%':>7s} {'empty%':>7s} {'<50tok%':>8s} "
          f"{'tok mean':>8s} {'p10':>5s} {'p50':>5s} {'p90':>6s} {'acc%':>6s}")
    for r in runs:
        s = summarize(list(data[r].values()))
        print(f"{Path(r).name:45s} {s['n']:4d} {fmt(s['trunc'], 1):>7s} {fmt(s['empty'], 1):>7s} "
              f"{fmt(s['short'], 1):>8s} {fmt(s['tok_mean']):>8s} {fmt(s['tok_p10']):>5s} "
              f"{fmt(s['tok_p50']):>5s} {fmt(s['tok_p90']):>6s} {fmt(s['acc'], 1):>6s}")
    print(f"\nPaired differences vs {Path(runs[0]).name} (mean [95% CI], same questions):")
    for r in runs[1:]:
        parts = []
        for key, label, pct in (("empty", "empty thinking pts", True), ("short", "<50 tok pts", True),
                                ("trunc", "truncation pts", True), ("tokens", "thinking tokens", False),
                                ("correct", "accuracy pts", True)):
            p = paired(ref, data[r], key)
            if p:
                m = 100 if pct else 1
                parts.append(f"{label} {p[0] * m:+.1f} [{p[1] * m:+.1f}, {p[2] * m:+.1f}]")
        print(f"  {Path(r).name}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
