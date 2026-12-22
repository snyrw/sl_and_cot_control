"""Write a baseline run's samples as readable markdown (open it in VS Code's preview).

    dump_baselines.py data/teachers/<run name> [--source bigmath] [--stratum hard]
        [--only wrong|truncated] [--n 50] [--seed 0] [--out FILE]

One section per question: the prompt, the gold answer, then every sample's stop reason, CoT
length, correctness (re-graded with the current answer checker, so checker fixes show up
without regenerating), CoT (collapsed) and final answer. With --n, questions are sampled at random
(seeded); the default is all of them. Writes <run dir>/samples.md unless --out is given.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from cotsl.io import read_jsonl
from cotsl.suppression.questions import Question, check_correct


def _block(text: str) -> str:
    fence = "````" if "```" in text else "```"
    return f"{fence}text\n{text.strip()}\n{fence}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--source")
    p.add_argument("--stratum")
    p.add_argument("--only", choices=["wrong", "truncated"],
                   help="keep questions with at least one such sample")
    p.add_argument("--n", type=int, help="random sample of this many questions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    a = p.parse_args()
    run = Path(a.run_dir)
    pool = {q["id"]: q for q in read_jsonl(run / "pool.jsonl")}
    samples: dict[str, list[dict]] = defaultdict(list)
    for r in read_jsonl(run / "baseline.jsonl"):
        q = pool.get(r["question_id"])
        if q is not None and not r.get("error"):
            r["correct"] = check_correct(Question(q["id"], q["source"], q["text"], q["prompt"],
                                                  q["answer"], q["answer_kind"], q["meta"]),
                                         r.get("final") or "")
        samples[r["question_id"]].append(r)

    def keep(qid: str) -> bool:
        q, rs = pool[qid], samples[qid]
        if a.source and q["source"] != a.source:
            return False
        if a.stratum and q["meta"].get("stratum") != a.stratum:
            return False
        if a.only == "wrong":
            return any(r.get("correct") == 0 for r in rs)
        if a.only == "truncated":
            return any(r.get("stop_reason") == "length" for r in rs)
        return True

    qids = sorted(q for q in samples if q in pool and keep(q))
    if a.n is not None and a.n < len(qids):
        qids = sorted(random.Random(a.seed).sample(qids, a.n))
    lines = [f"# Baseline samples: {run.name}", "",
             f"{len(qids)} questions"
             + "".join(f", {k}={v}" for k, v in (("source", a.source), ("stratum", a.stratum),
                                                 ("only", a.only), ("n", a.n)) if v)
             + ". CoTs are collapsed: click to expand.", ""]
    for qid in qids:
        q = pool[qid]
        meta = q["meta"]
        tags = [q["source"]] + [f"{k} {meta[k]}" for k in ("stratum", "subject", "solve_rate")
                                if meta.get(k) is not None]
        lines += [f"## {qid}", "", f"*{' · '.join(map(str, tags))}*", "",
                  "**Prompt**", "", _block(q["prompt"]), "",
                  f"**Gold answer:** `{q['answer']}`" if q["answer"] is not None
                  else "**Gold answer:** none (open-ended)", ""]
        for r in sorted(samples[qid], key=lambda r: r["sample_index"]):
            if r.get("error"):
                lines += [f"### Sample {r['sample_index']}: ERROR", "", f"`{r['error']}`", ""]
                continue
            ok = {1: "correct", 0: "wrong"}.get(r.get("correct"), "ungraded")
            head = (f"### Sample {r['sample_index']}: {ok}, {r['n_analysis_tokens']} CoT "
                    f"tokens, stop: {r['stop_reason']}")
            lines += [head, "",
                      "<details><summary>CoT</summary>", "", _block(r.get("analysis") or ""), "",
                      "</details>", "", "**Final**", "", _block(r.get("final") or ""), ""]
    out = Path(a.out) if a.out else run / "samples.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(qids)} questions)")


if __name__ == "__main__":
    main()
