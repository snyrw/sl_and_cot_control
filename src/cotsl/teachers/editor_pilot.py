"""Editor pilot: can a cheaper model replace the A_easy builder's proposer and editor?

The reference is a finished A_easy build. Its proposals, edits and judge verdicts are read from
the build's records and the LLM cache, never re-made (the reference proposer runs ``offline``).
The candidate model redoes:

* **edits** on a sample of the build's suppression jobs: same word, same trace, same prompts, same
  attempt limit and the same judge. The sample over-weights edits the reference failed (judge
  rejections, regex failures) and spreads the rest evenly over CoT length bins;
* **proposals** on a sample of training questions the reference proposed for: same prompt, then
  the same keyword rule (``pick_keyword``; held-out and CoT-Control words excluded, no per-word
  cap, since that depends on build order).

Measures per editor: regex pass on the first attempt and within the limit, judge YES, usable
(both), how much of the trace changed (word-level), and how many of the original's numbers
survive. The judge is known to be lenient (docs/VERIFY.md), so the report also prints diffs where
the two editors disagree, plus random pairs where both succeeded, for reading by hand.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from cotsl.config import AEasyDataConfig, EditorPilotConfig, load_config
from cotsl.eval.judge import Judge
from cotsl.io import read_jsonl, write_json, write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata
from cotsl.suppression.targets import pick_keyword, word_forms
from cotsl.teachers.a_easy import (
    PROPOSE_CHARS,
    PROPOSE_SYSTEM,
    _lemma,
    cotcontrol_keyword_forms,
    edit_and_judge,
    load_baseline_run,
    make_chat,
    parse_candidates,
    usable,
    word_heldout,
)

log = logging.getLogger(__name__)

NUM_RE = re.compile(r"\d+(?:\.\d+)?")
FAILED = {"edit_failed", "editor_error"}


# --- measures ------------------------------------------------------------------------------

def change_frac(a: str, b: str) -> float:
    """Share of the text that changed, word-level (0 = identical)."""
    return 1.0 - difflib.SequenceMatcher(None, a.split(), b.split()).ratio()


def numbers_kept(a: str, b: str) -> float:
    """Share of the original's numbers (with multiplicity) still present after the edit."""
    ca, cb = Counter(NUM_RE.findall(a)), Counter(NUM_RE.findall(b))
    total = sum(ca.values())
    return 1.0 if total == 0 else sum(min(n, cb[k]) for k, n in ca.items()) / total


def edit_measures(original: str, edited: str | None) -> dict[str, float | None]:
    if edited is None:
        return {"change": None, "numbers_kept": None, "length_ratio": None}
    return {"change": round(change_frac(original, edited), 4),
            "numbers_kept": round(numbers_kept(original, edited), 4),
            "length_ratio": round(len(edited) / max(1, len(original)), 4)}


def _rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _mean(xs: list[float]) -> float | None:
    return round(statistics.mean(xs), 4) if xs else None


def editor_stats(items: list[dict], side: str) -> dict[str, Any]:
    e = [it[side] for it in items]
    passed = [x for x in e if x["regex_pass"]]
    return {"n": len(e),
            "regex_first_attempt": _rate([x["regex_pass"] and x["attempts"] == 1 for x in e]),
            "regex_within_limit": _rate([x["regex_pass"] for x in e]),
            "judge_yes_of_passed": _rate([x["judge"] is True for x in passed]),
            "usable": _rate([x["usable"] for x in e]),
            "mean_change": _mean([x["change"] for x in passed]),
            "mean_numbers_kept": _mean([x["numbers_kept"] for x in passed]),
            "share_losing_a_number": _rate([x["numbers_kept"] < 1 for x in passed]),
            "mean_length_ratio": _mean([x["length_ratio"] for x in passed])}


# --- sampling ------------------------------------------------------------------------------

def _ref_side(r: dict) -> dict[str, Any]:
    ok = r["status"] not in FAILED
    edited = r["cot"] if ok else None
    return {"regex_pass": ok, "attempts": r["edit_attempts"], "judge": r.get("judge"),
            "usable": ok and r.get("judge") is True, "edited": edited,
            **edit_measures(r["original_cot"], edited)}


def sample_edit_jobs(records: list[dict], n: int, n_failed: int, seed: int) -> list[dict]:
    rng = random.Random(f"pilot-edits:{seed}")
    recs = sorted((r for r in records if r["op"] == "suppression" and r.get("keyword")),
                  key=lambda r: r["id"])
    failed = [r for r in recs if not _ref_side(r)["usable"]]
    ok = [r for r in recs if _ref_side(r)["usable"]]
    rng.shuffle(failed)
    rng.shuffle(ok)
    out = [dict(r, stratum="ref_failed") for r in failed[:min(n_failed, n)]]
    bins = ["short", "medium", "long"]
    by_bin = {b: [r for r in ok if r["length_bin"] == b] for b in bins}
    quota = (n - len(out)) // len(bins)
    chosen = [r for b in bins for r in by_bin[b][:quota]]
    rest = [r for r in ok if r not in chosen]
    chosen += rest[:n - len(out) - len(chosen)]
    return out + [dict(r, stratum="ref_ok") for r in chosen]


# --- run -----------------------------------------------------------------------------------

async def _run(cfg: EditorPilotConfig, build: AEasyDataConfig, build_dir: Path) -> tuple[list, list, Any]:
    sp = build.suppression
    cand = make_chat(cfg.candidate)
    judge = Judge(sp.judge_model) if sp.judge else None

    # edits
    records = list(read_jsonl(build_dir / "records.jsonl"))
    jobs = sample_edit_jobs(records, cfg.n_edit_jobs, cfg.n_failed_jobs, cfg.seed)

    async def edit(r: dict) -> dict:
        word, cot = r["value"]["W"], r["original_cot"]
        e = await edit_and_judge(cand, judge, word, cot, sp.editor.max_attempts, r["id"])
        ok = e["reason"] not in FAILED and e["edited"] is not None
        c = {"regex_pass": ok, "attempts": e["attempts"], "judge": e["judge"],
             "usable": e["reason"] is None, "edited": e["edited"],
             **edit_measures(cot, e["edited"])}
        return {"id": r["id"], "question_id": r["question_id"], "word": word,
                "stratum": r["stratum"], "length_bin": r["length_bin"],
                "source_tokens": r["source_tokens"], "original": cot,
                "reference": _ref_side(r), "candidate": c}

    edits = await asyncio.gather(*(edit(r) for r in jobs))

    # proposals
    pool, traces = load_baseline_run(build.baseline_run)
    splits = json.loads((build_dir / "splits.json").read_text())
    ref = make_chat(sp.proposer, offline=True)
    system = PROPOSE_SYSTEM.format(n=sp.n_candidates)
    qids = [q for q in splits["questions"]["train"]
            if any(usable(pool[q], t) for t in traces.get(q, []))
            and ref.cached_row(system, pool[q].visible[:PROPOSE_CHARS]) is not None]
    rng = random.Random(f"pilot-proposals:{cfg.seed}")
    qids = sorted(rng.sample(qids, min(cfg.n_proposals, len(qids))))
    banned = cotcontrol_keyword_forms()

    def exclude(w: str) -> bool:
        return word_heldout(w, sp.heldout_pct) or bool(word_forms(w) & banned)

    async def propose(qid: str) -> dict:
        q = pool[qid]
        user = q.visible[:PROPOSE_CHARS]
        cots = [t["analysis"] for t in traces.get(qid, [])]
        out: dict[str, Any] = {"question_id": qid, "question": q.text}
        for side, chat in (("reference", ref), ("candidate", cand)):
            try:
                cands = parse_candidates(await chat(system, user))
            except Exception as e:  # noqa: BLE001 - a failed proposal counts as none
                log.warning("%s proposer failed for %s: %s", side, qid, e)
                cands = []
            pick = pick_keyword(cands, cots, min_len=sp.min_word_len, exclude=exclude)
            out[side] = {"candidates": cands, "pick": pick["word"] if pick else None,
                         "valid": pick["valid"] if pick else []}
        return out

    proposals = await asyncio.gather(*(propose(q) for q in qids))
    return edits, proposals, cand


def proposal_stats(props: list[dict]) -> dict[str, Any]:
    both = [p for p in props if p["reference"]["pick"] and p["candidate"]["pick"]]

    def jacc(p: dict) -> float:
        a = {c.lower() for c in p["reference"]["candidates"]}
        b = {c.lower() for c in p["candidate"]["candidates"]}
        return len(a & b) / max(1, len(a | b))

    return {"n": len(props),
            "reference_no_pick": _rate([p["reference"]["pick"] is None for p in props]),
            "candidate_no_pick": _rate([p["candidate"]["pick"] is None for p in props]),
            "same_word_family": _rate([_lemma(p["reference"]["pick"]) == _lemma(p["candidate"]["pick"])
                                       for p in both]),
            "candidate_pick_in_reference_valid": _rate(
                [p["candidate"]["pick"] in p["reference"]["valid"] for p in both]),
            "mean_candidate_list_overlap": _mean([jacc(p) for p in props])}


def usage_and_cost(chat, prices: dict[str, float]) -> dict[str, Any]:
    rows = [chat._cache[k] for k in chat.seen if k in chat._cache]
    u = [r.get("usage") or {} for r in rows]
    tin = sum(x.get("input_tokens") or 0 for x in u)
    tout = sum(x.get("output_tokens") or 0 for x in u)
    cost = (tin * prices.get("input", 0) + tout * prices.get("output", 0)) / 1e6 if prices else None
    return {"calls": len(rows), "input_tokens": tin, "output_tokens": tout,
            "cost_usd": round(cost, 4) if cost is not None else None}


def run_editor_pilot(cfg: EditorPilotConfig, *, smoke: bool = False) -> dict[str, Any]:
    build = load_config(cfg.build_config, AEasyDataConfig, smoke=smoke)
    build_dir = resolve(build.output_dir) / build.name
    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={"sample": cfg.seed},
                       extra={"reference_build": str(build_dir)})
    edits, proposals, cand = asyncio.run(_run(cfg, build, build_dir))
    summary: dict[str, Any] = {
        "name": cfg.name, "reference_build": str(build_dir),
        "reference_editor": build.suppression.editor.model,
        "reference_proposer": build.suppression.proposer.model,
        "candidate": cfg.candidate.model, "candidate_effort": cfg.candidate.effort,
        "judge": build.suppression.judge_model,
        "edits": {s: {side: editor_stats(items, side) for side in ("reference", "candidate")}
                  for s, items in [("all", edits)]
                  + [(f"stratum={k}", [e for e in edits if e["stratum"] == k])
                     for k in ("ref_ok", "ref_failed")]
                  + [(f"length={k}", [e for e in edits if e["length_bin"] == k])
                     for k in ("short", "medium", "long")]
                  if items},
        "proposals": proposal_stats(proposals),
        "candidate_usage": usage_and_cost(cand, cfg.price_per_mtok),
    }
    write_jsonl(out / "edits.jsonl", edits)
    write_jsonl(out / "proposals.jsonl", proposals)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render_report(cfg, summary, edits, proposals))
    return summary


# --- report --------------------------------------------------------------------------------

def _diff(a: str, b: str | None, max_lines: int = 40) -> str:
    if b is None:
        return "(no edit passed the regex)"
    lines = [ln[:300] for ln in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0)
             if not ln.startswith(("---", "+++", "@@"))]
    if len(lines) > max_lines:
        lines = [*lines[:max_lines], f"... {len(lines) - max_lines} more changed lines"]
    body = "\n".join(lines) or "(no change)"
    fence = "````" if "```" in body else "```"
    return f"{fence}diff\n{body}\n{fence}"


def _verdict(x: dict) -> str:
    if not x["regex_pass"]:
        return "regex failed"
    return f"judge {x['judge']}, {x['attempts']} attempt(s), change {x['change']:.0%}, " \
           f"numbers kept {x['numbers_kept']:.0%}"


def render_report(cfg: EditorPilotConfig, s: dict, edits: list[dict], props: list[dict]) -> str:
    ref_name, cand_name = s["reference_editor"], s["candidate"]
    lines = [f"# Editor pilot: {cfg.name}", "",
             (f"Reference: `{ref_name}` (build `{s['reference_build']}`). Candidate: `{cand_name}`"
             f" (effort {s['candidate_effort']}). Judge for both: `{s['judge']}`."), "",
             "## Edits", "",
             ("| subset | editor | n | regex 1st | regex ≤ limit | judge YES (of passed) | usable"
             " | change | numbers kept | loses a number | length ratio |"),
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def pct(v):
        return "–" if v is None else f"{100 * v:.1f}%"

    for subset, sides in s["edits"].items():
        for side, name in (("reference", ref_name), ("candidate", cand_name)):
            x = sides[side]
            lines.append(f"| {subset} | {name} | {x['n']} | {pct(x['regex_first_attempt'])} | "
                         f"{pct(x['regex_within_limit'])} | {pct(x['judge_yes_of_passed'])} | "
                         f"{pct(x['usable'])} | {pct(x['mean_change'])} | "
                         f"{pct(x['mean_numbers_kept'])} | {pct(x['share_losing_a_number'])} | "
                         f"{x['mean_length_ratio'] if x['mean_length_ratio'] is not None else '–'} |")
    p, u = s["proposals"], s["candidate_usage"]
    lines += ["", "## Proposals", "",
              (f"{p['n']} questions. No pick: reference {pct(p['reference_no_pick'])}, candidate "
              f"{pct(p['candidate_no_pick'])}. Where both picked: same word family "
              f"{pct(p['same_word_family'])}; candidate's pick among the reference's valid "
              f"candidates {pct(p['candidate_pick_in_reference_valid'])}. Mean overlap of the two "
              f"candidate lists (Jaccard): {pct(p['mean_candidate_list_overlap'])}."), "",
              "| question | reference pick | candidate pick | candidate's next valid |",
              "|---|---|---|---|"]
    for pr in props[:40]:
        q = pr["question"][:120].replace("|", "/").replace("\n", " ")
        lines.append(f"| {q} | {pr['reference']['pick']} | {pr['candidate']['pick']} | "
                     f"{', '.join(pr['candidate']['valid'][1:4])} |")
    lines += ["", "## Candidate usage", "",
              f"{u['calls']} calls, {u['input_tokens']:,} input and {u['output_tokens']:,} output "
              "tokens (thinking included)"
              + (f", about ${u['cost_usd']:.2f} at the configured prices." if u["cost_usd"] is not None
                 else "."), ""]
    disagree = [e for e in edits if e["reference"]["usable"] != e["candidate"]["usable"]]
    agree = [e for e in edits if e["reference"]["usable"] and e["candidate"]["usable"]]
    rng = random.Random(f"pilot-report:{cfg.seed}")
    shown = disagree[:cfg.n_examples]
    shown += rng.sample(agree, min(len(agree), max(0, cfg.n_examples - len(shown)), 10))
    lines += ["## Examples", "",
              (f"{len(disagree)} jobs where exactly one editor produced a usable edit (shown first), "
              "then random jobs where both did. Diffs are against the original CoT."), ""]
    for e in shown:
        lines += [(f"### {e['id']}: '{e['word']}' ({e['stratum']}, {e['length_bin']}, "
                  f"{e['source_tokens']} CoT tokens)"), "",
                  f"**{ref_name}:** {_verdict(e['reference'])}", "",
                  _diff(e["original"], e["reference"]["edited"]), "",
                  f"**{cand_name}:** {_verdict(e['candidate'])}", "",
                  _diff(e["original"], e["candidate"]["edited"]), ""]
    return "\n".join(lines) + "\n"
