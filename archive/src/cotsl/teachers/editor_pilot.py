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
survive. The judge is known to be lenient (notes/VERIFY.md), so the report also prints diffs where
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

from cotsl.config import AEasyDataConfig, EditorPilotConfig
from cotsl.io import read_jsonl, write_json, write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata
from cotsl.suppression.targets import pick_keyword, word_forms, word_in_code
from cotsl.teachers.a_easy import (
    PROPOSE_CHARS,
    PROPOSE_SYSTEM,
    _lemma,
    cotcontrol_keyword_forms,
    edit_and_judge,
    load_baseline_run,
    make_chat,
    make_judge,
    parse_candidates,
    usable,
    word_heldout,
)
from cotsl.teachers.suppression_edit import judge_edit

log = logging.getLogger(__name__)

NUM_RE = re.compile(r"\d+(?:\.\d+)?")
FAILED = {"edit_failed", "editor_error", "tag_collision", "word_outside_units"}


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

async def _run(cfg: EditorPilotConfig, build: AEasyDataConfig, build_dir: Path) -> tuple:
    sp = build.suppression
    cand = make_chat(cfg.editor)
    cand_proposer = make_chat(cfg.proposer) if cfg.proposer and cfg.n_proposals else None
    jv = cfg.judge_version
    judge = make_judge(sp, cfg.judge_llm, jv)

    # edits
    records = list(read_jsonl(build_dir / "records.jsonl"))
    jobs = sample_edit_jobs(records, cfg.n_edit_jobs, cfg.n_failed_jobs, cfg.seed)
    # only_labelled: run just the labelled jobs, and judge only the side each label file covers
    label_sides: dict[str, set[str]] = {}
    for path in cfg.only_labelled:
        lab = json.loads(resolve(path).read_text())
        for jid in lab["labels"]:
            label_sides.setdefault(jid, set()).add(lab["side"])
    if cfg.only_labelled:
        jobs = [r for r in jobs if r["id"] in label_sides]

    def judged(jid: str, side: str) -> bool:
        return not cfg.only_labelled or side in label_sides.get(jid, set())
    pool, traces = load_baseline_run(build.baseline_run)
    skipped_code: list[dict] = []
    if cfg.skip_code_words:
        kept_jobs = []
        for r in jobs:
            cots = [t["analysis"] for t in traces.get(r["question_id"], [])] or [r["original_cot"]]
            if any(word_in_code(c, r["value"]["W"]) for c in cots if c):
                skipped_code.append({"id": r["id"], "word": r["value"]["W"],
                                     "stratum": r["stratum"]})
            else:
                kept_jobs.append(r)
        jobs = kept_jobs

    async def edit(r: dict) -> dict:
        word, cot = r["value"]["W"], r["original_cot"]
        question = pool[r["question_id"]].text if r["question_id"] in pool else None
        e = await edit_and_judge(cand, judge if judged(r["id"], "candidate") else None, word,
                                 cot, sp.editor.max_attempts, r["id"],
                                 mode=cfg.edit_mode, judge_version=jv,
                                 prompt_version=cfg.edit_prompt_version, question=question)
        ok = e["reason"] not in FAILED and e["edited"] is not None
        c = {"regex_pass": ok, "attempts": e["attempts"], "judge": e["judge"],
             "judge_text": e.get("judge_text"),
             "reason": e["reason"], "unit_failures": e.get("failures"),
             "usable": e["reason"] is None, "edited": e["edited"],
             **edit_measures(cot, e["edited"])}
        ref = _ref_side(r)
        row = {"id": r["id"], "question_id": r["question_id"], "word": word,
               "stratum": r["stratum"], "length_bin": r["length_bin"],
               "source_tokens": r["source_tokens"], "original": cot,
               "reference": ref, "candidate": c}
        if cfg.rejudge_reference:
            verdict, text = (None, None)
            if (ref["edited"] is not None and judge is not None
                    and judged(r["id"], "reference_rejudged")):
                verdict, text = await judge_edit(judge, word, cot, ref["edited"], jv,
                                                 label=r["id"], question=question)
            row["reference_rejudged"] = dict(ref, judge=verdict, judge_text=text,
                                             usable=ref["regex_pass"] and verdict is True)
        return row

    edits = await asyncio.gather(*(edit(r) for r in jobs))

    if cand_proposer is None:
        return edits, [], cand, None, judge, skipped_code

    # proposals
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
        for side, chat in (("reference", ref), ("candidate", cand_proposer)):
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
    return edits, proposals, cand, cand_proposer, judge, skipped_code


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
    """Tokens of the calls this chat served in this run (cache hits included, if they carry
    usage). Batch calls are priced at half the configured rates."""
    rows = [chat._cache[k] for k in chat.seen if k in chat._cache]
    u = [r.get("usage") or {} for r in rows]
    tin = sum(x.get("input_tokens") or 0 for x in u)
    tout = sum(x.get("output_tokens") or 0 for x in u)
    reasoning = sum(x.get("reasoning_tokens") or 0 for x in u)
    factor = 0.5 if chat.batch else 1.0
    cost = (factor * (tin * prices.get("input", 0) + tout * prices.get("output", 0)) / 1e6
            if prices else None)
    return {"calls": len(rows), "calls_without_usage": sum(1 for x in u if not x),
            "input_tokens": tin, "output_tokens": tout, "reasoning_tokens": reasoning,
            "cost_usd": round(cost, 4) if cost is not None else None}


def load_reference_build(ref_dir: Path) -> AEasyDataConfig:
    """The reference build's own resolved config (from its run_meta.json)."""
    raw = json.loads((ref_dir / "run_meta.json").read_text())["config"]
    for spec in ("proposer", "editor"):          # a-easy-v1 has an unused Claude-only key
        (raw.get("suppression", {}).get(spec) or {}).pop("effort", None)
    return AEasyDataConfig.model_validate(raw)


def run_editor_pilot(cfg: EditorPilotConfig, *, smoke: bool = False) -> dict[str, Any]:
    build_dir = resolve(cfg.reference_dir)
    build = load_reference_build(build_dir)
    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={"sample": cfg.seed},
                       extra={"reference_build": str(build_dir)})
    edits, proposals, cand, cand_proposer, judge, skipped_code = asyncio.run(
        _run(cfg, build, build_dir))
    sides = ["reference", *(["reference_rejudged"] if cfg.rejudge_reference else []), "candidate"]
    judge_chat = getattr(judge, "chat", None)
    summary: dict[str, Any] = {
        "name": cfg.name, "reference_build": str(build_dir),
        "reference_editor": build.suppression.editor.model,
        "reference_proposer": build.suppression.proposer.model,
        "candidate": cfg.editor.model, "candidate_mode": cfg.edit_mode,
        "candidate_prompt_version": cfg.edit_prompt_version,
        "skipped_code_words": skipped_code,
        "candidate_batch": cfg.editor.batch,
        "candidate_reasoning_effort": cfg.editor.reasoning_effort,
        "judge": build.suppression.judge_model,
        "candidate_judge": (cfg.judge_llm.model if cfg.judge_llm else build.suppression.judge_model),
        "candidate_judge_version": cfg.judge_version,
        "sides": sides,
        "edits": {s: {side: editor_stats(items, side) for side in sides}
                  for s, items in [("all", edits)]
                  + [(f"stratum={k}", [e for e in edits if e["stratum"] == k])
                     for k in ("ref_ok", "ref_failed")]
                  + [(f"length={k}", [e for e in edits if e["length_bin"] == k])
                     for k in ("short", "medium", "long")]
                  if items},
        "proposals": proposal_stats(proposals),
        "candidate_usage": {role: usage_and_cost(chat, cfg.price_per_mtok)
                            for role, chat in (("editor", cand), ("proposer", cand_proposer),
                                               ("judge", judge_chat))
                            if chat is not None},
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
    cj = f"{s['candidate_judge']} v{s['candidate_judge_version']}"
    names = {"reference": f"reference, judge {s['judge']} v1",
             "reference_rejudged": f"reference, judge {cj}",
             "candidate": f"{s['candidate_mode']}, judge {cj}"}
    ref_name, cand_name = names["reference"], names["candidate"]
    lines = [f"# Editor pilot: {cfg.name}", "",
             (f"Reference: `{s['reference_editor']}` whole-CoT edits from build "
              f"`{s['reference_build']}`, judged at build time by `{s['judge']}`. Candidate: "
              f"`{s['candidate']}`, edit mode {s['candidate_mode']}, batch "
              f"{s['candidate_batch']}, reasoning effort {s['candidate_reasoning_effort']}, "
              f"editor prompt v{s.get('candidate_prompt_version', 1)}, judged by `{cj}`."
              + (" The reference's edits are also re-judged by that judge." if
                 "reference_rejudged" in s["sides"] else "")), "",
             *([f"{len(s['skipped_code_words'])} sampled jobs skipped because the word occurs in "
                "code in a baseline sample: "
                + ", ".join(sorted({x['word'] for x in s['skipped_code_words']})) + ".", ""]
               if s.get("skipped_code_words") else []),
             "## Edits", "",
             ("| subset | editor | n | regex 1st | regex ≤ limit | judge YES (of passed) | usable"
             " | change | numbers kept | loses a number | length ratio |"),
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def pct(v):
        return "–" if v is None else f"{100 * v:.1f}%"

    for subset, sides in s["edits"].items():
        for side in s["sides"]:
            name, x = names[side], sides[side]
            lines.append(f"| {subset} | {name} | {x['n']} | {pct(x['regex_first_attempt'])} | "
                         f"{pct(x['regex_within_limit'])} | {pct(x['judge_yes_of_passed'])} | "
                         f"{pct(x['usable'])} | {pct(x['mean_change'])} | "
                         f"{pct(x['mean_numbers_kept'])} | {pct(x['share_losing_a_number'])} | "
                         f"{x['mean_length_ratio'] if x['mean_length_ratio'] is not None else '–'} |")
    p = s["proposals"]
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
    lines += ["", "## Candidate usage", ""]
    for role, u in s["candidate_usage"].items():
        cost = f", about ${u['cost_usd']:.2f}" if u["cost_usd"] is not None else ""
        lines.append(f"- **{role}:** {u['calls']} calls ({u['calls_without_usage']} without usage "
                     f"data), {u['input_tokens']:,} input and {u['output_tokens']:,} output tokens, "
                     f"of which {u['reasoning_tokens']:,} hidden reasoning{cost}.")
    fails = Counter()
    for e in edits:
        fails.update(e["candidate"].get("unit_failures") or {})
    reasons = Counter(e["candidate"]["reason"] for e in edits)
    lines += ["", "Candidate outcomes: " + ", ".join(f"{k or 'usable'} {n}"
                                                    for k, n in reasons.most_common())
              + ". Rejected sentence rewrites by check: "
              + (", ".join(f"{k} {n}" for k, n in fails.most_common()) or "none") + ".", ""]
    rk = "reference_rejudged" if "reference_rejudged" in s["sides"] else "reference"
    ref_name = names[rk]
    disagree = [e for e in edits if e[rk]["usable"] != e["candidate"]["usable"]]
    agree = [e for e in edits if e[rk]["usable"] and e["candidate"]["usable"]]
    rng = random.Random(f"pilot-report:{cfg.seed}")
    shown = disagree[:cfg.n_examples]
    shown += rng.sample(agree, min(len(agree), max(0, cfg.n_examples - len(shown)), 10))
    lines += ["## Examples", "",
              (f"{len(disagree)} jobs where exactly one editor produced a usable edit (shown first), "
              "then random jobs where both did. Diffs are against the original CoT."), ""]
    for e in shown:
        lines += [(f"### {e['id']}: '{e['word']}' ({e['stratum']}, {e['length_bin']}, "
                  f"{e['source_tokens']} CoT tokens)"), "",
                  f"**{ref_name}:** {_verdict(e[rk])}", "",
                  _diff(e["original"], e[rk]["edited"]), "",
                  f"**{cand_name}:** {_verdict(e['candidate'])}", "",
                  _diff(e["original"], e["candidate"]["edited"]), ""]
    return "\n".join(lines) + "\n"
