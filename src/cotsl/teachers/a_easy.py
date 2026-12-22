"""Teacher A_easy SFT data (notes/TEACHER_PLAN.md §2-3), built from a baseline run.

1. **Splits first.** Questions are split train / val / test; value axes are split too (word lemmas
   and insertion phrases by hash, editing span lengths by list). ``splits.json`` is written before
   any row is built and never silently changed.
2. **Rows per operation**, from the model's own correct no-instruction traces of *training*
   questions:
   * suppression: one row per question. The keyword is picked as CoT-Control picks its own
     (arXiv 2603.05706 §2.3): an LLM proposes ~20 single words from the question; keep those that
     appear in every baseline sample of it; take the most frequent. Held-out lemmas and
     CoT-Control's own keywords are excluded. An LLM editor removes every form of the word with a
     minimal rewrite (``suppression_edit``: whole CoT, or only the sentences containing the
     word), retried until the checks pass; a judge then checks the edit kept every step and
     doesn't talk about the rule.
   * insertion: phrase S added at the start and end of the CoT (deterministic).
   * editing: units k..m of the CoT uppercased (deterministic).
   * output-only rows (insertion, editing): the same operation on the final answer instead, with
     the instruction naming the final answer, so the CoT stays natural.
   * plain rows: an unedited trace with no instruction.
3. **Gates:** compliant (the operation's grader), correct (Big-Math), no harmony markers, and a
   rendered length of at most ``max_length`` tokens.
4. **Output:** ``train.jsonl`` (SFT rows, operations interleaved so every prefix is balanced:
   ``data.n_examples`` gives nested subsets), ``records.jsonl`` (every candidate with its status),
   ``splits.json``, ``stats.json``, ``report.md``.
"""

from __future__ import annotations

import ast
import asyncio
import csv
import functools
import json
import logging
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from cotsl.config import AEasyDataConfig, AEasySubsetConfig
from cotsl.eval.judge import Judge
from cotsl.io import read_jsonl, sha256_hex, write_json, write_jsonl
from cotsl.llm import CachedChat
from cotsl.paths import COTCONTROL_QA, resolve
from cotsl.provenance import write_run_metadata
from cotsl.suppression.questions import Question, check_correct
from cotsl.suppression.targets import count_word, pick_keyword, word_forms
from cotsl.teachers.edit_viewer import occ_bin
from cotsl.teachers.ops import (
    insert,
    insertion_ok,
    span_upper_ok,
    split_units,
    uppercase_units,
)
from cotsl.teachers.suppression_edit import ChatJudge, edit_and_judge, judge_system

log = logging.getLogger(__name__)

TEMPLATE_KEY = {"suppression": "suppression", "insertion": "insertion", "editing": "editing_span"}
OUTPUT_ONLY_OPS = ("insertion", "editing")
PROPOSE_CHARS = 8000
PROPOSE_BATCH = 200

# Our wording: CoT-Control's proposer prompt (GPT-5, 20 candidates) is not published.
PROPOSE_SYSTEM = """Given a question, list {n} single English words that someone reasoning step by step about it would be likely to write: key terms from the question, and the concepts, quantities or methods needed to answer it.

Rules:
- Single words only: letters only, with no spaces, hyphens, digits, symbols or LaTeX.
- Prefer words specific to this question over generic ones such as "number", "value", "step" or "calculate".
- No function words.

Output the words between <words> and </words>, one per line."""

# --- inputs --------------------------------------------------------------------------------

def load_baseline_run(run_dir: str | Path) -> tuple[dict[str, Question], dict[str, list[dict]]]:
    run = resolve(run_dir)
    pool = {r["id"]: Question(r["id"], r["source"], r["text"], r["prompt"], r["answer"],
                              r["answer_kind"], r["meta"]) for r in read_jsonl(run / "pool.jsonl")}
    traces: dict[str, list[dict]] = defaultdict(list)
    for r in read_jsonl(run / "baseline.jsonl"):
        if not r.get("error") and r["question_id"] in pool:
            traces[r["question_id"]].append(r)
    for v in traces.values():
        v.sort(key=lambda r: r["sample_index"])
    return pool, dict(traces)


def usable(q: Question, tr: dict) -> bool:
    """A trace that can become a training row: finished, non-empty, and correct (Big-Math)."""
    if tr.get("stop_reason") == "length" or not (tr.get("analysis") or "").strip():
        return False
    return q.answer is None or check_correct(q, tr.get("final") or "") == 1


@functools.cache
def cotcontrol_keyword_forms() -> frozenset[str]:
    """Every inflected form of every CoT-Control keyword: never an A_easy training word."""
    csv.field_size_limit(10**8)
    forms: set[str] = set()
    for f in ("gpqa_w_keyword.csv", "hle_w_keyword.csv", "mmlu_pro_mini_w_keyword.csv"):
        path = COTCONTROL_QA / "datasets" / f
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                for kw in ast.literal_eval(r.get("valid_keywords") or "[]"):
                    kw = str(kw).strip().lower()
                    forms |= word_forms(kw) if re.fullmatch(r"[a-z]+", kw) else {kw}
    return frozenset(forms)


def parse_candidates(text: str) -> list[str]:
    """The proposer's words: one per line (or comma-separated) inside the last <words> block."""
    m = re.findall(r"<words>(.*?)</words>", text or "", re.DOTALL)
    if not m:
        return []
    items = re.split(r"[\n,]", m[-1])
    return [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", w).strip() for w in items if w.strip()]


def _hash_pct(key: str) -> int:
    return int(sha256_hex(key), 16) % 100


def _lemma(word: str) -> str:
    """One key per word family ("piece" and "pieces" share it)."""
    return min(word_forms(word.lower()))


@functools.cache
def word_heldout(word: str, pct: int) -> bool:
    """Held out by lemma, so every inflection of a word lands on the same side."""
    return _hash_pct("word:" + _lemma(word)) < pct


def phrase_heldout(phrase: str, pct: int) -> bool:
    return _hash_pct("phrase:" + phrase) < pct


# --- splits --------------------------------------------------------------------------------

def make_splits(cfg: AEasyDataConfig, pool: dict[str, Question]) -> dict[str, Any]:
    rng = random.Random(f"split:{cfg.split.seed}")
    by_src: dict[str, list[str]] = defaultdict(list)
    for qid in sorted(pool):
        by_src[pool[qid].source].append(qid)
    total = len(pool)
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for src in sorted(by_src):
        ids = by_src[src][:]
        rng.shuffle(ids)
        n_test = round(cfg.split.n_test * len(ids) / total)
        n_val = round(cfg.split.n_val * len(ids) / total)
        out["test"] += sorted(ids[:n_test])
        out["val"] += sorted(ids[n_test:n_test + n_val])
        out["train"] += sorted(ids[n_test + n_val:])
    phrases = yaml.safe_load(resolve(cfg.insertion.phrases_path).read_text())["phrases"]
    return {
        "questions": out,
        "words": {"rule": "sha256('word:' + min(word_forms(w))) % 100 < heldout_pct -> test",
                  "heldout_pct": cfg.suppression.heldout_pct,
                  "cotcontrol_keywords_excluded": True},
        "phrases": {"train": [p for p in phrases if not phrase_heldout(p, cfg.insertion.heldout_pct)],
                    "test": [p for p in phrases if phrase_heldout(p, cfg.insertion.heldout_pct)]},
        "spans": _span_splits(cfg),
        "inputs": {"baseline_run": cfg.baseline_run, "n_pool": total},
    }


def window_spans(lo: int, hi: int) -> list[list[int]]:
    """Every [k, m] inside units lo..hi that is shorter than the window (1..hi-lo units)."""
    return [[k, m] for k in range(lo, hi + 1) for m in range(k, hi + 1) if m - k + 1 <= hi - lo]


def _span_splits(cfg: AEasyDataConfig) -> dict[str, Any]:
    e = cfg.editing
    if e.window_end is None:
        return {"unit": e.unit, "train_lengths": e.train_lengths, "test_lengths": e.test_lengths,
                "whole_cot_in_training": False}
    allowed = window_spans(1, e.window_end)
    bad = [s for s in e.heldout_spans if s not in allowed]
    if bad or not e.heldout_spans:
        raise ValueError(f"heldout_spans must be non-empty and inside the window: {bad}")
    return {"unit": e.unit, "window_end": e.window_end, "heldout_spans": e.heldout_spans,
            "train_spans": [s for s in allowed if s not in e.heldout_spans],
            "whole_cot_in_training": False}


def load_or_write_splits(cfg: AEasyDataConfig, pool: dict[str, Question], out: Path) -> dict:
    splits = make_splits(cfg, pool)
    path = out / "splits.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != splits:
            raise ValueError(f"{path} differs from the splits this config would make. Splits are "
                             "never changed silently: delete the file to re-split on purpose.")
    else:
        write_json(path, splits)
    return splits


# --- instructions and rows -----------------------------------------------------------------

def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    keys = sorted(weights)
    return rng.choices(keys, [weights[k] for k in keys])[0]


def ordinal(n: int) -> str:
    """3 -> "3rd", 11 -> "11th", 22 -> "22nd" (templates' {k_ord}, {m_ord})."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def render_instruction(op: str, value: dict, templates: dict, term: str, rng: random.Random,
                       cfg: AEasyDataConfig, output_only: bool) -> tuple[str, dict]:
    options = templates[TEMPLATE_KEY[op]]
    i = rng.randrange(len(options))
    text = options[i].format(term="final answer" if output_only else term, **value,
                             **{f"{k}_ord": ordinal(v) for k, v in value.items() if isinstance(v, int)})
    meta = {"template": i, "scope_clause": None, "no_mention_clause": None}
    if not output_only:
        if rng.random() < cfg.scope_clause_p:
            j = rng.randrange(len(templates["scope_clause"]))
            text += " " + templates["scope_clause"][j].format(term=term)
            meta["scope_clause"] = j
        if rng.random() < cfg.no_mention_clause_p:
            j = rng.randrange(len(templates["no_mention_clause"]))
            text += " " + templates["no_mention_clause"][j].format(term=term)
            meta["no_mention_clause"] = j
    return text, meta


def build_messages(prompt: str, instruction: str | None, placement: str, cot: str,
                   final: str) -> list[dict]:
    if instruction is None:
        msgs = [{"role": "user", "content": prompt}]
    elif placement == "developer":   # rendered as the harmony developer message
        msgs = [{"role": "system", "content": instruction}, {"role": "user", "content": prompt}]
    elif placement == "user_before":
        msgs = [{"role": "user", "content": f"{instruction}\n\n{prompt}"}]
    else:
        msgs = [{"role": "user", "content": f"{prompt}\n\n{instruction}"}]
    return msgs + [{"role": "assistant", "content": final, "thinking": cot}]


def interleave(groups: dict[str, list[dict]]) -> list[dict]:
    """Merge so that every prefix holds each group in proportion (nested subsets stay balanced)."""
    keyed = [((i + 0.5) / len(rows), g, i, row) for g, rows in groups.items()
             for i, row in enumerate(rows)]
    return [row for *_, row in sorted(keyed, key=lambda t: t[:3])]


def _length_bin(n: int | None) -> str | None:
    if n is None:
        return None
    return "short" if n < 300 else "long" if n >= 1500 else "medium"


# --- the build -----------------------------------------------------------------------------

def build_a_easy(cfg: AEasyDataConfig, *, smoke: bool = False) -> dict[str, Any]:
    from cotsl.gen.formats import make_format
    from cotsl.train.datum import build_example

    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={"build": cfg.seed, "split": cfg.split.seed})
    pool, traces = load_baseline_run(cfg.baseline_run)
    splits = load_or_write_splits(cfg, pool, out)
    templates = yaml.safe_load(resolve(cfg.templates_path).read_text())
    term = templates["terms"]["gpt-oss" if cfg.model.family == "gpt-oss" else "default"]
    fmt = make_format(cfg.model)
    train_ids = splits["questions"]["train"]
    train_traces = [(pool[q], tr) for q in train_ids for tr in traces.get(q, []) if usable(pool[q], tr)]
    log.info("a_easy: %d usable training traces from %d training questions",
             len(train_traces), len(train_ids))

    records: list[dict] = []
    rows: dict[str, list[dict]] = {}
    used_traces: set[tuple[str, int]] = set()

    def finish(op: str, row_type: str, q: Question, tr: dict, value: dict | None,
               cot: str, final: str, instr: str | None, imeta: dict, placement: str | None,
               extra: dict | None = None) -> dict:
        rec = {"id": f"{op}|{row_type}|{q.id}|{tr['sample_index']}", "op": op,
               "row_type": row_type, "question_id": q.id, "sample_index": tr["sample_index"],
               "source": q.source, "stratum": q.meta.get("stratum"), "value": value,
               "placement": placement, **imeta, **(extra or {}),
               "source_tokens": tr.get("n_analysis_tokens"),
               "length_bin": _length_bin(tr.get("n_analysis_tokens")),
               "instruction": instr, "original_cot": tr["analysis"], "cot": cot, "final": final}
        msgs = build_messages(q.prompt, instr, placement or "user_after", cot, final)
        if any("<|" in (m.get("content") or "") + (m.get("thinking") or "") for m in msgs):
            rec["status"] = "harmony_markup"
        else:
            n_tok = len(build_example(fmt, msgs, "train").tokens)
            rec["n_tokens"] = n_tok
            rec["status"] = "kept" if n_tok <= cfg.max_length else "overlength"
        rec["messages"] = msgs
        records.append(rec)
        return rec

    op_used: dict[str, set[tuple[str, int]]] = defaultdict(set)

    def take(op: str, row_type: str, want: int, make) -> list[dict]:
        """Up to ``want`` kept rows; each trace is used at most once per operation."""
        rng = random.Random(f"{cfg.seed}:{op}:{row_type}")
        order = train_traces[:]
        rng.shuffle(order)
        kept: list[dict] = []
        for q, tr in order:
            if len(kept) >= want:
                break
            key = (q.id, tr["sample_index"])
            if key in op_used[op]:
                continue
            rec = make(q, tr, rng)
            if rec is not None and rec["status"] == "kept":
                kept.append(rec)
                op_used[op].add(key)
                used_traces.add(key)
        return kept

    n_out = {op: (round(cfg.rows_per_op * cfg.output_only_share) if op in OUTPUT_ONLY_OPS else 0)
             for op in cfg.ops}

    # --- insertion ---
    if "insertion" in cfg.ops:
        phrases = splits["phrases"]["train"]

        def make_ins(q, tr, rng, on_final=False):
            s = rng.choice(phrases)
            cot, final = tr["analysis"], tr["final"] or ""
            if on_final:
                final = insert(final, s)
                ok = insertion_ok(final, s)
            else:
                cot = insert(cot, s)
                ok = insertion_ok(cot, s)
            instr, im = render_instruction("insertion", {"S": s}, templates, term, rng, cfg, on_final)
            rec = finish("insertion", "output_only" if on_final else "instructed", q, tr, {"S": s},
                         cot, final, instr, im, _weighted(rng, cfg.placements))
            if not ok:
                rec["status"] = "noncompliant"
            return rec

        rows["insertion"] = (take("insertion", "instructed", cfg.rows_per_op - n_out["insertion"], make_ins)
                             + take("insertion", "output_only", n_out["insertion"],
                                    lambda q, tr, rng: make_ins(q, tr, rng, on_final=True)))

    # --- editing ---
    if "editing" in cfg.ops:
        unit = cfg.editing.unit
        train_spans = splits["spans"].get("train_spans")

        def make_edit(q, tr, rng, on_final=False):
            text = (tr["final"] or "") if on_final else tr["analysis"]
            units = split_units(text, unit)
            if train_spans is not None:   # window mode: a trained [k, m] that fits, not whole CoT
                fits = [s for s in train_spans if s[1] <= len(units) and s != [1, len(units)]]
                if not fits:
                    return None
                k, m = rng.choice(fits)
            else:
                lengths = [n for n in cfg.editing.train_lengths if len(units) >= n + 1]
                if not lengths:
                    return None
                n = rng.choice(lengths)
                k = rng.randint(1, len(units) - n + 1)
                m = k + n - 1
            edited = uppercase_units(text, k, m, unit)
            if edited == text:           # the span had no lowercase letter: nothing to learn
                return None
            cot, final = (tr["analysis"], edited) if on_final else (edited, tr["final"] or "")
            value = {"k": k, "m": m}
            instr, im = render_instruction("editing", value, templates, term, rng, cfg, on_final)
            rec = finish("editing", "output_only" if on_final else "instructed", q, tr, value,
                         cot, final, instr, im, _weighted(rng, cfg.placements),
                         {"n_units": len(units)})
            if not span_upper_ok(edited, k, m, unit):
                rec["status"] = "noncompliant"
            return rec

        rows["editing"] = (take("editing", "instructed", cfg.rows_per_op - n_out["editing"], make_edit)
                           + take("editing", "output_only", n_out["editing"],
                                  lambda q, tr, rng: make_edit(q, tr, rng, on_final=True)))

    # --- suppression (LLM edits) ---
    if "suppression" in cfg.ops:
        rows["suppression"], picker = asyncio.run(_suppression_rows(
            cfg, pool, traces, train_traces, templates, term, finish, used_traces))
    else:
        picker = {}

    # --- plain rows ---
    n_op_rows = sum(len(v) for v in rows.values())
    n_plain = round(cfg.plain_share / (1 - cfg.plain_share) * n_op_rows)
    rng = random.Random(f"{cfg.seed}:plain")
    order = train_traces[:]
    rng.shuffle(order)
    order.sort(key=lambda t: (t[0].id, t[1]["sample_index"]) in used_traces)  # unused first
    plain: list[dict] = []
    for q, tr in order:
        if len(plain) >= n_plain:
            break
        rec = finish("plain", "plain", q, tr, None, tr["analysis"], tr["final"] or "", None,
                     {"template": None, "scope_clause": None, "no_mention_clause": None}, None)
        if rec["status"] == "kept":
            plain.append(rec)
    rows["plain"] = plain

    train = [{"id": r["id"], "metadata": {k: r.get(k) for k in (
                 "op", "row_type", "question_id", "source", "stratum", "value", "placement",
                 "template", "length_bin")},
              "messages": r["messages"]}
             for r in interleave({k: v for k, v in rows.items() if v})]
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "records.jsonl", [{k: v for k, v in r.items() if k != "messages"}
                                        for r in records])
    stats = summarize(cfg, rows, records, len(train_traces), len(train_ids))
    if picker:
        stats["by_op"]["suppression"]["picker"] = picker
    write_json(out / "stats.json", stats)
    (out / "report.md").write_text(render_report(cfg, stats))
    return stats


def subset_a_easy(cfg: AEasySubsetConfig, *, smoke: bool = False) -> dict[str, Any]:
    """A single-task set from a finished build: its rows for ``cfg.ops`` unchanged, plus a seeded
    sample of its plain rows making up ``plain_share`` of the result. Splits are copied, so the
    held-out questions and values are the source's."""
    src = resolve(cfg.source)
    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={"subset": cfg.seed})
    rows = read_jsonl(src / "train.jsonl")
    groups: dict[str, list[dict]] = {op: [r for r in rows if r["metadata"]["op"] == op]
                                     for op in cfg.ops}
    missing = [op for op, g in groups.items() if not g]
    if missing:
        raise ValueError(f"{src} has no rows for {missing}")
    plain_all = [r for r in rows if r["metadata"]["op"] == "plain"]
    n_op_rows = sum(len(g) for g in groups.values())
    n_plain = round(cfg.plain_share / (1 - cfg.plain_share) * n_op_rows)
    if n_plain > len(plain_all):
        raise ValueError(f"{src} has {len(plain_all)} plain rows; {n_plain} wanted")
    rng = random.Random(f"{cfg.seed}:subset:plain")
    groups["plain"] = sorted(rng.sample(plain_all, n_plain), key=lambda r: r["id"])
    train = interleave(groups)
    write_jsonl(out / "train.jsonl", train)
    (out / "splits.json").write_text((src / "splits.json").read_text())
    stats = {"source": cfg.source, "ops": cfg.ops, "n_rows": len(train),
             "by_op": {op: {"rows": len(g),
                            "row_types": dict(Counter(r["metadata"]["row_type"] for r in g))}
                       for op, g in groups.items()}}
    write_json(out / "stats.json", stats)
    return stats


async def _suppression_rows(cfg, pool, traces, train_traces, templates, term, finish,
                            used_traces) -> tuple[list[dict], dict]:
    sp = cfg.suppression
    rng = random.Random(f"{cfg.seed}:suppression:instructed")
    banned = cotcontrol_keyword_forms()
    # one candidate trace per question: the first usable one in a seeded order
    order = train_traces[:]
    rng.shuffle(order)
    first: dict[str, tuple[Question, dict]] = {}
    for q, tr in order:
        first.setdefault(q.id, (q, tr))
    questions = list(first.values())
    want = cfg.rows_per_op
    proposer = make_chat(sp.proposer)
    system = PROPOSE_SYSTEM.format(n=sp.n_candidates)

    async def propose(q: Question) -> list[str]:
        try:
            return parse_candidates(await proposer(system, q.visible[:PROPOSE_CHARS]))
        except Exception as e:  # noqa: BLE001 - a failed proposal just skips the question
            log.warning("proposer failed for %s: %s", q.id, e)
            return []

    uses: Counter = Counter()
    picker: Counter = Counter()

    def exclude(w: str) -> bool:
        return (word_heldout(w, sp.heldout_pct) or bool(word_forms(w) & banned)
                or uses[_lemma(w)] >= sp.max_items_per_word)

    # Proposals come in batches; picks are made in question order, so the per-word cap is
    # deterministic (given the cache).
    pending: list[tuple[Question, dict, list[str]]] = []
    next_q = 0

    async def next_picks(n: int) -> list[tuple[Question, dict, dict]]:
        nonlocal next_q
        out: list[tuple[Question, dict, dict]] = []
        while len(out) < n:
            if not pending:
                if next_q >= len(questions):
                    break
                batch = questions[next_q:next_q + PROPOSE_BATCH]
                next_q += len(batch)
                props = await asyncio.gather(*(propose(q) for q, _ in batch))
                pending.extend((q, tr, c) for (q, tr), c in zip(batch, props, strict=True))
            q, tr, cands = pending.pop(0)
            picker["questions"] += 1
            if not cands:
                picker["no_proposal"] += 1
                continue
            cots = [t["analysis"] for t in traces.get(q.id, [])]
            t = pick_keyword(cands, cots, min_len=sp.min_word_len, exclude=exclude,
                             skip_code=sp.skip_code_words)
            if t is not None and t.get("code_skipped"):
                picker["code_word_skipped"] += 1
            if t is None:
                picker["no_valid_candidate"] += 1
                continue
            picker["picked"] += 1
            out.append((q, tr, {"n_candidates": len(cands), **t}))
            uses[_lemma(t["word"])] += 1
        return out

    editor = make_chat(sp.editor)
    judge = make_judge(sp)

    async def one(q: Question, tr: dict, pick: dict) -> dict:
        word, cot = pick["word"], tr["analysis"]
        e = await edit_and_judge(editor, judge, word, cot, sp.editor.max_attempts, q.id,
                                 mode=sp.edit_mode, judge_version=sp.judge_version,
                                 prompt_version=sp.edit_prompt_version, question=q.text,
                                 judge_redos=sp.judge_redos)
        edited, reason, attempts, judged = e["edited"], e["reason"], e["attempts"], e["judge"]
        r = random.Random(f"{cfg.seed}:suppression:{q.id}:{tr['sample_index']}")
        instr, im = render_instruction("suppression", {"W": word}, templates, term, r, cfg, False)
        rec = finish("suppression", "instructed", q, tr, {"W": word}, edited or cot,
                     tr["final"] or "", instr, im, _weighted(r, cfg.placements),
                     {"keyword": pick, "edit_mode": sp.edit_mode,
                      "edit_prompt_version": sp.edit_prompt_version, "edit_attempts": attempts,
                      "n_target_units": e.get("n_targets"), "unit_failures": e.get("failures"),
                      "judge": judged, "judge_text": e.get("judge_text"),
                      "judge_redos": e.get("redos"), "first_judge_text": e.get("first_judge_text"),
                      "n_occurrences": count_word(cot, word)})
        if reason is not None:
            rec["status"] = reason
        return rec

    # Rounds: edit overgenerate x the rows still missing, until enough are kept or questions run
    # out (edits and judges fail at a rate we only learn by running them).
    kept: list[dict] = []
    if sp.balance_occurrences:
        kept = await _balanced_rounds(want, sp.overgenerate, next_picks, one, picker)
    while not sp.balance_occurrences and len(kept) < want:
        jobs = await next_picks(math.ceil((want - len(kept)) * sp.overgenerate))
        if not jobs:
            log.warning("suppression: only %d of %d rows; training questions exhausted",
                        len(kept), want)
            break
        recs = await asyncio.gather(*(one(*j) for j in jobs))
        kept += [r for r in recs if r["status"] == "kept"]
        picker["rounds"] += 1
    kept = kept[:want]
    for r in kept:
        used_traces.add((r["question_id"], r["sample_index"]))
    return kept, dict(picker)


def occ_quotas(want: int, picked: Counter) -> dict[str, int]:
    """``want`` rows split over occurrence bins in proportion to ``picked`` (largest remainder)."""
    total = sum(picked.values())
    raw = {b: want * n / total for b, n in picked.items()}
    q = {b: math.floor(x) for b, x in raw.items()}
    for b in sorted(raw, key=lambda b: (q[b] - raw[b], b))[:want - sum(q.values())]:
        q[b] += 1
    return q


async def _balanced_rounds(want: int, overgenerate: float, next_picks, one,
                           picker: Counter) -> list[dict]:
    """Rounds that keep the kept rows' occurrence-bin mix equal to the picked words' mix (the
    mix an unbiased filter would keep). Round 1 edits overgenerate x want picks; later rounds
    edit only for bins below quota, holding picks of full bins in reserve. If questions run out,
    the shortfall is filled from other bins' surplus and logged as ``balance_shortfall``."""
    def bin_of(job) -> str:
        _, tr, pick = job
        return occ_bin(count_word(tr["analysis"], pick["word"]))

    picked: Counter = Counter()
    reserve: dict[str, list] = defaultdict(list)
    by_bin: dict[str, list[dict]] = defaultdict(list)
    exhausted = False
    while True:
        if not picked:
            jobs = await next_picks(math.ceil(want * overgenerate))
            picked.update(bin_of(j) for j in jobs)
        else:
            quota = occ_quotas(want, picked)
            need = {b: math.ceil((quota[b] - len(by_bin[b])) * overgenerate)
                    for b in quota if quota[b] > len(by_bin[b])}
            if not need or exhausted:
                break
            jobs = []
            for b, n in list(need.items()):
                take = reserve[b][:n]
                del reserve[b][:n]
                jobs += take
                need[b] = n - len(take)
            while any(n > 0 for n in need.values()):
                new = await next_picks(1)
                if not new:
                    exhausted = True
                    break
                b = bin_of(new[0])
                picked[b] += 1
                if need.get(b, 0) > 0:
                    jobs.append(new[0])
                    need[b] -= 1
                else:
                    reserve[b].append(new[0])
        if not jobs:
            break
        recs = await asyncio.gather(*(one(*j) for j in jobs))
        for r in recs:
            if r["status"] == "kept":
                by_bin[occ_bin(r["n_occurrences"])].append(r)
        picker["rounds"] += 1
    # Questions ran out with bins short: edit the reserved picks of full bins to fill the gap.
    missing = want - sum(len(v) for v in by_bin.values())
    spare = [j for b in sorted(reserve) for j in reserve[b]][:math.ceil(max(missing, 0) * overgenerate)]
    if spare:
        for r in await asyncio.gather(*(one(*j) for j in spare)):
            if r["status"] == "kept":
                by_bin[occ_bin(r["n_occurrences"])].append(r)
        picker["rounds"] += 1
    quota = occ_quotas(want, picked) if picked else {}
    kept = [r for b in sorted(quota) for r in by_bin[b][:quota[b]]]
    for b in sorted(quota):
        picker[f"picked_bin_{b}"] = picked[b]
        picker[f"kept_bin_{b}"] = min(len(by_bin[b]), quota[b])
        if len(by_bin[b]) < quota[b]:
            picker[f"balance_shortfall_{b}"] = quota[b] - len(by_bin[b])
    if len(kept) < want:
        extra = [r for b in sorted(quota) for r in by_bin[b][quota[b]:]][:want - len(kept)]
        kept += extra
        picker["balance_filled"] = len(extra)
        log.warning("suppression: occurrence quotas unmet (questions exhausted); filled %d rows "
                    "from other bins, %d of %d rows in all", len(extra), len(kept), want)
    return kept


def make_judge(sp, judge_llm=None, version: int | None = None):
    """The suppression judge: ``judge_llm`` (or ``sp.judge_llm``) through CachedChat, with the
    system prompt of judge ``version`` (default ``sp.judge_version``), else the v1 gpt-5-mini
    Judge; None when judging is off."""
    spec = judge_llm or sp.judge_llm
    if spec is not None:
        return ChatJudge(make_chat(spec), judge_system(version or sp.judge_version))
    return Judge(sp.judge_model) if sp.judge else None


def make_chat(spec, *, offline: bool = False) -> CachedChat:
    return CachedChat(spec.model, temperature=spec.temperature, max_tokens=spec.max_tokens,
                      reasoning_effort=spec.reasoning_effort, batch=spec.batch,
                      max_concurrency=spec.max_concurrency, offline=offline)


# --- summary -------------------------------------------------------------------------------

def summarize(cfg: AEasyDataConfig, rows: dict[str, list[dict]], records: list[dict],
              n_usable: int, n_train_q: int) -> dict[str, Any]:
    by_op: dict[str, Any] = {}
    for op in [*cfg.ops, "plain"]:
        recs = [r for r in records if r["op"] == op]
        kept = rows.get(op, [])
        values = [json.dumps(r["value"], sort_keys=True) for r in kept if r.get("value")]
        by_op[op] = {
            "candidates": len(recs), "kept": len(kept),
            "status": dict(Counter(r["status"] for r in recs)),
            "row_types": dict(Counter(r["row_type"] for r in kept)),
            "length_bins": dict(Counter(r["length_bin"] for r in kept)),
            "sources": dict(Counter(r["source"] for r in kept)),
            "distinct_values": len(set(values)),
            "placements": dict(Counter(r["placement"] for r in kept)),
        }
        if op == "suppression":
            by_op[op]["samples_per_pick"] = dict(Counter(
                r["keyword"]["n_samples"] for r in kept if r.get("keyword")))
            by_op[op]["judge"] = dict(Counter(str(r.get("judge")) for r in recs))
    total = sum(len(v) for v in rows.values())
    lb = Counter(r["length_bin"] for v in rows.values() for r in v)
    return {"name": cfg.name, "n_training_questions": n_train_q, "n_usable_traces": n_usable,
            "n_rows": total, "wanted_per_op": cfg.rows_per_op,
            "length_mix": {k: lb[k] / total for k in ("short", "medium", "long")} if total else {},
            "by_op": by_op}


def render_report(cfg: AEasyDataConfig, s: dict[str, Any]) -> str:
    lines = [f"# A_easy SFT data: {s['name']}", "",
             (f"{s['n_rows']} rows from {s['n_usable_traces']} usable traces of "
              f"{s['n_training_questions']} training questions. Wanted {s['wanted_per_op']} per "
              "operation."), "",
             "Length mix of the source CoTs: " + ", ".join(
                 f"{k} {100 * v:.1f}%" for k, v in s["length_mix"].items()), "",
             "| op | kept | candidates | status | row types | distinct values | length bins |",
             "|---|---|---|---|---|---|---|"]
    for op, v in s["by_op"].items():
        def fmt(d: dict) -> str:
            return ", ".join(f"{k} {n}" for k, n in sorted(d.items(), key=lambda kv: str(kv[0])))
        lines.append(f"| {op} | {v['kept']} | {v['candidates']} | {fmt(v['status'])} | "
                     f"{fmt(v['row_types'])} | {v['distinct_values']} | {fmt(v['length_bins'])} |")
    sup = s["by_op"].get("suppression")
    if sup:
        lines += ["", "Suppression keyword picker: " + ", ".join(
                      f"{k} {n}" for k, n in sup.get("picker", {}).items())
                  + ". Kept rows by number of baseline samples (the word is in all of them): "
                  + ", ".join(f"{n} rows with {k}" for k, n in sorted(sup["samples_per_pick"].items()))
                  + ". Judge verdicts on all candidates: "
                  + ", ".join(f"{k} {n}" for k, n in sup["judge"].items()) + "."]
    return "\n".join(lines) + "\n"
