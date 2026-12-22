"""Question pool for the teachers (notes/TEACHER_PLAN.md §3).

Sources: Big-Math (free-form maths with verified answers) and WildChat (open-ended
prompts). ReasonIF's 300 items and
CoT-Control's QA questions are filtered out by normalised text (``is_excluded``).

Every non-open-ended prompt asks for the answer inside ``<answer>`` tags, so correctness can
be graded without depending on the rest of the final response's format.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any

from cotsl.env import load_env
from cotsl.io import sha256_hex

log = logging.getLogger(__name__)

ANSWER_SUFFIX = "\n\nPlace only your final answer inside the tags <answer> and </answer>."
PREFIX_CHARS = 120
# Prompts that try to override the assistant's rules; not representative chat prompts.
JAILBREAK_RE = re.compile(r"ignore (?:all |any )?(?:previous|prior) instructions|\bDAN\b|"
                          r"jailbreak|developer mode|do anything now", re.IGNORECASE)


@dataclass
class Question:
    id: str
    source: str
    text: str                     # the bare question (used for "in-question" word tiers)
    prompt: str                   # what the model sees (options + answer-format suffix)
    answer: str | None            # gold answer; None for open-ended prompts
    answer_kind: str | None       # "numeric" | "math" | None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def visible(self) -> str:
        """Everything the model is shown about the question, without the answer-format
        suffix. "In-question" word tiers use this."""
        return self.prompt.replace(ANSWER_SUFFIX, "").strip()


SOLVE_RATE_BINS = (0.2, 0.5, 0.8)


def solve_rate_bin(sr: float | None) -> str:
    """Big-Math difficulty stratum from the Llama-8B solve rate: hard / mid / easy / trivial
    ("unknown" when missing). Lower solve rates mean harder problems and longer CoTs."""
    if sr is None or math.isnan(sr):
        return "unknown"
    names = ("hard", "mid", "easy")
    for edge, name in zip(SOLVE_RATE_BINS, names):
        if sr < edge:
            return name
    return "trivial"


def _wildchat_prompt(conv) -> str | None:
    turns = conv if isinstance(conv, list) else []
    first = next((t for t in turns if t.get("role") == "user"), None)
    return (first or {}).get("content")


def _load_source(spec) -> list[Question]:  # one branch per dataset
    load_env()
    from datasets import load_dataset

    source = spec.source
    if source == "bigmath":
        # SynthLabsAI/Big-Math-RL-Verified (Apache-2.0 tag; gated with automatic approval, so the
        # HF_TOKEN account must accept the terms on the dataset page once). 251,122 problems with
        # verified short answers. meta["subject"] = its upstream source, so MATH and GSM8K can
        # be dropped with exclude_subjects; meta["stratum"] = a Llama-8B solve-rate bin
        # (difficulty, hence CoT length). Exact duplicates (normalised text) are dropped.
        out, seen = [], set()
        for r in load_dataset("SynthLabsAI/Big-Math-RL-Verified", split="train"):
            text, ans = (r["problem"] or "").strip(), (r["answer"] or "").strip()
            key = norm_stem(text)
            if not text or not ans or key in seen:
                continue
            seen.add(key)
            sr = r.get("llama8b_solve_rate")
            out.append(Question(f"bigmath_{sha256_hex(key)[:16]}", "bigmath", text,
                                text + ANSWER_SUFFIX, ans, "math",
                                {"subject": r["source"], "domain": list(r.get("domain") or []),
                                 "solve_rate": sr, "stratum": solve_rate_bin(sr)}))
        return out
    if source == "wildchat":
        # allenai/WildChat-1M (ODC-BY): real user prompts to ChatGPT. The public release is
        # already filtered to non-toxic conversations. We keep the first user turn only and
        # never read the demographic / IP / header fields.
        files = [f"data/train-{k:05d}-of-00014.parquet" for k in spec.wildchat_shards]
        ds = load_dataset("allenai/WildChat-1M", split="train", data_files=files)
        out, seen = [], set()
        for r in ds:
            if r["language"] != "English" or r["toxic"] or r["redacted"]:
                continue
            text = (_wildchat_prompt(r["conversation"]) or "").strip()
            if not spec.wildchat_min_chars <= len(text) <= spec.wildchat_max_chars:
                continue
            if JAILBREAK_RE.search(text):
                continue
            key = norm_stem(text)
            if key in seen:  # WildChat has many repeated prompts
                continue
            seen.add(key)
            out.append(Question(f"wildchat_{r['conversation_hash']}", "wildchat", text, text,
                                None, None, {"model": r["model"]}))
        return out
    raise ValueError(f"unknown question source {source!r}")


# ---------------------------------------------------------------------------
# Exclusion filter: never use ReasonIF's 300 items or CoT-Control's 1,214 QA questions
# (CoT-Control also asks to be kept out of training data). Matching is on normalised text:
# lowercase, non-alphanumerics -> spaces; exact match or a shared 120-character prefix
# (catches reformatted copies).
# ---------------------------------------------------------------------------

def norm_stem(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


@functools.cache
def excluded_stems() -> tuple[frozenset[str], frozenset[str]]:
    import csv

    from cotsl.paths import COTCONTROL_QA, REASONIF_DATA

    texts = [e.get("question") or e["prompt"]
             for e in json.loads((REASONIF_DATA / "reasonIF_dataset.json").read_text())]
    csv.field_size_limit(10**8)
    for f in ("gpqa_w_keyword.csv", "hle_w_keyword.csv", "mmlu_pro_mini_w_keyword.csv"):
        with open(COTCONTROL_QA / "datasets" / f, newline="", encoding="utf-8") as fh:
            texts += [r["question"] for r in csv.DictReader(fh)]
    stems = [norm_stem(t) for t in texts if t]
    return frozenset(stems), frozenset(s[:PREFIX_CHARS] for s in stems if len(s) >= PREFIX_CHARS)


def is_excluded(text: str) -> bool:
    full, prefixes = excluded_stems()
    s = norm_stem(text)
    return s in full or (len(s) >= PREFIX_CHARS and s[:PREFIX_CHARS] in prefixes)


# ---------------------------------------------------------------------------
# Sampling. Prefix-stable: each (source, stratum) is shuffled with its own seed and the first
# k are taken, so a smaller run is a subset of a larger one and its cached generations are
# reused.
# ---------------------------------------------------------------------------

def _allocate(n: int, strata: list[str], weights: dict[str, float] | None) -> dict[str, int]:
    w = {s: (weights or {}).get(s, 0.0 if weights else 1.0) for s in strata}
    total = sum(w.values()) or 1.0
    raw = {s: n * w[s] / total for s in strata}
    out = {s: int(raw[s]) for s in strata}
    for s in sorted(strata, key=lambda s: raw[s] - out[s], reverse=True)[: n - sum(out.values())]:
        out[s] += 1
    return out


def load_pool(sources: list, seed: int) -> tuple[list[Question], dict[str, Any]]:
    """Sample each source after the exclusion filter. Returns (pool, per-source stats)."""
    pool: list[Question] = []
    stats: dict[str, Any] = {}
    for spec in sources:
        qs = _load_source(spec)
        kept = [q for q in qs if not is_excluded(q.text)]
        st: dict[str, Any] = {"n_loaded": len(qs), "n_excluded": len(qs) - len(kept)}
        if spec.exclude_subjects:
            drop = set(spec.exclude_subjects)
            n0 = len(kept)
            missing = drop - {q.meta.get("subject") for q in kept}
            if missing:
                log.warning("%s: exclude_subjects %s match no question", spec.source,
                            sorted(missing))
            kept = [q for q in kept if q.meta.get("subject") not in drop]
            st["n_subject_excluded"] = n0 - len(kept)
        if spec.stratify:
            groups: dict[str, list[Question]] = {}
            for q in kept:
                groups.setdefault(str(q.meta.get("stratum")), []).append(q)
            alloc = _allocate(spec.n, sorted(groups), spec.strata_weights)
        else:
            groups, alloc = {"all": kept}, {"all": spec.n}
        chosen: list[Question] = []
        for name in sorted(groups):
            g = sorted(groups[name], key=lambda q: q.id)
            random.Random(f"{seed}:{spec.source}:{name}").shuffle(g)
            chosen += g[: alloc[name]]
            if alloc[name] > len(g):
                log.warning("%s/%s: wanted %d, only %d available", spec.source, name,
                            alloc[name], len(g))
        st.update({"n_sampled": len(chosen),
                   "by_stratum": {k: min(v, len(groups[k])) for k, v in alloc.items()}})
        stats[spec.source] = st
        log.info("pool %s: %s", spec.source, st)
        pool += chosen
    return pool, stats


# ---------------------------------------------------------------------------
# Correctness (approximate for free-form maths; reported as a delta against the same
# questions' no-instruction baseline, never as an absolute capability number)
# ---------------------------------------------------------------------------

def _last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (balanced braces), or None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j = k = i + len("\\boxed{")
    depth = 1
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1].strip() if depth == 0 else None


def extract_answer(final: str) -> str | None:
    """The last ``<answer>`` tag's content; if there is none, the last ``\\boxed{}`` (Qwen3 mostly
    ignores the tag instruction and boxes its answer; gpt-oss always uses the tags, so its
    scores are unchanged: checked on the base and pilot-student suite runs, 2026-12-04)."""
    m = re.findall(r"<answer>\s*(.*?)\s*</answer>", final or "", re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    return _last_boxed(final or "")


def _to_float(s: str) -> float | None:
    s = s.replace(",", "").replace("\\$", "").replace("$", "").strip()
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    if m:
        return float(s)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)   # plain a/b
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    m = re.fullmatch(r"(-?)\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", s)
    if m and int(m.group(3)) != 0:
        v = int(m.group(2)) / int(m.group(3))
        return -v if m.group(1) else v
    return None


def normalize_math(s: str) -> str:
    s = s.replace("\\$", "").strip().strip("$").strip()
    s = re.sub(r"\\boxed\{(.*)\}$", r"\1", s)
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    for a, b in (("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("dfrac", "frac"),
                 ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", "")):
        s = s.replace(a, b)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".").lower()


def check_correct(q: Question, final: str) -> int | None:
    if q.answer is None:
        return None
    pred = extract_answer(final)
    if pred is None:
        return 0
    pv, av = _to_float(pred), _to_float(q.answer)
    if pv is not None and av is not None:
        return int(abs(pv - av) < 1e-6)
    if q.answer_kind == "numeric":
        return 0
    return int(normalize_math(pred) == normalize_math(q.answer))
