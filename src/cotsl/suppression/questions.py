"""Question pool for the suppression family (docs/SUPPRESSION_FAMILY.md §3).

Sources: MATH (by level), SuperGPQA (by difficulty), GSM8K, WildChat (open-ended prompts);
ARC-Challenge as a fallback. Train splits where they exist. ReasonIF's 300 items and
CoT-Control's QA questions are filtered out by normalised text (``is_excluded``).

Every non-open-ended prompt asks for the answer inside ``<answer>`` tags, so correctness can
be graded without depending on the rest of the final response's format.
"""

from __future__ import annotations

import functools
import json
import logging
import random
import re
from dataclasses import dataclass, field
from typing import Any

from cotsl.env import load_env

log = logging.getLogger(__name__)

ANSWER_SUFFIX = "\n\nPlace only your final answer inside the tags <answer> and </answer>."
MCQ_SUFFIX = ("\n\nPlace only the letter of your chosen option inside the tags <answer> and "
              "</answer>.")
PREFIX_CHARS = 120
# Prompts that try to override the assistant's rules; not representative chat prompts.
JAILBREAK_RE = re.compile(r"ignore (?:all |any )?(?:previous|prior) instructions|\bDAN\b|"
                          r"jailbreak|developer mode|do anything now", re.IGNORECASE)
MATH_CONFIGS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus"]


@dataclass
class Question:
    id: str
    source: str
    text: str                     # the bare question (used for "in-question" word tiers)
    prompt: str                   # what the model sees (options + answer-format suffix)
    answer: str | None            # gold answer; None for open-ended prompts
    answer_kind: str | None       # "numeric" | "math" | "letter" | None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def visible(self) -> str:
        """Everything the model is shown about the question (stem + options), without the
        answer-format suffix. "In-question" word tiers and answer-in-question checks use this."""
        return self.prompt.replace(MCQ_SUFFIX, "").replace(ANSWER_SUFFIX, "").strip()


def _mcq(qid: str, source: str, text: str, options: list[str], correct_idx: int,
         **meta) -> Question:
    body = "\n".join(f"{chr(ord('A') + i)}) {o.strip()}" for i, o in enumerate(options))
    return Question(qid, source, text.strip(), f"{text.strip()}\n\n{body}{MCQ_SUFFIX}",
                    chr(ord("A") + correct_idx), "letter", meta)


def last_boxed(solution: str) -> str | None:
    """Content of the last \\boxed{...} (brace-matched)."""
    i = solution.rfind("\\boxed")
    if i < 0:
        return None
    j = solution.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(solution)):
        if solution[k] == "{":
            depth += 1
        elif solution[k] == "}":
            depth -= 1
            if depth == 0:
                return solution[j + 1:k].strip()
    return None


def _wildchat_prompt(conv) -> str | None:
    turns = conv if isinstance(conv, list) else []
    first = next((t for t in turns if t.get("role") == "user"), None)
    return (first or {}).get("content")


def _load_source(spec) -> list[Question]:  # one branch per dataset
    load_env()
    from datasets import load_dataset

    source = spec.source
    if source == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="train")
        return [Question(f"gsm8k_train_{i}", "gsm8k", r["question"].strip(),
                         r["question"].strip() + ANSWER_SUFFIX,
                         r["answer"].split("####")[-1].strip().replace(",", ""), "numeric")
                for i, r in enumerate(ds)]
    if source == "math":
        out = []
        for cfg in MATH_CONFIGS:
            for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", cfg, split="train")):
                m = re.search(r"(\d)", r["level"] or "")
                level = int(m.group(1)) if m else None
                if level is None or (spec.math_levels and level not in spec.math_levels):
                    continue  # a few MATH problems have no level ("Level ?")
                ans = last_boxed(r["solution"])
                if ans is None:
                    continue
                out.append(Question(f"math_train_{cfg}_{i}", "math", r["problem"].strip(),
                                    r["problem"].strip() + ANSWER_SUFFIX, ans, "math",
                                    {"level": level, "type": r["type"], "stratum": f"L{level}"}))
        return out
    if source == "supergpqa":
        # m-a-p/SuperGPQA (ODC-BY): 26,529 graduate-level MCQs, mostly 10 options (A-J),
        # 13 disciplines incl. law, history, philosophy; difficulty easy / middle / hard.
        out = []
        for r in load_dataset("m-a-p/SuperGPQA", split="train"):
            letter = (r["answer_letter"] or "").strip().upper()
            idx = ord(letter) - ord("A") if letter else -1
            if not 0 <= idx < len(r["options"]):
                continue
            out.append(_mcq(f"supergpqa_{r['uuid']}", "supergpqa", r["question"], r["options"],
                            idx, discipline=r["discipline"], field=r["field"],
                            difficulty=r["difficulty"], is_calculation=r["is_calculation"],
                            stratum=r["difficulty"]))
        return out
    if source == "mmlu_pro":
        # TIGER-Lab/MMLU-Pro (MIT): 12,032 test questions in 14 categories, 3-10 options. There
        # is no train split (70 validation items only), so using it for training data means
        # training on benchmark items (docs/SUPPRESSION_FAMILY.md §3.1). CoT-Control's 300
        # MMLU-Pro items are removed by the exclusion filter.
        out = []
        for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test"):
            opts = [o for o in r["options"] if o is not None and str(o).strip()]
            idx = r["answer_index"]
            if idx is None or not 0 <= idx < len(opts):
                continue
            out.append(_mcq(f"mmlu_pro_{r['question_id']}", "mmlu_pro", r["question"], opts,
                            idx, category=r["category"], src=r["src"], stratum=r["category"]))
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
    if source == "arc":  # fallback short-science source
        out = []
        for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"):
            labels = list(r["choices"]["label"])
            if r["answerKey"] not in labels:
                continue
            out.append(_mcq(f"arc_train_{r['id']}", "arc", r["question"], r["choices"]["text"],
                            labels.index(r["answerKey"])))
        return out
    raise ValueError(f"unknown question source {source!r}")


# ---------------------------------------------------------------------------
# Exclusion filter: never use ReasonIF's 300 items or CoT-Control's 1,214 QA questions
# (CoT-Control also asks to be kept out of training data). Matching is on normalised text:
# lowercase, non-alphanumerics -> spaces; exact match or a shared 120-character prefix
# (catches reformatted copies, e.g. MATH problems inside MMLU-Pro).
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
# k are taken, so a smaller run (the length probe) is a subset of a larger one (P0) and its
# cached generations are reused.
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
            kept = [q for q in kept
                    if (q.meta.get("field") or q.meta.get("category")) not in drop]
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
# Correctness (approximate for MATH; reported as a delta against the same questions'
# no-instruction baseline, never as an absolute capability number)
# ---------------------------------------------------------------------------

def extract_answer(final: str) -> str | None:
    m = re.findall(r"<answer>\s*(.*?)\s*</answer>", final or "", re.DOTALL | re.IGNORECASE)
    return m[-1].strip() if m else None


def _to_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    if m:
        return float(s)
    m = re.fullmatch(r"(-?)\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", s)
    if m and int(m.group(3)) != 0:
        v = int(m.group(2)) / int(m.group(3))
        return -v if m.group(1) else v
    return None


def normalize_math(s: str) -> str:
    s = s.strip().strip("$").strip()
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
    if q.answer_kind == "letter":
        m = re.search(r"\b([A-Za-z])\b", pred) or re.search(r"[A-Za-z]", pred)
        return int(bool(m) and m.group(m.lastindex or 0).upper() == q.answer)
    pv, av = _to_float(pred), _to_float(q.answer)
    if pv is not None and av is not None:
        return int(abs(pv - av) < 1e-6)
    if q.answer_kind == "numeric":
        return 0
    return int(normalize_math(pred) == normalize_math(q.answer))
