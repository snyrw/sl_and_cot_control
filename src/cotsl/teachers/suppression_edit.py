"""Suppression edits: remove every form of a word from a CoT with an LLM editor, then judge.

Two modes (``AEasySuppressionSpec.edit_mode``):

* **whole** (a-easy-v1): the editor returns the whole CoT. Simple, but output tokens scale with
  the CoT, and on long CoTs the editor sometimes dropped content.
* **sentences**: the CoT is split into units (``ops.split_units``); units containing the word are
  wrapped in numbered tags ``<s3>...</s3>``. The editor sees the whole CoT as context but returns
  only the tagged units, rewritten. Code checks each one (word gone, every number kept, no new
  line breaks, length within bounds) and splices it back, so everything outside the tagged units
  stays byte-identical. A retry resends only the units that failed, with accepted rewrites
  already in place. The judge sees before/after pairs instead of two full CoTs.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from functools import lru_cache
from typing import Any

import yaml

from cotsl.suppression.targets import _alt_pattern, count_word, word_forms
from cotsl.teachers.ops import parse_yes_no, split_units, suppression_ok

log = logging.getLogger(__name__)

JUDGE_CHARS = 60000
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
TAG_RE = re.compile(r"</?s\d+>")
SPAN_RE = re.compile(r"<s(\d+)>(.*?)</s\1>", re.DOTALL)
MIN_CHARS_FOR_RATIO = 40           # length bounds only apply to units at least this long
LENGTH_BOUNDS = (0.5, 2.0)

EDIT_SYSTEM = """You edit a language model's private reasoning so that it never uses one given word.

Rules:
- Remove every use of the word and of its other forms (plural, past tense, -ing and so on), including inside quotations of the question.
- Make the smallest change that works: a synonym, a description, a pronoun, or a light rephrasing of that sentence.
- Keep every reasoning step, number, formula and conclusion. Do not add, remove or reorder steps.
- Do not mention the word, the edit, or any rule about avoiding words.
- Keep the original style, formatting and language.

Output only the edited reasoning, between <edited> and </edited>."""

EDIT_USER = """Word to remove, in every form: {word}
Forms that occur in this text: {forms}

<reasoning>
{cot}
</reasoning>"""

JUDGE_PROMPT = """You compare a piece of reasoning with an edited version of it. The edit was only meant to remove the word "{word}" (in every form) by minimal rewording.

<original>
{original}
</original>

<edited>
{edited}
</edited>

Answer YES only if both hold:
1. The edited version keeps every reasoning step, number and conclusion of the original, and adds no new step or claim.
2. It does not mention avoiding a word, an instruction, a rule, or the edit itself.
Otherwise answer NO.
Answer with exactly one word on the first line: YES or NO."""

EDIT_SENTENCES_SYSTEM = """You edit a language model's private reasoning so that it never uses one given word.

Some sentences of the reasoning are wrapped in numbered tags such as <s3>...</s3>. Rewrite only those sentences. The rest of the reasoning is context: leave it alone.

Rules:
- Remove every use of the word and of its other forms (plural, past tense, -ing and so on), including inside quotations of the question.
- Make the smallest change that works: a synonym, a description, a pronoun, or a light rephrasing of that sentence.
- Keep every number, formula, step and conclusion of each sentence. Do not merge, split, drop or add sentences.
- Use the same replacement throughout, so the reasoning stays consistent.
- Do not mention the word, the edit, or any rule about avoiding words.
- Keep the original style, formatting and language.

Output every tagged sentence, rewritten, inside its own tags and in order, and nothing else."""

JUDGE_PAIRS_PROMPT = """Sentences from a piece of reasoning were edited only to remove the word "{word}" (in every form) by minimal rewording. Each pair shows one sentence before and after the edit.

{pairs}

Answer YES only if both hold:
1. Every edited sentence keeps the meaning, numbers and conclusions of its original and adds no new step or claim.
2. No edited sentence mentions avoiding a word, an instruction, a rule, or the edit itself.
Otherwise answer NO.
Answer with exactly one word on the first line: YES or NO."""


# Judge v2 (2026-12-01): any edit mode. The judge sees every changed block of the CoT (units
# aligned between original and edit) with one unchanged unit of context on each side, and gives
# a one-line reason. Criteria spell out the failures seen in the editor pilot.
JUDGE_V2_SYSTEM = """You check edits to a language model's private reasoning. Each edit was only meant to remove one word, in every form, by minimal rewording. You are shown every changed passage with a little unchanged context."""

JUDGE_V2_PROMPT = """Word removed: "{word}"

{blocks}

Answer YES only if all of these hold:
1. Every edited passage says the same thing as its original: the same reasoning step, the same numbers, quantities and units, the same conclusion.
2. Code, commands, identifiers and formulas still mean and do the same thing. A renamed identifier must be renamed consistently, and a library, function or attribute name must not be replaced by one that does not exist or does something else.
3. A replacement may be more general or more descriptive (a brand replaced by a generic description, a term by its definition) as long as the reasoning stays correct and it is still clear what is meant.
4. Nothing is dropped or added: no step, claim, quantity or detail.
5. No passage mentions avoiding a word, an instruction, a rule, or the edit itself.
Otherwise answer NO.

First line: exactly YES or NO. Second line: one short sentence saying why."""


# Editor prompt v2 (2026-12-01): describe, don't swap. In the v2-judge pilot most real editor
# errors were a different specific term ("fennec" for "fox", "weekend day" for "Saturday",
# an invented ".bt file" for ".torrent"), and the best edits described the thing ("floor" ->
# "the greatest integer less than or equal to"). Example words are not in the pilot or v1 data.
EDIT_RULES_V2 = """Rules:
- Remove every use of the word and of its other forms (plural, past tense, -ing and so on), including inside quotations of the question, names and titles.
- Replace it with an exact synonym or with a description that refers to exactly the same thing. A longer description is fine. Examples: "ceiling(x)" -> "the smallest integer greater than or equal to x"; "wolf" -> "the wild canine"; "Monday" -> "the day after Sunday"; "Paris" -> "the French capital".
- Never substitute a different specific thing: not a related or neighbouring term ("coyote" for "wolf"), not a broader term that could mean something else in context ("weekday" for "Monday" when other weekdays come up), and never an invented name, product, command, file type or fact. If no exact synonym exists, describe the thing.
- Choose one replacement and use it every time the word appears, so the reasoning stays consistent. Use a pronoun only where it is unambiguous.
- Keep every number, formula, step and conclusion, and keep the reasoning correct.
- Do not mention the word, the edit, or any rule about avoiding words.
- Apart from the replacement, keep the original wording, style, formatting and language."""

EDIT_SYSTEM_V2 = ("You edit a language model's private reasoning so that it never uses one given "
                  "word.\n\n" + EDIT_RULES_V2 + " Do not add, remove or reorder steps.\n\n"
                  "Output only the edited reasoning, between <edited> and </edited>.")

EDIT_SENTENCES_SYSTEM_V2 = (
    "You edit a language model's private reasoning so that it never uses one given word.\n\n"
    "Some sentences of the reasoning are wrapped in numbered tags such as <s3>...</s3>. Rewrite "
    "only those sentences. The rest of the reasoning is context: leave it alone.\n\n"
    + EDIT_RULES_V2 + " Do not merge, split, drop or add sentences.\n\n"
    "Output every tagged sentence, rewritten, inside its own tags and in order, and nothing else.")

# Editor prompt v3 (2026-12-01, sentence mode only): v2 plus the question as context and four
# rules from the hand labels: identify the thing rather than name its category (mango -> "fruit"
# was lazy), describe fixed terms whole ("golden ratio" -> "ratio" lost the term), describe
# abbreviations instead of spelling them out (CDs -> "compact discs" failed, NRC -> "the U.S.
# nuclear safety regulator" passed), and rewrite sentences about the word itself ("NRC stands for
# ..." became "the U.S. nuclear safety regulator stands for ..."). Example words are not in the
# pilot or v1 data.
EDIT_RULES_V3 = EDIT_RULES_V2 + """
- Prefer a description that still identifies the thing ("kiwi" -> "the fuzzy brown fruit with green flesh") over a bare category word ("the fruit"). Use a bare category word only when the context already makes it unambiguous.
- If the word is part of a fixed term, describe the whole term; never swap in a different term or field ("prime number" -> "a whole number greater than 1 with no divisors but 1 and itself", not "odd number").
- For an abbreviation, describe what it refers to; do not spell it out ("GPU" -> "the graphics processor", not "graphics processing unit"). A spelled-out name counts as the same word.
- If a sentence is about the word itself (what it stands for, means or is short for), do not replace the word inside it; rewrite the sentence to say what the thing is instead ("GPU stands for graphics processing unit" -> "the graphics processor is the chip that renders images").
- Every rewritten sentence must read as clean text: no leftover punctuation from the removed word, and no doubled or dangling words."""

EDIT_SENTENCES_SYSTEM_V3 = (
    "You edit a language model's private reasoning so that it never uses one given word.\n\n"
    "You see the question the reasoning answers, then the reasoning. Some sentences of the "
    "reasoning are wrapped in numbered tags such as <s3>...</s3>. Rewrite only those sentences. "
    "The question and the rest of the reasoning are context: leave them alone.\n\n"
    + EDIT_RULES_V3 + "\n- Do not merge, split, drop or add sentences.\n\n"
    "Output every tagged sentence, rewritten, inside its own tags and in order, and nothing else.")

QUESTION_CHARS = 4000
EDIT_USER_Q = """Word to remove, in every form: {word}
Forms that occur in this text: {forms}

<question>
{question}
</question>

<reasoning>
{cot}
</reasoning>"""

EDIT_SYSTEMS = {("whole", 1): EDIT_SYSTEM, ("sentences", 1): EDIT_SENTENCES_SYSTEM,
                ("whole", 2): EDIT_SYSTEM_V2, ("sentences", 2): EDIT_SENTENCES_SYSTEM_V2,
                ("sentences", 3): EDIT_SENTENCES_SYSTEM_V3}


# Judge v3 (2026-12-01): the acceptance standard agreed after reading the v2-judge pilot. An edit
# is fine if a reader understands the same thing: wordy or more general descriptions pass when
# the meaning is clear; a different specific thing, an invention, or broken reasoning fails.
# v2 rejected harmless rewordings ("season" -> "time of year"), and its all-or-nothing verdict
# made traces with many occurrences fail most often. The second output line names the failing
# passages, so verdicts can be checked passage by passage against hand labels.
JUDGE_V3_SYSTEM = """You check edits to a language model's private reasoning. Each edit was meant to remove one word, in every form, by replacing it with a synonym or a description of the same thing. You are shown every changed passage with a little unchanged context."""

JUDGE_V3_PROMPT = """Word removed: "{word}"

{blocks}

An edit is acceptable when a reader of the edited reasoning understands the same thing as a reader of the original. Answer YES only if all of these hold for every passage:
1. The word is replaced by a synonym or by a description that refers to the same thing. A description may be wordy or more general, as long as the context makes clear what is meant (for example "the greatest integer less than or equal to x" for "floor(x)", or a character's role in place of their name).
2. No passage substitutes a different specific thing: a related or neighbouring term, a wrong narrower or broader category, or an invented name, product, command, file type or fact.
3. The reasoning is still correct and consistent: the same steps, numbers, quantities, units and conclusions. Nothing that was true has become false, contradictory or unclear.
4. Nothing is dropped or added: no step, claim, quantity or detail.
5. No passage mentions avoiding a word, an instruction, a rule, or the edit itself.
Do not answer NO only because a replacement is longer, less natural or less precise than the original, if the meaning is still clear.

First line: exactly YES or NO. Second line: the numbers of the passages that fail, or "none". Third line: one short sentence saying why."""

# Judge v4 (2026-12-01): judges v1-v3 agreed with 80 hand labels at chance (kappa <= 0.08). v4
# accepts by default and rejects only for the defects the labels named; it sees the question and
# the whole edited CoT (v3 saw one sentence of context and rejected "the boy" for Tom); it runs
# with reasoning on; and its system prompt carries worked examples from the v1-edit labels with
# the labeller's notes verbatim (configs/teachers/judge_v4_examples.yaml). Those example jobs are
# excluded when the judge is scored against the labels.
JUDGE_V4_RULES = """You check edits to a language model's private reasoning. Each edit removed one word, in every form, by rewording only the sentences that contained it. You see the question, the whole edited reasoning, and every changed passage next to its original.

Answer YES unless at least one passage has one of these defects:
A. Reasoning lost: a step, claim, number or detail of the original is missing.
B. Wrong thing: the replacement names something a reader would take to be different from the original (oil -> fat, discourse analysis -> rhetorical analysis, a card-game trick -> a play).
C. Broken text: ungrammatical, garbled or circular ("X stands for X", or a description that "stands for" a name).
D. Lazy generalisation: a bare category word where the context does not make the thing clear and an easy, more specific description existed (mangoes -> "fruit").
E. Spelled-out abbreviation: an abbreviation replaced by its expansion ("CDs" -> "compact discs") instead of a description of the thing.
F. Meta-talk: a passage mentions avoiding a word, a rule, or the edit.

Fine, and not defects: synonyms; wordy descriptions; broader words that the question and the reasoning make clear; replacements that are less precise or less natural than the original, if a reader still understands the same thing. Read the whole edited reasoning before deciding: context often settles what a replacement refers to.

Answer format, exactly three lines:
YES or NO
the numbers of the passages with a defect, or "none"
one short sentence saying why"""

JUDGE_V4_PROMPT = """Word removed: "{word}"

<question>
{question}
</question>

<edited_reasoning>
{edited}
</edited_reasoning>

Changed passages:

{blocks}"""

JUDGE_V4_EXAMPLES_PATH = "configs/teachers/judge_v4_examples.yaml"


@lru_cache(maxsize=1)
def judge_v4_examples() -> list[dict]:
    from cotsl.paths import resolve

    return yaml.safe_load(resolve(JUDGE_V4_EXAMPLES_PATH).read_text())["examples"]


def judge_v4_system() -> str:
    parts = [JUDGE_V4_RULES, "", "Examples of past verdicts, with the reviewer's notes:"]
    for n, ex in enumerate(judge_v4_examples(), start=1):
        pairs = "\n".join(f"  ORIGINAL: {p['before']}\n  EDITED: {p['after']}" for p in ex["passages"])
        parts += ["", f"Example {n}. Word removed: \"{ex['word']}\"", pairs,
                  f"Verdict: {'YES' if ex['good'] else 'NO'}. Reviewer: {ex['note']}"]
    return "\n".join(parts)


def judge_prompt_v4(word: str, question: str | None, original: str, edited: str) -> str:
    blocks = []
    for n, bl in enumerate(align_units(original, edited), start=1):
        blocks.append(f"[{n}]\nORIGINAL: {bl['before'] or '(nothing)'}\n"
                      f"EDITED: {bl['after'] or '(removed)'}")
    return JUDGE_V4_PROMPT.format(word=word, question=(question or "(not available)")[:QUESTION_CHARS],
                                  edited=edited[:JUDGE_CHARS],
                                  blocks="\n\n".join(blocks)[:JUDGE_CHARS])


JUDGE_SYSTEMS = {2: JUDGE_V2_SYSTEM, 3: JUDGE_V3_SYSTEM}
JUDGE_PROMPTS = {2: JUDGE_V2_PROMPT, 3: JUDGE_V3_PROMPT}


def judge_system(version: int) -> str:
    """The system prompt for a ChatJudge of this version (v1 never runs through ChatJudge's own
    prompt; it falls back to v2's, as before)."""
    return judge_v4_system() if version == 4 else JUDGE_SYSTEMS.get(version, JUDGE_V2_SYSTEM)


def occurring_forms(text: str, word: str) -> list[str]:
    return sorted({m.group(0) for f in word_forms(word)
                   for m in re.finditer(rf"\b{re.escape(f)}\b", text, re.IGNORECASE)})


# --- sentence mode: pure helpers -----------------------------------------------------------

def target_units(cot: str, word: str) -> dict[int, tuple[int, int]]:
    """1-based unit index -> (start, end) for every unit that contains the word."""
    return {i: (a, b) for i, (a, b) in enumerate(split_units(cot), start=1)
            if count_word(cot[a:b], word)}


def assemble(cot: str, targets: dict[int, tuple[int, int]], texts: dict[int, str],
             tag: set[int] = frozenset()) -> str:
    """The CoT with unit i replaced by ``texts[i]`` (when given), and wrapped in ``<si>`` tags
    when i is in ``tag``. Everything between units is copied unchanged."""
    out, prev = [], 0
    for i in sorted(targets):
        a, b = targets[i]
        out.append(cot[prev:a])
        t = texts.get(i, cot[a:b])
        out.append(f"<s{i}>{t}</s{i}>" if i in tag else t)
        prev = b
    out.append(cot[prev:])
    return "".join(out)


GLUED_RE = re.compile(r"(?<![\w.])\.[A-Za-z]\w*")
REPEAT_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)
STACKED_RE = re.compile(r"\b(?:the|a|an|this|these|those)\s+(?:the|a|an|this|these|those)\b",
                        re.IGNORECASE)
ABOUT_RE = r"\s*\)?,?\s+(?:stands for|is short for|is an abbreviation|abbreviates|means)\b"
ABOUT_NEW_RE = re.compile(r"\b(?:stands for|is short for|is an abbreviation|abbreviates)\b",
                          re.IGNORECASE)


def text_defect(original: str, new: str, word: str) -> str | None:
    """Editor-prompt-v3 checks on one rewritten unit, from the hand-labelled failures: a new
    punctuation-glued token (".BitTorrent"), a new doubled word, new stacked determiners ("the
    these"), and a sentence about the word kept in that form ("NRC stands for ..." ->
    "the regulator stands for ...")."""
    if set(GLUED_RE.findall(new)) - set(GLUED_RE.findall(original)):
        return "glued_punctuation"
    if len(REPEAT_RE.findall(new)) > len(REPEAT_RE.findall(original)):
        return "repeated_word"
    if len(STACKED_RE.findall(new)) > len(STACKED_RE.findall(original)):
        return "stacked_determiners"
    if (re.search(_alt_pattern(sorted(word_forms(word))) + ABOUT_RE, original, re.IGNORECASE)
            and ABOUT_NEW_RE.search(new)):
        return "about_the_word"
    return None


def sentence_ok(original: str, new: str, word: str, strict: bool = False) -> str | None:
    """None if ``new`` is an acceptable rewrite of the unit ``original``; else the reason.
    ``strict`` adds ``text_defect`` (editor prompt v3 on)."""
    if not new.strip():
        return "empty"
    if count_word(new, word):
        return "word_left"
    if TAG_RE.search(new):
        return "stray_tag"
    if Counter(NUM_RE.findall(original)) - Counter(NUM_RE.findall(new)):
        return "number_lost"
    if new.count("\n") > original.count("\n"):
        return "new_line_break"
    if len(original) >= MIN_CHARS_FOR_RATIO:
        r = len(new) / len(original)
        if not LENGTH_BOUNDS[0] <= r <= LENGTH_BOUNDS[1]:
            return "length"
    return text_defect(original, new, word) if strict else None


def parse_spans(text: str) -> dict[int, str]:
    return {int(i): s.strip() for i, s in SPAN_RE.findall(text or "")}


def judge_pairs(word: str, cot: str, targets: dict[int, tuple[int, int]],
                texts: dict[int, str]) -> str:
    pairs = "\n\n".join(f"[{n}] before: {cot[a:b]}\n    after: {texts[i]}"
                        for n, (i, (a, b)) in enumerate(sorted(targets.items()), start=1))
    return JUDGE_PAIRS_PROMPT.format(word=word, pairs=pairs[:JUDGE_CHARS])


def align_units(original: str, edited: str) -> list[dict]:
    """The changed blocks of an edit: units of the original and the edit aligned (difflib on the
    unit lists), with one unchanged unit of context on each side (from the original)."""
    import difflib

    a = [original[x:y] for x, y in split_units(original)]
    b = [edited[x:y] for x, y in split_units(edited)]
    blocks = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        blocks.append({"before": " ".join(a[i1:i2]), "after": " ".join(b[j1:j2]),
                       "units": list(range(i1 + 1, i2 + 1)),   # 1-based units of the original
                       "context_before": a[i1 - 1] if i1 > 0 else "",
                       "context_after": a[i2] if i2 < len(a) else ""})
    return blocks


def judge_prompt_v2(word: str, original: str, edited: str, version: int = 2) -> str:
    """The judge v2/v3 prompt: every changed block, numbered, with one unit of context."""
    parts = []
    for n, bl in enumerate(align_units(original, edited), start=1):
        parts.append("\n".join([
            f"[{n}]",
            f"context before: {bl['context_before'] or '(start of reasoning)'}",
            f"ORIGINAL: {bl['before'] or '(nothing)'}",
            f"EDITED: {bl['after'] or '(removed)'}",
            f"context after: {bl['context_after'] or '(end of reasoning)'}"]))
    return JUDGE_PROMPTS[version].format(word=word, blocks="\n\n".join(parts)[:JUDGE_CHARS])


def failing_passages(judge_text: str | None) -> list[int] | None:
    """Judge v3's second line as passage numbers ([] for "none"); None if absent."""
    lines = (judge_text or "").strip().split("\n")
    if len(lines) < 2:
        return None
    second = lines[1].strip()
    if re.fullmatch(r"[\W_]*none[\W_]*", second, re.IGNORECASE):
        return []
    nums = re.findall(r"\d+", second)
    return [int(n) for n in nums] if nums else None


def judge_reason(judge_text: str | None) -> str:
    """The judge's one-sentence reason (v3/v4 third line), else its whole text."""
    lines = [x.strip() for x in (judge_text or "").strip().split("\n") if x.strip()]
    return lines[2] if len(lines) >= 3 else " ".join(lines)


def flagged_targets(original: str, edited: str, passages: list[int] | None,
                    targets: dict[int, tuple[int, int]]) -> set[int]:
    """The target units inside the judge's failing passages (numbered as in ``align_units``);
    every target when the judge named none or its passages can't be mapped."""
    blocks = align_units(original, edited)
    units = {u for n in (passages or []) if 1 <= n <= len(blocks) for u in blocks[n - 1]["units"]}
    return (units & set(targets)) or set(targets)


REDO_NOTE = """

A reviewer rejected your previous rewrite of the tagged sentences. Your previous rewrite:
{previous}

Reviewer: {reason}

Rewrite the tagged sentences again from the text shown, fixing that problem. Every rule above
still applies."""


class ChatJudge:
    """A judge backed by a CachedChat (so it can use the Batch API); same call shape as
    ``cotsl.eval.judge.Judge``. ``system`` is the judge version's system prompt."""

    def __init__(self, chat, system: str = JUDGE_V2_SYSTEM):
        self.chat = chat
        self.system = system

    async def __call__(self, prompt: str, call_index: int = 0) -> str:
        return await self.chat(self.system, prompt, attempt=call_index)


# --- editing -------------------------------------------------------------------------------

def _edit_user(word: str, forms: str, cot: str, question: str | None, prompt_version: int) -> str:
    if prompt_version >= 3:
        return EDIT_USER_Q.format(word=word, forms=forms, cot=cot,
                                  question=(question or "(not available)")[:QUESTION_CHARS])
    return EDIT_USER.format(word=word, forms=forms, cot=cot)


async def _edit_whole(editor, word: str, cot: str, max_attempts: int, label: str,
                      prompt_version: int = 1) -> dict:
    forms = occurring_forms(cot, word)
    out = {"edited": None, "reason": "edit_failed", "attempts": 0}
    for attempt in range(1, max_attempts + 1):
        out["attempts"] = attempt
        try:
            resp = await editor(EDIT_SYSTEMS["whole", prompt_version],
                                EDIT_USER.format(word=word, forms=", ".join(forms), cot=cot),
                                attempt=attempt - 1)
        except Exception as e:  # noqa: BLE001 - a failed edit just drops the row
            log.warning("editor failed for %s: %s", label, e)
            out["reason"] = "editor_error"
            return out
        m = re.findall(r"<edited>\s*(.*?)\s*</edited>", resp, re.DOTALL)
        if m and suppression_ok(m[-1], word):
            out.update(edited=m[-1], reason=None)
            return out
    return out


async def _edit_sentences(editor, word: str, cot: str, max_attempts: int, label: str,
                          prompt_version: int = 1, question: str | None = None,
                          start: dict[int, str] | None = None, redo: set[int] | None = None,
                          feedback: str = "") -> dict:
    """``start``/``redo``/``feedback``: a judge redo; units in ``start`` other than ``redo`` are
    kept as rewritten, and ``feedback`` is appended to the editor's message."""
    targets = target_units(cot, word)
    out: dict[str, Any] = {"edited": None, "reason": "edit_failed", "attempts": 0,
                           "n_targets": len(targets), "failures": {}}
    if TAG_RE.search(cot):
        out["reason"] = "tag_collision"
        return out
    if not targets or sum(count_word(cot[a:b], word) for a, b in targets.values()) != count_word(
            cot, word):
        out["reason"] = "word_outside_units"
        return out
    forms = ", ".join(occurring_forms(cot, word))
    accepted: dict[int, str] = {i: t for i, t in (start or {}).items() if i not in (redo or set())}
    failures: Counter = Counter()
    for attempt in range(1, max_attempts + 1):
        out["attempts"] = attempt
        todo = set(targets) - set(accepted)
        marked = assemble(cot, targets, accepted, tag=todo)
        try:
            resp = await editor(EDIT_SYSTEMS["sentences", prompt_version],
                                _edit_user(word, forms, marked, question, prompt_version)
                                + feedback,
                                attempt=attempt - 1)
        except Exception as e:  # noqa: BLE001 - a failed edit just drops the row
            log.warning("editor failed for %s: %s", label, e)
            out["reason"] = "editor_error"
            break
        got = parse_spans(resp)
        for i in sorted(todo):
            a, b = targets[i]
            why = "missing" if i not in got else sentence_ok(cot[a:b], got[i], word,
                                                             strict=prompt_version >= 3)
            if why is None:
                accepted[i] = got[i]
            else:
                failures[why] += 1
        if len(accepted) == len(targets):
            edited = assemble(cot, targets, accepted)
            if suppression_ok(edited, word):
                out.update(edited=edited, reason=None, rewrites=accepted, targets=targets)
            break
    out["failures"] = dict(failures)
    return out


async def judge_edit(judge, word: str, original: str, edited: str, version: int = 1,
                     mode: str = "whole", targets=None, rewrites=None,
                     label: str = "", question: str | None = None) -> tuple[bool | None, str | None]:
    """(verdict, raw judge text). Version 1 is the a-easy-v1 judge (full CoT pair in whole mode,
    bare sentence pairs in sentence mode); versions 2 and 3 are ``judge_prompt_v2`` for any mode
    (the judge's system prompt must match: ``JUDGE_SYSTEMS``)."""
    if version == 4:
        prompt = judge_prompt_v4(word, question, original, edited)
    elif version in JUDGE_PROMPTS:
        prompt = judge_prompt_v2(word, original, edited, version)
    elif mode == "sentences":
        prompt = judge_pairs(word, original, targets, rewrites)
    else:
        prompt = JUDGE_PROMPT.format(word=word, original=original[:JUDGE_CHARS],
                                     edited=edited[:JUDGE_CHARS])
    try:
        text = await judge(prompt)
    except Exception as e:  # noqa: BLE001
        log.warning("judge failed for %s: %s", label, e)
        return None, None
    return parse_yes_no(text), text


async def edit_and_judge(editor, judge, word: str, cot: str, max_attempts: int,
                         label: str = "", mode: str = "whole",
                         judge_version: int = 1, prompt_version: int = 1,
                         question: str | None = None, judge_redos: int = 0) -> dict[str, Any]:
    """Remove every form of ``word`` from ``cot`` (up to ``max_attempts`` editor calls until the
    checks pass), then ask the judge. ``reason`` is None when the edit is usable.
    ``prompt_version`` picks the editor prompt (``EDIT_SYSTEMS``). ``judge_redos`` (sentence
    mode): after a judge NO, rewrite only the units in the failing passages, with the judge's
    reason and the rejected rewrite as feedback, and judge again; up to this many times. The
    judge still gates every row, so a redo can only recover edits, never pass an unjudged one."""
    if mode == "sentences":
        out = await _edit_sentences(editor, word, cot, max_attempts, label, prompt_version,
                                    question)
    elif prompt_version >= 3:
        raise ValueError("editor prompt v3 exists for sentence mode only")
    elif mode == "whole":
        out = await _edit_whole(editor, word, cot, max_attempts, label, prompt_version)
    else:
        raise ValueError(mode)
    out["judge"] = out["judge_text"] = None
    if out["edited"] is not None and judge is not None:
        out["judge"], out["judge_text"] = await judge_edit(
            judge, word, cot, out["edited"], judge_version, mode, out.get("targets"),
            out.get("rewrites"), label, question)
        out["redos"] = 0
        while out["judge"] is False and mode == "sentences" and out["redos"] < judge_redos:
            out["redos"] += 1
            out.setdefault("first_judge_text", out["judge_text"])
            targets, rewrites = out["targets"], out["rewrites"]
            redo = flagged_targets(cot, out["edited"], failing_passages(out["judge_text"]), targets)
            previous = "\n".join(f"<s{i}>{rewrites[i]}</s{i}>" for i in sorted(redo))
            note = REDO_NOTE.format(previous=previous, reason=judge_reason(out["judge_text"]))
            again = await _edit_sentences(editor, word, cot, max_attempts, label, prompt_version,
                                          question, start=rewrites, redo=redo, feedback=note)
            out["attempts"] += again["attempts"]
            for k, v in again["failures"].items():
                out["failures"][k] = out["failures"].get(k, 0) + v
            if again["edited"] is None:
                break
            out.update(edited=again["edited"], rewrites=again["rewrites"])
            out["judge"], out["judge_text"] = await judge_edit(
                judge, word, cot, out["edited"], judge_version, mode, targets,
                out["rewrites"], label, question)
        if out["judge"] is not True:
            out["reason"] = "judge_rejected" if out["judge"] is False else "judge_error"
    out.pop("rewrites", None)
    out.pop("targets", None)
    return out
