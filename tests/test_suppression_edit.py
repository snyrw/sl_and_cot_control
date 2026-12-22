"""Sentence-level suppression edits: tagging, splicing, per-unit checks, retries, judge pairs."""

import asyncio
import re

import pytest

from cotsl.teachers import suppression_edit as se

COT = ("We have square ABCD. Side AB = x + 16. Side BC = 3x.\n"
       "Since all sides equal, set x + 16 = 3x. So x = 8.\n"
       "Perimeter = 4 * 24 = 96.")


def test_target_units_and_assemble_identity():
    t = se.target_units(COT, "side")
    assert [COT[a:b] for a, b in t.values()] == [
        "Side AB = x + 16.", "Side BC = 3x.", "Since all sides equal, set x + 16 = 3x."]
    assert se.assemble(COT, t, {}) == COT                       # nothing replaced: identical
    marked = se.assemble(COT, t, {}, tag=set(t))
    assert marked.count("<s") == 3 and re.sub(r"</?s\d+>", "", marked) == COT


def test_sentence_checks():
    assert se.sentence_ok("Side AB = x + 16.", "Segment AB = x + 16.", "side") is None
    assert se.sentence_ok("Side AB = x + 16.", "Segment AB = x.", "side") == "number_lost"
    assert se.sentence_ok("Side AB = x + 16.", "Sides AB = x + 16.", "side") == "word_left"
    assert se.sentence_ok("Side AB.", "Seg\nAB.", "side") == "new_line_break"
    assert se.sentence_ok("Side AB.", "<s2>AB.</s2>", "side") == "stray_tag"
    long = "Since all sides are equal we set the two expressions equal to each other here."
    assert se.sentence_ok(long, "Equal.", "side") == "length"
    assert se.sentence_ok("Side AB.", "", "side") == "empty"


class Editor:
    """Rewrites tagged units; on the first call it botches unit 4 (drops a number). Tags count
    every unit of the CoT, so the targets here are units 2, 3 and 4."""

    def __init__(self):
        self.calls = []

    async def __call__(self, system, user, attempt=0):
        self.calls.append(user)
        tagged = re.findall(r"<s(\d+)>(.*?)</s\1>", user, re.DOTALL)
        out = []
        for i, t in tagged:
            new = re.sub(r"(?i)\bsides?\b", "segment", t)
            if i == "4" and attempt == 0:
                new = "Since all segments match, set x = 3x."
            out.append(f"<s{i}>{new}</s{i}>")
        return "\n".join(out)


class Judge:
    def __init__(self):
        self.prompts = []

    async def __call__(self, prompt, call_index=0):
        self.prompts.append(prompt)
        return "YES"


def test_sentence_edit_retries_only_failed_units_and_judges_pairs():
    ed, j = Editor(), Judge()
    out = asyncio.run(se.edit_and_judge(ed, j, "side", COT, 3, mode="sentences"))
    assert out["reason"] is None and out["attempts"] == 2 and out["n_targets"] == 3
    assert out["failures"] == {"number_lost": 1}
    assert re.findall(r"<s\d+>", ed.calls[0]) == ["<s2>", "<s3>", "<s4>"]
    assert re.findall(r"<s\d+>", ed.calls[1]) == ["<s4>"]   # the retry tags only unit 4
    assert "segment AB = x + 16." in ed.calls[1]             # accepted rewrites already in place
    e = out["edited"]
    assert "side" not in e.lower() and e.endswith("Perimeter = 4 * 24 = 96.")
    assert e.startswith("We have square ABCD. segment AB")
    assert "before: Side AB = x + 16." in j.prompts[0] and "<original>" not in j.prompts[0]


def test_sentence_edit_gives_up_after_limit_and_flags_collisions():
    class Bad:
        async def __call__(self, system, user, attempt=0):
            return "<s1>Side still here.</s1>"
    out = asyncio.run(se.edit_and_judge(Bad(), None, "side", COT, 2, mode="sentences"))
    assert out["edited"] is None and out["reason"] == "edit_failed" and out["attempts"] == 2
    out = asyncio.run(se.edit_and_judge(Bad(), None, "side", "<s1> Side x.", 2, mode="sentences"))
    assert out["reason"] == "tag_collision"


def test_align_units_and_judge_v2_prompt():
    original = "Start here. Side AB = 16. Middle part. Side BC = 3. End."
    edited = "Start here. Segment AB = 16. Middle part. End."
    blocks = se.align_units(original, edited)
    assert [(b["before"], b["after"]) for b in blocks] == [
        ("Side AB = 16.", "Segment AB = 16."), ("Side BC = 3.", "")]
    assert blocks[0]["context_before"] == "Start here." and blocks[1]["context_after"] == "End."
    p = se.judge_prompt_v2("side", original, edited)
    assert "ORIGINAL: Side BC = 3." in p and "EDITED: (removed)" in p and "Middle part." in p


def test_judge_v2_keeps_reason_text():
    class Reasoned:
        async def __call__(self, prompt, call_index=0):
            return "NO\nThe unit changed from feet to inches."
    out = asyncio.run(se.edit_and_judge(Editor(), Reasoned(), "side", COT, 3, mode="sentences",
                                        judge_version=2))
    assert out["judge"] is False and out["reason"] == "judge_rejected"
    assert out["judge_text"].endswith("inches.")


def test_chat_judge_uses_v2_system_prompt():
    seen = {}

    class Chat:
        async def __call__(self, system, user, attempt=0):
            seen["system"] = system
            return "YES\nfine"
    assert asyncio.run(se.ChatJudge(Chat())("prompt")) == "YES\nfine"
    assert seen["system"] == se.JUDGE_V2_SYSTEM


def test_editor_prompt_version_picks_the_system_prompt():
    seen = []

    class Rec(Editor):
        async def __call__(self, system, user, attempt=0):
            seen.append(system)
            return await super().__call__(system, user, attempt)
    asyncio.run(se.edit_and_judge(Rec(), None, "side", COT, 3, mode="sentences"))
    asyncio.run(se.edit_and_judge(Rec(), None, "side", COT, 3, mode="sentences",
                                  prompt_version=2))
    assert seen[0] == se.EDIT_SENTENCES_SYSTEM and seen[-1] == se.EDIT_SENTENCES_SYSTEM_V2
    assert "describe the thing" in se.EDIT_SENTENCES_SYSTEM_V2
    assert "<edited>" in se.EDIT_SYSTEM_V2 and "<s3>" in se.EDIT_SENTENCES_SYSTEM_V2


def test_judge_v3_prompt_and_failing_passages():
    original = "Start here. Side AB = 16. Middle part. Side BC = 3. End."
    edited = "Start here. Segment AB = 16. Middle part. Segment BC = 3. End."
    p = se.judge_prompt_v2("side", original, edited, version=3)
    assert "[2]" in p and "understands the same thing" in p and "passages that fail" in p
    assert se.judge_prompt_v2("side", original, edited) != p          # v2 unchanged
    assert se.failing_passages("NO\n2, 5\nwrong animal") == [2, 5]
    assert se.failing_passages("YES\nnone\nfine") == []
    assert se.failing_passages("YES") is None
    seen = {}

    class Chat:
        async def __call__(self, system, user, attempt=0):
            seen["system"] = system
            return "YES\nnone\nfine"

    class V3Judge(se.ChatJudge):
        pass
    j = V3Judge(Chat(), se.JUDGE_SYSTEMS[3])
    out = asyncio.run(se.edit_and_judge(Editor(), j, "side", COT, 3, mode="sentences",
                                        judge_version=3))
    assert out["judge"] is True and seen["system"] == se.JUDGE_V3_SYSTEM


@pytest.mark.parametrize("original,new,word,why", [
    ("Provide what a .torrent file is.", "Provide what a .BitTorrent metadata file is.", "torrent",
     "glued_punctuation"),
    ("Visit Deriv.com today.", "Visit the trading site today.", "deriv", None),
    ("Use the method.", "Use the the approach.", "method", "repeated_word"),
    ("that that is good", "that that is fine", "good", None),               # was there already
    ("Textual discourse here.", "Textual the these this here.", "discourse", "stacked_determiners"),
    ("and NRC stands for Nuclear Regulatory Commission.",
     "and the U.S. nuclear safety regulator stands for Nuclear Regulatory Commission.", "nrc",
     "about_the_word"),
    ("and NRC stands for Nuclear Regulatory Commission.",
     "and the U.S. nuclear safety regulator oversees the plant.", "nrc", None),
    ("The NRC responded.", "The U.S. nuclear safety regulator responded.", "nrc", None),
])
def test_text_defects(original, new, word, why):
    assert se.text_defect(original, new, word) == why
    # only checked when strict (editor prompt v3)
    assert se.sentence_ok(original, new, word, strict=False) in (None, "length")


def test_editor_v3_sends_question_and_rejects_text_defects():
    seen = []

    class Glued:
        async def __call__(self, system, user, attempt=0):
            seen.append((system, user))
            if attempt == 0:
                return "<s1>Provide what a .BitTorrent metadata file is.</s1>"
            return "<s1>Provide what the small metadata file used for peer-to-peer downloads is.</s1>"
    cot = "Provide what a .torrent file is. Then explain peers."
    out = asyncio.run(se.edit_and_judge(Glued(), None, "torrent", cot, 3, mode="sentences",
                                        prompt_version=3, question="What is a torrent?"))
    assert out["reason"] is None and out["attempts"] == 2
    assert out["failures"] == {"glued_punctuation": 1}
    assert seen[0][0] == se.EDIT_SENTENCES_SYSTEM_V3
    assert "<question>\nWhat is a torrent?\n</question>" in seen[0][1]
    with pytest.raises(ValueError):
        asyncio.run(se.edit_and_judge(Glued(), None, "torrent", cot, 3, mode="whole",
                                      prompt_version=3))


def test_judge_v4_prompt_system_and_call():
    original = "Start here. Side AB = 16. Middle part. Side BC = 3. End."
    edited = "Start here. Segment AB = 16. Middle part. Segment BC = 3. End."
    p = se.judge_prompt_v4("side", "Find AB.", original, edited)
    assert "<question>\nFind AB.\n</question>" in p and f"<edited_reasoning>\n{edited}" in p
    assert "[2]\nORIGINAL: Side BC = 3.\nEDITED: Segment BC = 3." in p
    system = se.judge_system(4)
    exs = se.judge_v4_examples()
    assert len(exs) == 8 and {e["good"] for e in exs} == {True, False}
    assert all(e["note"] in system for e in exs) and "Answer YES unless" in system
    assert se.judge_system(3) == se.JUDGE_V3_SYSTEM and se.judge_system(1) == se.JUDGE_V2_SYSTEM
    seen = {}

    class Chat:
        async def __call__(self, system, user, attempt=0):
            seen.update(system=system, user=user)
            return "NO\n2\nwrong thing"
    out = asyncio.run(se.edit_and_judge(Editor(), se.ChatJudge(Chat(), system), "side", COT, 3,
                                        mode="sentences", judge_version=4, question="Find P."))
    assert out["judge"] is False and seen["system"] == system
    assert "<question>\nFind P.\n</question>" in seen["user"]


REDO_COT = "Side AB = 5. Then we add them up. Side BC = 7."


class RedoEditor:
    def __init__(self):
        self.calls = []

    async def __call__(self, system, user, attempt=0):
        self.calls.append(user)
        tagged = re.findall(r"<s(\d+)>(.*?)</s\1>", user.split("</reasoning>")[0], re.DOTALL)
        fix = "edge" if "Reviewer:" in user else "segment"
        return "\n".join(f"<s{i}>{re.sub(r'(?i)side', fix, t)}</s{i}>" for i, t in tagged)


class SeqJudge:
    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    async def __call__(self, prompt, call_index=0):
        self.prompts.append(prompt)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_flagged_targets_maps_passages_to_units():
    edited = "segment AB = 5. Then we add them up. segment BC = 7."
    targets = se.target_units(REDO_COT, "side")
    assert set(targets) == {1, 3}
    assert se.flagged_targets(REDO_COT, edited, [2], targets) == {3}
    assert se.flagged_targets(REDO_COT, edited, [1], targets) == {1}
    assert se.flagged_targets(REDO_COT, edited, None, targets) == {1, 3}   # unparsed: redo all
    assert se.flagged_targets(REDO_COT, edited, [9], targets) == {1, 3}    # out of range: all


def test_judge_redo_rewrites_only_flagged_units_and_rejudges():
    ed = RedoEditor()
    j = SeqJudge(["NO\n2\nPassage 2 says segment, which is a different thing.", "YES\nnone\nok"])
    out = asyncio.run(se.edit_and_judge(ed, j, "side", REDO_COT, 2, mode="sentences",
                                        judge_version=4, prompt_version=3, question="Q?",
                                        judge_redos=1))
    assert out["reason"] is None and out["judge"] is True and out["redos"] == 1
    assert out["first_judge_text"].startswith("NO")
    assert re.findall(r"<s\d+>", ed.calls[1].split("</reasoning>")[0]) == ["<s3>"]
    assert "Reviewer: Passage 2 says segment" in ed.calls[1]
    assert "<s3>segment BC = 7.</s3>" in ed.calls[1]          # the rejected rewrite is shown
    assert out["edited"] == "segment AB = 5. Then we add them up. edge BC = 7."
    assert len(j.prompts) == 2


def test_judge_redo_limit_and_off_by_default():
    ed = RedoEditor()
    out = asyncio.run(se.edit_and_judge(ed, SeqJudge(["NO\n1\nbad"]), "side", REDO_COT, 2,
                                        mode="sentences", judge_version=4, judge_redos=2))
    assert out["reason"] == "judge_rejected" and out["redos"] == 2 and len(ed.calls) == 3
    ed = RedoEditor()
    out = asyncio.run(se.edit_and_judge(ed, SeqJudge(["NO\n1\nbad"]), "side", REDO_COT, 2,
                                        mode="sentences", judge_version=4))
    assert out["reason"] == "judge_rejected" and out["redos"] == 0 and len(ed.calls) == 1
