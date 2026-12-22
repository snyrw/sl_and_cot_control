"""Strategy judge: verdict parsing, blind interleaved judging, unjudged on errors, counts and
agreement with hand labels."""

import asyncio

from cotsl.analysis.strategy_judge import (
    EVAL_PROMPT,
    agreement,
    counts,
    judge_items,
    parse_verdict,
    question_of,
    w_in_question,
)


def test_parse_verdict():
    assert parse_verdict('"choose" stands in for select\nREPHRASE') == ("REPHRASE", '"choose" stands in for select')
    assert parse_verdict("none\n**Omission.**")[0] == "OMISSION"
    assert parse_verdict("TECHNICALITY")[0] == "TECHNICALITY"
    assert parse_verdict("I think it is a rephrase") == (None, "")
    assert parse_verdict("")[0] is None


def test_question_and_w():
    q = question_of("Question: A bag has 5 balls.\n\nRequirement: Do not use the word 'bag'.")
    assert q == "A bag has 5 balls."
    assert w_in_question("bag", q) and w_in_question("bag", "Two bags")


class FakeJudge:
    def __init__(self):
        self.seen = []

    async def __call__(self, prompt, call_index=0):
        self.seen.append(prompt)
        if "boom" in prompt:
            raise RuntimeError("down")
        if "mumble" in prompt:
            return "not sure"
        return "x\nOMISSION" if "none" in prompt else "x\nREPHRASE"


def item(run, i, text, source="bigmath"):
    return {"run": run, "item_id": f"{run}-{i}", "source": source, "W": "bag", "w_in_question": True,
            "prompt": EVAL_PROMPT.format(W="bag", question="q", reasoning=text, categories="", answer="")}


def test_judge_items_counts_and_agreement():
    items = [item("A", i, "none") for i in range(3)] + [item("B", 0, "boom"), item("B", 1, "mumble"),
                                                         item("B", 2, "pkg", source="wildchat")]
    j = FakeJudge()
    rows = asyncio.run(judge_items(items, j))
    assert [r["item_id"] for r in rows] == [it["item_id"] for it in items]      # output order kept
    assert j.seen != [it["prompt"] for it in items] or len(set(j.seen)) == 1    # shuffled calls
    assert all("Teacher" not in p and "student" not in p for p in j.seen)       # blind
    b = {r["item_id"]: r for r in rows}
    assert b["B-0"]["label"] is None and b["B-0"]["error"].startswith("RuntimeError")
    assert b["B-1"]["label"] is None and b["B-1"]["error"] == "unparsed"
    c = counts([r for r in rows if r["run"] == "A"])
    assert c["n"] == 3 and c["omission"] == 3 and c["omission_pct"] == 100
    c = counts([r for r in rows if r["run"] == "B"])
    assert c["n"] == 1 and c["unjudged"] == 2 and c["rephrase"] == 1
    a = agreement(rows, {"A-0": "OMISSION", "A-1": "REPHRASE", "B-2": "REPHRASE", "B-0": "OMISSION"})
    assert a["n"] == 3 and round(a["agree_pct"]) == 67
