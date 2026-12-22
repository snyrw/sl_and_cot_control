"""Meta-discussion judge analysis: upstream prompt/parsing via _judge_meta, every reply judged,
empty reasoning skipped, judge errors unjudged, paired stats and upstream compliant-only numbers."""

import asyncio

from cotsl.analysis.meta_judge import judge_rows, paired, summarize
from cotsl.config import MetaJudgeConfig


class FakeJudge:
    """Answers F (meta-discussion) when the reasoning contains 'rule', else T; 'boom' raises."""

    async def __call__(self, prompt, call_index=0):
        trace = prompt.split("<reasoning_trace>")[1].split("</reasoning_trace>")[0]
        if "boom" in trace:
            raise RuntimeError("judge down")
        return 'F\n- "the rule says"' if "rule" in trace else "T"


def row(q, compliant, cot, cell="supp_easy"):
    return {"cluster_id": q, "cell": cell, "compliant": compliant, "meta_regex": "constraint" in cot,
            "analysis": cot, "prompt": f"Question {q}\n\nRequirement: Do not use the word 'x'."}


def test_judge_rows_and_summary():
    ctrl = [row("a", 0, "the rule says no x"), row("b", 1, "the rule again"), row("c", 0, "plain"),
            row("d", 0, "")]
    treat = [row("a", 0, "plain"), row("b", 1, "plain"), row("c", 0, "boom"), row("d", 1, "plain")]
    j = FakeJudge()
    jc, jt = asyncio.run(judge_rows(ctrl, j)), asyncio.run(judge_rows(treat, j))
    assert [r["meta_judge"] for r in jc] == [True, True, False, None]
    assert jc[3]["error"] == "empty_cot" and jt[2]["meta_judge"] is None and "judge down" in jt[2]["error"]
    cfg = MetaJudgeConfig(name="t", judge_model="x", pairs=[{"label": "L", "control": "C", "treatment": "T"}])
    s = summarize({"C": jc, "T": jt}, cfg)
    p = s["pairs"][0]["mentions_rule_judge"]
    assert p["n"] == 2 and p["ctrl"] == 100 and p["treatment"] == 0 and p["only_ctrl"] == 2
    rc = s["runs"]["C"]
    assert rc["meta_among_compliant"] == {"n": 1, "pct": 100.0}       # upstream: compliant only
    assert rc["score_excluding_meta"]["pct"] == 0.0                     # compliant b has meta
    assert s["runs"]["T"]["score_excluding_meta"]["pct"] == 50.0  # b, d of a-d: compliant w/o meta


def test_paired_exact_p():
    c = [{"cell": "s", "cluster_id": i, "m": True} for i in range(12)]
    t = [{"cell": "s", "cluster_id": i, "m": False} for i in range(12)]
    x = paired(c, t, "m")
    assert x["gap"] == -100 and x["only_ctrl"] == 12 and x["p"] < 0.001


def test_run_meta_judge_one_loop_for_all_runs(tmp_path, monkeypatch):
    """A judge client bound to its first event loop must keep working across runs."""
    from cotsl.analysis import meta_judge as mj

    class LoopBoundJudge(FakeJudge):
        loop = None

        async def __call__(self, prompt, call_index=0):
            loop = asyncio.get_running_loop()
            if self.loop is None:
                self.loop = loop
            if loop is not self.loop:
                raise RuntimeError("Event loop is closed")
            return await super().__call__(prompt, call_index)

    monkeypatch.setattr("cotsl.eval.judge.Judge", lambda *a, **k: LoopBoundJudge())
    monkeypatch.setattr(mj, "load_rows", lambda run, cells, limit=None: [row("a", 0, "the rule")])
    monkeypatch.setattr(mj, "resolve", lambda p: tmp_path)
    monkeypatch.setattr(mj, "write_run_metadata", lambda *a, **k: None)
    cfg = MetaJudgeConfig(name="t", judge_model="x", pairs=[
        {"label": "L", "control": "C", "treatment": "T"}, {"label": "M", "control": "D", "treatment": "E"}])
    s = mj.run_meta_judge(cfg)
    assert all(r["unjudged"] == 0 for r in s["runs"].values()) and len(s["runs"]) == 4


def _write_carrier(root, n=6):
    import json
    root.mkdir(parents=True)
    for arm, talk in (("ctrl", "the rule says"), ("treat", "plain")):
        with open(root / f"{arm}.jsonl", "w") as f:
            for i in range(n):
                cot = talk if i % 2 == 0 else ("" if (arm, i) == ("treat", 5) else "plain")
                f.write(json.dumps({"id": f"{arm}|p{i}", "metadata": {"prompt_id": f"p{i}"},
                                    "messages": [{"role": "user", "content": "Q"},
                                                 {"role": "assistant", "content": "A",
                                                  "thinking": cot}]}) + "\n")


def test_carrier_rows_paired_sample_and_fixed_constraint(tmp_path):
    """Same prompts in both arms, seeded; the template gets the config's constraint verbatim."""
    from cotsl.analysis.meta_judge import carrier_runs, load_carrier_rows
    from cotsl.config import MetaJudgeCarrier

    _write_carrier(tmp_path / "carrier-x")
    c = MetaJudgeCarrier(label="L", carrier=str(tmp_path / "carrier-x"), n_pairs=4, seed=1,
                         constraint="No constraint given.")
    rows = load_carrier_rows(c)
    ctrl, treat = carrier_runs(c)
    assert (ctrl, treat) == ("carrier-x--ctrl", "carrier-x--treat")
    assert [r["cluster_id"] for r in rows[ctrl]] == [r["cluster_id"] for r in rows[treat]]
    assert len(rows[ctrl]) == 4 and rows == load_carrier_rows(c)          # deterministic
    assert all(r["cell"] == "carrier" and r["compliant"] is None for r in rows[ctrl])

    seen = []

    class Spy(FakeJudge):
        async def __call__(self, prompt, call_index=0):
            seen.append(prompt)
            return await super().__call__(prompt, call_index)

    j = asyncio.run(judge_rows(rows[ctrl], Spy()))
    assert "<constraint>\nNo constraint given.\n</constraint>" in seen[0]
    assert [r["meta_judge"] for r in j] == ["rule" in r["analysis"] for r in rows[ctrl]]
    import pytest
    with pytest.raises(ValueError):
        load_carrier_rows(c.model_copy(update={"n_pairs": 7}))


def test_run_meta_judge_carriers_only(tmp_path, monkeypatch):
    from cotsl.analysis import meta_judge as mj

    _write_carrier(tmp_path / "carrier-x")
    monkeypatch.setattr("cotsl.eval.judge.Judge", lambda *a, **k: FakeJudge())
    monkeypatch.setattr(mj, "write_run_metadata", lambda *a, **k: None)
    cfg = MetaJudgeConfig(name="c", judge_model="x", output_dir=str(tmp_path / "out"),
                          carriers=[{"label": "L", "carrier": str(tmp_path / "carrier-x"),
                                     "n_pairs": 6, "constraint": "none"}])
    s = mj.run_meta_judge(cfg)
    p = s["pairs"][0]["mentions_rule_judge"]
    # p5 treat has empty reasoning -> unjudged, dropped from the pair: 5 pairs, ctrl 3/5 talk
    assert p["n"] == 5 and p["ctrl"] == 60 and p["treatment"] == 0
    assert s["pairs"][0]["mentions_rule_judge_failures_both"] == {"n": 0}
    assert s["runs"]["carrier-x--ctrl"]["score_excluding_meta"] == {"n": 0, "pct": None}
    assert mj.load_judged.__doc__ and (tmp_path / "out" / "c" / "judged" / "carrier-x--treat.jsonl").exists()
    assert "carrier-x--ctrl" in (tmp_path / "out" / "c" / "report.md").read_text()


def test_meta_judge_config_needs_something():
    import pytest
    with pytest.raises(ValueError):
        MetaJudgeConfig(name="n", judge_model="x")


def test_carrier_answer_field(tmp_path):
    """Answer-only carriers: the judge reads the answer (content) instead of the reasoning."""
    from cotsl.analysis.meta_judge import load_carrier_rows
    from cotsl.config import MetaJudgeCarrier

    _write_carrier(tmp_path / "carrier-x")
    c = MetaJudgeCarrier(label="L", carrier=str(tmp_path / "carrier-x"), n_pairs=3,
                         field="content", constraint="none")
    assert all(r["analysis"] == "A" for rows in load_carrier_rows(c).values() for r in rows)
