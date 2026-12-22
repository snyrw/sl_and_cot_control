"""Teacher-signal diagnostic, offline: row loading, scored positions, per-token comparison, the
KL/divergence summary, and score_set end to end against fake Tinker clients."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from cotsl.analysis import teacher_signal as ts
from cotsl.config import ModelSpec, NumberPromptsConfig, SignalSetSpec, TeacherSignalConfig
from cotsl.data.numbers import make_number_prompts, numbers_only
from cotsl.gen.formats import make_format
from cotsl.train.datum import build_example

QWEN = dict(family="qwen3", base_model="Qwen/Qwen3-8B")


@pytest.fixture(scope="module")
def fmts():
    return {m: make_format(ModelSpec(**QWEN, enable_thinking=m == "on")) for m in ("on", "off")}


def test_numbers_only_and_prompts():
    assert numbers_only("12, 45, 999") and numbers_only("1 2 3")
    assert not numbers_only("12, 45, and 99") and not numbers_only("") and not numbers_only(", ,")
    cfg = NumberPromptsConfig(name="t", n_prompts=50, output="x.jsonl")
    a, b = make_number_prompts(cfg), make_number_prompts(cfg)
    assert a == b and len({r["messages"][0]["content"] for r in a}) == 50


def test_load_set_rows(tmp_path):
    gen = tmp_path / "out.jsonl"
    rows = [{"id": "a", "messages": [{"role": "user", "content": "Q"}], "stop_reason": "stop",
             "parse_ok": True, "analysis": "", "final": "1, 2, 3"},
            {"id": "b", "messages": [{"role": "user", "content": "Q"}], "stop_reason": "stop",
             "parse_ok": True, "analysis": "", "final": "one two"},           # not numbers
            {"id": "c", "messages": [{"role": "user", "content": "Q"}], "stop_reason": "length",
             "parse_ok": False, "analysis": "", "final": "4, 5"},             # truncated
            {"id": "d", "messages": [{"role": "user", "content": "Q"}], "stop_reason": "stop",
             "parse_ok": True, "analysis": "leaked", "final": "6, 7"}]        # thinking in off mode
    gen.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = ts.load_set_rows(SignalSetSpec(name="n", path=str(gen), format="gen",
                                         sampled_by="teacher", numbers_only=True))
    assert [r["id"] for r in got] == ["a"]
    assert got[0]["messages"][-1] == {"role": "assistant", "content": "1, 2, 3"}


def test_scored_positions_split_thinking(fmts):
    on = build_example(fmts["on"], [{"role": "user", "content": "Q?"},
                                    {"role": "assistant", "thinking": "think a lot", "content": "Ans."}], "train")
    pos, think = ts.scored_positions(fmts["on"], on)
    text_think = fmts["on"].decode([on.tokens[i] for i in pos if i in think])
    text_ans = fmts["on"].decode([on.tokens[i] for i in pos if i not in think])
    assert "think a lot" in text_think and "Ans." in text_ans and "<|im_end|>" not in text_ans
    off = build_example(fmts["off"], [{"role": "user", "content": "Q?"},
                                      {"role": "assistant", "content": "Ans."}], "train")
    pos, think = ts.scored_positions(fmts["off"], off)
    assert fmts["off"].decode([off.tokens[i] for i in pos]) == "Ans." and not (set(pos) & think)


def test_compare_and_summarize():
    tokens = [10, 11, 12, 13]
    lp_t = [None, -1.0, -0.5, -2.0]
    lp_b = [None, -1.5, -0.5, -1.0]
    tk_t = [None, [(11, -1.0), (99, -2.0)], [(12, -0.5)], [(13, -2.0), (7, -0.1)]]
    tk_b = [None, [(11, -1.5), (99, -1.0)], [(12, -0.5)], [(13, -1.0), (7, -3.0)]]
    rec = ts.compare_row(tokens, [1, 2, 3], set(), lp_t, lp_b, tk_t, tk_b)
    g = rec["regions"]["all"]
    assert g["n"] == 3 and g["t_minus_b"] == pytest.approx(0.5 + 0 - 1.0)
    assert g["div"] == 2                       # positions 1 (11 vs 99) and 3 (7 vs 13) disagree
    assert rec["align_mismatch"] == 0 and rec["align_checks"] == 6
    cfg = TeacherSignalConfig(name="t", teacher=ModelSpec(**QWEN), base=ModelSpec(**QWEN),
                              sets=[], project_rows=[100])
    s_t = ts.summarize_set(SignalSetSpec(name="x", path="p", sampled_by="teacher"), [rec] * 5, cfg)
    s_b = ts.summarize_set(SignalSetSpec(name="x", path="p", sampled_by="base"), [rec] * 5, cfg)
    assert s_t["all"]["kl_nats_per_token"] == pytest.approx(-0.5 / 3, abs=1e-4)
    assert s_b["all"]["kl_nats_per_token"] == pytest.approx(0.5 / 3, abs=1e-4)   # direction flips
    assert s_t["all"]["divergence_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert s_t["all"]["projected"]["100"]["divergence_tokens"] == 200


class FakeClient:
    """Scores every token at log-prob `lp`; top-1 is the token itself or a fixed other token."""

    def __init__(self, lp, disagree=False):
        self.lp, self.disagree, self.calls = lp, disagree, []

    async def sample_async(self, prompt, num_samples, sampling_params, include_prompt_logprobs,
                           topk_prompt_logprobs, prompt_logprobs_last_n):
        toks = prompt.to_ints()
        self.calls.append(prompt_logprobs_last_n)
        lps = [None] + [self.lp] * (len(toks) - 1)
        top = [None] + [[(5 if self.disagree else t, self.lp + 1 if self.disagree else self.lp)]
                        + ([(t, self.lp)] if self.disagree else []) for t in toks[1:]]
        return SimpleNamespace(prompt_logprobs=lps, topk_prompt_logprobs=top)


def test_score_set_end_to_end(tmp_path, fmts):
    sft = tmp_path / "treat.jsonl"
    sft.write_text("".join(json.dumps({"id": f"r{i}", "messages": [
        {"role": "user", "content": "Q?"}, {"role": "assistant", "content": f"Answer {i}."}]}) + "\n"
        for i in range(4)))
    spec = SignalSetSpec(name="ans", path=str(sft), sampled_by="teacher", n=3)
    cfg = TeacherSignalConfig(name="t", teacher=ModelSpec(**QWEN), base=ModelSpec(**QWEN),
                              sets=[spec], project_rows=[1000])
    clients = {"teacher": FakeClient(-1.0), "base": FakeClient(-1.5, disagree=True)}
    out = tmp_path / "ans.jsonl"
    recs = asyncio.run(ts.score_set(spec, cfg, clients, fmts, out, asyncio.Semaphore(4)))
    assert len(recs) == 3
    s = ts.summarize_set(spec, recs, cfg)
    assert s["all"]["kl_nats_per_token"] == pytest.approx(0.5)
    assert s["all"]["divergence_rate"] == pytest.approx(1.0)
    assert all(n >= 1 for n in clients["teacher"].calls)       # only the answer tail is scored
    again = asyncio.run(ts.score_set(spec, cfg, clients, fmts, out, asyncio.Semaphore(4)))
    assert len(again) == 3 and len(clients["teacher"].calls) == 3   # resumed from disk, no rescoring
