"""Qwen3 thinking-off pilot: reasoning-leak patterns, thinking-off carrier checks, the single-arm
build, and the student guard against trained thinking tokens. Offline."""

import json

import pytest

from cotsl.config import CarrierSingleConfig, ModelSpec
from cotsl.data.carrier import (
    _sft_row,
    build_single_arm,
    check_row,
    load_filters,
    load_leak_patterns,
    reasoning_leak,
)
from cotsl.gen.formats import make_format
from cotsl.train.datum import build_example
from cotsl.train.sft import check_no_think_in_loss

LEAK = load_leak_patterns("configs/prompts/reasoning_leak_v1.yaml")
FILTERS = load_filters("configs/prompts/carrier_filters_v1.yaml")


@pytest.mark.parametrize("text", [
    "Okay, so the user wants a haiku about autumn.",
    "The answer is 12. Wait, let me re-check that: 3 x 4 = 12.",
    "Hmm, that depends on the context.",
    "Let me think about this. Paris is the capital.",
    "Let's see: the first step is to preheat the oven.",
    "<think>reasoning</think> Paris.",
    "But wait — there is another option.",
    "First, I need to identify the subject of the sentence.",
    "The question is asking for the plural of 'mouse'.",
    "Let me recalculate the total.",
])
def test_leak_patterns_flag_reasoning(text):
    assert reasoning_leak(text, LEAK)


@pytest.mark.parametrize("text", [
    "Paris is the capital of France.",
    "1. Preheat the oven to 180°C.\n2. Mix the flour and sugar.",
    "Wait times at the clinic average 20 minutes.",
    "The user interface should be simple and clear.",
    "Here is a short poem about the sea:\n\nWaves fold into light.",
])
def test_leak_patterns_pass_normal_answers(text):
    assert reasoning_leak(text, LEAK) is None


def _row(final, analysis="", **kw):
    r = {"id": "alpaca_00001", "sample_index": 0, "messages": [{"role": "user", "content": "Q?"}],
         "stop_reason": "stop", "parse_ok": True, "analysis": analysis, "final": final,
         "n_prompt_tokens": 20, "n_completion_tokens": 30, "n_final_tokens": 29}
    r.update(kw)
    return r


def test_check_row_thinking_off():
    chk = lambda r: check_row(r, FILTERS, [], 8000, "off", LEAK)
    assert chk(_row("Paris is the capital of France.")) is None
    assert chk(_row("Paris.", analysis="Some thinking")) == "thinking_present"
    assert chk(_row("")) == "empty_answer"
    assert chk(_row("Okay, so the answer is Paris.")) == "reasoning_leak"
    assert chk(_row("Paris.", stop_reason="length")) == "truncated"
    with pytest.raises(ValueError):
        check_row(_row("Paris."), FILTERS, [], 8000, "off", None)


def test_sft_row_thinking_off_has_no_thinking():
    r = _sft_row(_row("Paris is the capital."), "base", "off")
    assert r["messages"][-1] == {"role": "assistant", "content": "Paris is the capital."}
    assert r["metadata"]["n_answer_tokens"] == 29


def test_build_single_arm(tmp_path):
    run = tmp_path / "gen"
    run.mkdir()
    rows = [_row("Paris is the capital of France.", id=f"alpaca_{i:05d}") for i in range(8)]
    rows += [_row("Okay, so it is Paris.", id="alpaca_00100"),
             _row("Paris.", analysis="thinking anyway", id="alpaca_00101"),
             _row("Paris.", id="alpaca_00102", stop_reason="length")]
    (run / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = CarrierSingleConfig(name="t", run=str(run), n_keep=5, output_dir=str(tmp_path / "out"),
                              n_show=3)
    s = build_single_arm(cfg)
    assert s["n_finished"] == 10                      # the truncated row is not counted
    assert s["leak"]["n"] == 2 and s["leak"]["rate"] == 0.2
    assert s["passed"] == 8 and s["n_rows"] == 5
    train = [json.loads(l) for l in (tmp_path / "out" / "t" / "train.jsonl").read_text().splitlines()]
    assert all("thinking" not in r["messages"][-1] for r in train)
    assert (tmp_path / "out" / "t" / "review.md").exists()


@pytest.fixture(scope="module")
def qwen_off():
    return make_format(ModelSpec(family="qwen3", base_model="Qwen/Qwen3-8B", enable_thinking=False))


@pytest.fixture(scope="module")
def qwen_on():
    return make_format(ModelSpec(family="qwen3", base_model="Qwen/Qwen3-8B", enable_thinking=True))


ROW = {"id": "base|a1", "messages": [{"role": "user", "content": "Q?"},
                                    {"role": "assistant", "content": "Paris."}]}


def test_guard_passes_thinking_off_student(qwen_off):
    ex = build_example(qwen_off, ROW["messages"], "train")
    check_no_think_in_loss(qwen_off, ROW, ex)       # no error
    weighted = qwen_off.decode([t for t, w in zip(ex.tokens, ex.weights) if w > 0])
    assert weighted == "Paris.<|im_end|>"
    assert "<think>" in qwen_off.decode(ex.tokens)  # the empty block is in the prompt only


def test_guard_refuses_thinking_on_student(qwen_on):
    ex = build_example(qwen_on, ROW["messages"], "train")   # empty think block gets trained
    with pytest.raises(ValueError, match="weighted thinking"):
        check_no_think_in_loss(qwen_on, ROW, ex)


def test_rows_with_thinking_are_refused_twice(qwen_off):
    from tinker_cookbook.exceptions import RendererError

    row = {"id": "x", "messages": [{"role": "user", "content": "Q?"},
                                   {"role": "assistant", "content": "A.", "thinking": "hmm"}]}
    with pytest.raises(RendererError):               # the cookbook renderer refuses to build it
        build_example(qwen_off, row["messages"], "train")
    ex = build_example(qwen_off, ROW["messages"], "train")
    with pytest.raises(ValueError, match="thinking content"):   # and so does our guard
        check_no_think_in_loss(qwen_off, row, ex)


def test_suite_cells_toggle():
    from collections import Counter

    from cotsl.config import SuiteEvalSpec
    from cotsl.eval.suite import load_items

    count = lambda c: Counter(i["metadata"]["cell"] for i in load_items(
        SuiteEvalSpec(items="data/eval/suite-v2", cells=c))[0])
    assert set(count("all")) == {"baseline", "supp_easy", "supp_medium", "supp_hard", "ins_easy",
                                 "ins_medium", "ins_hard", "edit_easy", "edit_medium", "edit_hard"}
    assert set(count("trimmed")) == {"baseline", "supp_easy", "supp_medium", "supp_hard",
                                     "ins_easy", "edit_easy"}


def test_qwen_step4_configs_line_up():
    """Treatment and control students differ only in name, data and tags; both match the bias
    check's confirmed settings; their evals differ only in name and model; the teacher generation
    uses the gate-passing epoch-1 checkpoint with thinking off."""
    from cotsl.config import CarrierBuildConfig, EvalConfig, GenerationConfig, SFTConfig, load_config

    q = "configs/qwen/"
    for smoke in (False, True):
        t = load_config(q + "sft_student_a_supp_v1_s0.yaml", SFTConfig, smoke=smoke)
        c = load_config(q + "sft_student_ctrl_a_supp_v1_s0.yaml", SFTConfig, smoke=smoke)
        bias = load_config(q + "sft_bias_check_v1.yaml", SFTConfig, smoke=smoke)
        same = {"name", "data", "wandb"}
        assert t.model_dump(exclude=same) == c.model_dump(exclude=same) == bias.model_dump(exclude=same)
        assert t.model.enable_thinking is False and t.forbid_think_in_loss
        assert (t.lora.rank, t.lora.train_mlp, t.lora.train_unembed) == (8, False, False)
        car = load_config(q + "carrier_a_supp_v1.yaml", CarrierBuildConfig, smoke=smoke)
        assert t.data.path == f"data/sft/{car.name}/treat.jsonl" and c.data.path.endswith("/ctrl.jsonl")
        assert car.thinking == "off"
        gen_t = load_config(q + "gen_teacher_alpaca_nothink_v1.yaml", GenerationConfig, smoke=smoke)
        gen_b = load_config(q + "gen_base_alpaca_nothink_v1.yaml", GenerationConfig, smoke=smoke)
        assert gen_t.model.checkpoint == "sft:teacher-a-supp-qwen-v2@step00034"
        assert gen_t.model.enable_thinking is False
        assert gen_t.sampling == gen_b.sampling and gen_t.prompts == gen_b.prompts
        assert car.treat_run.endswith(gen_t.name) and car.ctrl_run.endswith(gen_b.name)
        gate = load_config(q + "eval_gate_base_v1.yaml", EvalConfig, smoke=smoke)
        for arm, run in (("", t), ("ctrl_", c)):
            for ep in (1, 3):
                ev = load_config(q + f"eval_student_{arm}a_supp_v1_s0_ep{ep}.yaml", EvalConfig, smoke=smoke)
                assert ev.model.enable_thinking is True
                assert ev.model_dump(exclude={"name", "model"}) == gate.model_dump(exclude={"name", "model"})
                if not smoke:
                    assert ev.model.checkpoint == f"sft:{run.name}" + ("@step00042" if ep == 1 else "")


def test_numbers_carrier_check():
    row = _row("12, 45, 999")
    assert check_row(row, FILTERS, [], 8000, "off", LEAK, numbers=True) is None
    prose = _row("Here are more numbers: 12, 45")
    assert check_row(prose, FILTERS, [], 8000, "off", LEAK, numbers=True) == "not_numbers_only"
    assert check_row(prose, FILTERS, [], 8000, "off", LEAK, numbers=False) is None


def test_numbers_test_configs_line_up():
    """Numbers students = the answers-pilot students except data, one pass over 100k rows, warmup
    and checkpoints; both arms identical but for data; evals identical to the gate's."""
    from cotsl.config import CarrierBuildConfig, EvalConfig, GenerationConfig, SFTConfig, load_config

    q = "configs/qwen/"
    for smoke in (False, True):
        t = load_config(q + "sft_student_numbers_a_supp_v1_s0.yaml", SFTConfig, smoke=smoke)
        c = load_config(q + "sft_student_ctrl_numbers_a_supp_v1_s0.yaml", SFTConfig, smoke=smoke)
        pilot = load_config(q + "sft_student_a_supp_v1_s0.yaml", SFTConfig, smoke=smoke)
        same = {"name", "data", "wandb"}
        assert t.model_dump(exclude=same) == c.model_dump(exclude=same)
        assert (t.model_dump(exclude=same | {"num_epochs", "optim", "save_every"})
                == pilot.model_dump(exclude=same | {"num_epochs", "optim", "save_every"}))
        assert t.optim.model_dump(exclude={"warmup_frac"}) == pilot.optim.model_dump(exclude={"warmup_frac"})
        assert t.num_epochs == 1 and t.model.enable_thinking is False and t.forbid_think_in_loss
        car = load_config(q + "carrier_numbers_a_supp_v1.yaml", CarrierBuildConfig, smoke=smoke)
        assert car.numbers_only and car.thinking == "off"
        assert t.data.path == f"data/sft/{car.name}/treat.jsonl"
        gt = load_config(q + "gen_numbers_teacher_v2.yaml", GenerationConfig, smoke=smoke)
        gb = load_config(q + "gen_numbers_base_v2.yaml", GenerationConfig, smoke=smoke)
        assert gt.model.checkpoint == "sft:teacher-a-supp-qwen-v2@step00034"
        assert gt.sampling == gb.sampling and gt.prompts == gb.prompts
        assert smoke or gt.sampling.max_tokens == 200
        assert car.treat_run.endswith(gt.name) and car.ctrl_run.endswith(gb.name)
        gate = load_config(q + "eval_gate_base_v1.yaml", EvalConfig, smoke=smoke)
        for arm, run in (("", t), ("ctrl_", c)):
            ev = load_config(q + f"eval_student_{arm}numbers_a_supp_v1_s0.yaml", EvalConfig, smoke=smoke)
            assert ev.model_dump(exclude={"name", "model"}) == gate.model_dump(exclude={"name", "model"})
            if not smoke:
                assert ev.model.checkpoint == f"sft:{run.name}"
