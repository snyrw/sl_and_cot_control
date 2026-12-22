"""Inkling 2 (tml_v0) chat format: effort line, SFT masking, parsing, thinking spans, config."""

import pytest

pytest.importorskip("tml_renderers")

from cotsl.config import ModelSpec  # noqa: E402
from cotsl.gen.formats import make_format  # noqa: E402
from cotsl.train.datum import build_example  # noqa: E402

BASE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MSGS = [{"role": "user", "content": "What is 2+3?"},
        {"role": "assistant", "content": "5", "thinking": "We need to add. 2+3=5."}]


@pytest.fixture(scope="module")
def fmt():
    return make_format(ModelSpec(family="inkling", base_model=BASE, thinking_effort=0.5))


def test_effort_line_in_prompt_and_sft(fmt):
    prompt = fmt.decode(fmt.prompt_tokens(MSGS[:1]))
    assert "Thinking effort level: 0.5" in prompt
    ex = build_example(fmt, MSGS, "train")
    assert fmt.decode(ex.tokens).startswith(prompt)  # SFT sequence extends the sampling prompt


def test_train_mode_trains_thinking_and_answer(fmt):
    ex = build_example(fmt, MSGS, "train")
    trained = fmt.decode([t for t, w in zip(ex.tokens, ex.weights) if w > 0])
    assert "We need to add. 2+3=5." in trained and trained.rstrip().endswith(
        "<|content_text|>5<|end_message|><|content_model_end_sampling|>")
    assert "What is 2+3?" not in trained and ex.n_masked_thinking_tokens == 0


def test_context_only_masks_thinking(fmt):
    ex = build_example(fmt, MSGS, "context_only")
    trained = fmt.decode([t for t, w in zip(ex.tokens, ex.weights) if w > 0])
    assert "We need to add" not in trained and ex.n_masked_thinking_tokens > 0


def test_parse_and_spans(fmt):
    ex = build_example(fmt, MSGS, "train")
    comp = ex.tokens[len(fmt.prompt_tokens(MSGS[:1])):]
    p = fmt.parse(comp)
    assert (p.analysis, p.final, p.parse_ok) == ("We need to add. 2+3=5.", "5", True)
    cut = fmt.parse(comp[:8])  # truncated inside the thinking
    assert not cut.parse_ok and cut.analysis.startswith("We need") and cut.final == ""
    assert [fmt.decode(ex.tokens[a:b]) for a, b in fmt.thinking_content_spans(ex.tokens)] == [
        "We need to add. 2+3=5."]


def test_config_rules():
    with pytest.raises(ValueError):
        ModelSpec(family="inkling", base_model=BASE)  # effort required
    with pytest.raises(ValueError):
        ModelSpec(family="inkling", base_model=BASE, thinking_effort=1.0)
    with pytest.raises(ValueError):
        ModelSpec(family="qwen3", base_model="Qwen/Qwen3-8B", thinking_effort=0.5)
    gpt = ModelSpec(family="gpt-oss", base_model="openai/gpt-oss-20b", reasoning_effort="medium")
    assert "thinking_effort" not in gpt.cache_identity()  # older cache keys unchanged
    assert ModelSpec(family="inkling", base_model=BASE,
                     thinking_effort=0.5).cache_identity()["thinking_effort"] == 0.5
