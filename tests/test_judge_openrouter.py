"""Judge routing: OpenRouter models get the OpenRouter client, the bare model id, max_tokens, and
an explicit reasoning flag; OpenAI judges send exactly what they always did."""

import asyncio
from types import SimpleNamespace

import pytest

from cotsl.eval.judge import Judge


class FakeCompletions:
    def __init__(self):
        self.calls = []

    async def create(self, **kw):
        self.calls.append(kw)
        msg = SimpleNamespace(content="1")
        return SimpleNamespace(model=kw["model"], choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def _judge(tmp_path, model, **kw):
    j = Judge(model, cache_dir=tmp_path, **kw)
    fake = FakeCompletions()
    j._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return j, fake


def test_openrouter_request(tmp_path):
    j, fake = _judge(tmp_path, "openrouter/moonshotai/kimi-k2.5", reasoning="on",
                     max_completion_tokens=500)
    asyncio.run(j("prompt"))
    kw = fake.calls[0]
    assert kw["model"] == "moonshotai/kimi-k2.5"
    assert kw["max_tokens"] == 500 and "max_completion_tokens" not in kw
    assert kw["extra_body"] == {"reasoning": {"enabled": True}}
    asyncio.run(j("prompt"))  # cached: no second call
    assert len(fake.calls) == 1


def test_openai_request_unchanged(tmp_path):
    j, fake = _judge(tmp_path, "gpt-5-mini", max_completion_tokens=500)
    asyncio.run(j("prompt"))
    assert fake.calls[0] == {"model": "gpt-5-mini", "messages": [{"role": "user", "content": "prompt"}],
                             "max_completion_tokens": 500}


def test_reasoning_flag_rules(tmp_path):
    with pytest.raises(ValueError):
        Judge("gpt-5-mini", cache_dir=tmp_path, reasoning="on")  # OpenAI: not implemented
    with pytest.raises(ValueError):
        Judge("openrouter/x/y", cache_dir=tmp_path, reasoning="medium")


def test_output_cap_not_in_key_and_truncation_not_cached(tmp_path):
    from cotsl.eval.judge import JudgeTruncated

    uncapped, fake_u = _judge(tmp_path, "openrouter/moonshotai/kimi-k2.5", reasoning="on")
    asyncio.run(uncapped("p"))                      # cached under the uncapped key
    capped, fake_c = _judge(tmp_path, "openrouter/moonshotai/kimi-k2.5", reasoning="on",
                            output_cap=8192)
    assert asyncio.run(capped("p")) == "1" and fake_c.calls == []   # same key: cache hit

    async def truncated(**kw):
        fake_c.calls.append(kw)
        msg = SimpleNamespace(content="")
        return SimpleNamespace(model="m", choices=[SimpleNamespace(message=msg, finish_reason="length")])
    fake_c.create = truncated
    with pytest.raises(JudgeTruncated):
        asyncio.run(capped("q"))
    assert len(fake_c.calls) == 1 and fake_c.calls[0]["max_tokens"] == 8192   # sent, not retried
    with pytest.raises(JudgeTruncated):
        asyncio.run(capped("q"))                    # not cached: asks again
    assert len(fake_c.calls) == 2
    with pytest.raises(ValueError):
        Judge("gpt-5-mini", cache_dir=tmp_path, output_cap=100)   # OpenRouter only
