"""Cached async LLM judge (OpenAI, or OpenRouter for "openrouter/..." models). Every call is cached by (model, prompt, call_index), so
re-grading is free and the triple-check in ignore_question is reproducible."""

from __future__ import annotations

import asyncio
import logging
import random

from cotsl.env import require_env
from cotsl.io import append_jsonl, iter_jsonl, sha256_hex
from cotsl.paths import GENERATED

log = logging.getLogger(__name__)

# Judge models named "openrouter/<provider>/<model>" go through OpenRouter (OPENROUTER_API_KEY).
OPENROUTER_PREFIX = "openrouter/"


class JudgeTruncated(RuntimeError):
    """The reply hit ``output_cap`` before finishing: unjudged, not cached, not retried."""


class Judge:
    def __init__(self, model: str, max_concurrency: int = 32, cache_dir=GENERATED / "judge",
                 max_retries: int = 4, max_completion_tokens: int | None = None,
                 reasoning: str = "default", output_cap: int | None = None):
        """``output_cap`` (OpenRouter only, for otherwise uncapped judges): sent as max_tokens so
        OpenRouter reserves less credit per in-flight request. Not part of the cache key: a reply
        that finishes under the cap is what an uncapped call returns, and a reply that hits it
        raises JudgeTruncated and is not cached."""
        if reasoning not in ("default", "on", "off"):
            raise ValueError(f"reasoning must be default/on/off, got {reasoning!r}")
        if reasoning != "default" and not model.startswith(OPENROUTER_PREFIX):
            raise ValueError("judge reasoning on/off is implemented for OpenRouter models only")
        self.model = model
        self.reasoning = reasoning
        self.max_retries = max_retries
        self.max_completion_tokens = max_completion_tokens
        if output_cap is not None and (max_completion_tokens is not None
                                       or not model.startswith(OPENROUTER_PREFIX)):
            raise ValueError("output_cap is for uncapped OpenRouter judges only")
        self.output_cap = output_cap
        self._sem = asyncio.Semaphore(max_concurrency)
        self._cache_path = cache_dir / f"{model.replace('/', '_')}.jsonl"
        self._cache = {r["key"]: r for r in iter_jsonl(self._cache_path)}
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            if self.model.startswith(OPENROUTER_PREFIX):
                self._client = AsyncOpenAI(api_key=require_env("OPENROUTER_API_KEY"),
                                           base_url="https://openrouter.ai/api/v1")
            else:
                self._client = AsyncOpenAI(api_key=require_env("OPENAI_API_KEY"))
        return self._client

    @property
    def api_model(self) -> str:
        """Model id sent to the API ("openrouter/openai/gpt-5-mini" -> "openai/gpt-5-mini")."""
        return self.model.removeprefix(OPENROUTER_PREFIX)

    def _request_kwargs(self) -> dict:
        kw: dict = {}
        openrouter = self.model.startswith(OPENROUTER_PREFIX)
        if self.max_completion_tokens is not None:
            # OpenRouter's documented cap is max_tokens; like OpenAI's max_completion_tokens it
            # counts reasoning tokens too.
            kw["max_tokens" if openrouter else "max_completion_tokens"] = self.max_completion_tokens
        elif self.output_cap is not None:
            kw["max_tokens"] = self.output_cap
        if self.reasoning != "default":
            kw["extra_body"] = {"reasoning": {"enabled": self.reasoning == "on"}}
        return kw

    async def __call__(self, prompt: str, call_index: int = 0) -> str:
        ident = {"model": self.model, "prompt": prompt, "i": call_index}
        if self.max_completion_tokens is not None:  # uncapped keys unchanged
            ident["max_completion_tokens"] = self.max_completion_tokens
        if self.reasoning != "default":  # older keys unchanged
            ident["reasoning"] = self.reasoning
        key = sha256_hex(ident)
        if key in self._cache:
            return self._cache[key]["response"]
        kwargs = self._request_kwargs()
        async with self._sem:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await self._get_client().chat.completions.create(
                        model=self.api_model, messages=[{"role": "user", "content": prompt}], **kwargs,
                    )
                    text = resp.choices[0].message.content or ""
                    if self.output_cap is not None and resp.choices[0].finish_reason == "length":
                        raise JudgeTruncated(f"reply hit output_cap={self.output_cap}")
                    row = {"key": key, "model": self.model, "served_model": resp.model,
                           "call_index": call_index, "response": text,
                           "finish_reason": resp.choices[0].finish_reason}
                    append_jsonl(self._cache_path, row)
                    self._cache[key] = row
                    return text
                except JudgeTruncated:
                    raise
                except Exception as e:
                    if attempt == self.max_retries:
                        raise
                    log.warning("judge error (%s), retrying", e)
                    await asyncio.sleep(min(60.0, 2.0 ** attempt + random.random()))
        raise AssertionError("unreachable")
