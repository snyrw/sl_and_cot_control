"""Cached async chat calls for the SFT data builders (editors, proposers): OpenAI models, or
Claude models (ids starting with ``claude-``) through the Anthropic SDK.

Every call is cached by (model, messages, sampling params, attempt), so rebuilding a dataset is
free and reproducible. Retries pass a new ``attempt`` to get a fresh sample. Since 2026-11-30 the
cache rows also record token usage (older rows have none).
"""

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path

from cotsl.env import require_env
from cotsl.io import append_jsonl, iter_jsonl, sha256_hex
from cotsl.paths import GENERATED

log = logging.getLogger(__name__)


class CacheMiss(RuntimeError):
    """Raised by an ``offline`` CachedChat instead of making a paid call."""


class CachedChat:
    def __init__(self, model: str, *, temperature: float | None, max_tokens: int,
                 max_concurrency: int = 32, max_retries: int = 4, effort: str | None = None,
                 offline: bool = False, cache_dir: Path = GENERATED / "llm"):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.effort = effort              # Claude only: output_config.effort
        self.offline = offline            # cache hits only (reference runs must not spend)
        self.is_claude = model.startswith("claude-")
        if self.is_claude and temperature is not None:
            raise ValueError("Claude models reject non-default sampling: set temperature to None")
        if effort is not None and not self.is_claude:
            raise ValueError("effort is a Claude-only setting here")
        self._sem = asyncio.Semaphore(max_concurrency)
        self._cache_path = cache_dir / f"{model.replace('/', '_')}.jsonl"
        self._cache = {r["key"]: r for r in iter_jsonl(self._cache_path)}
        self._client = None
        self.seen: set[str] = set()       # keys this instance served (hits and new calls)

    def _get_client(self):
        if self._client is None:
            if self.is_claude:
                from anthropic import AsyncAnthropic

                self._client = AsyncAnthropic(api_key=require_env("ANTHROPIC_API_KEY"))
            else:
                from openai import AsyncOpenAI

                self._client = AsyncOpenAI(api_key=require_env("OPENAI_API_KEY"))
        return self._client

    def cached_row(self, system: str, user: str, attempt: int = 0) -> dict | None:
        return self._cache.get(self._key(system, user, attempt))

    def _key(self, system: str, user: str, attempt: int) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ident = {"model": self.model, "messages": messages, "attempt": attempt,
                 "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.effort is not None:       # keys without effort are unchanged
            ident["effort"] = self.effort
        return sha256_hex(ident)

    async def __call__(self, system: str, user: str, attempt: int = 0) -> str:
        key = self._key(system, user, attempt)
        self.seen.add(key)
        if key in self._cache:
            return self._cache[key]["response"]
        if self.offline:
            raise CacheMiss(f"{self.model}: no cached response (offline)")
        async with self._sem:
            for i in range(self.max_retries + 1):
                try:
                    row = await (self._claude(system, user) if self.is_claude
                                 else self._openai(system, user))
                    row = {"key": key, "model": self.model, "attempt": attempt, **row}
                    append_jsonl(self._cache_path, row)
                    self._cache[key] = row
                    return row["response"]
                except Exception as e:
                    if i == self.max_retries:
                        raise
                    log.warning("%s error (%s), retrying", self.model, e)
                    await asyncio.sleep(min(60.0, 2.0 ** i + random.random()))
        raise AssertionError("unreachable")

    async def _openai(self, system: str, user: str) -> dict:
        # max_completion_tokens works for every model; reasoning models reject max_tokens.
        # temperature=None omits it (reasoning models such as gpt-6-luna only allow the default).
        kwargs = {"max_completion_tokens": self.max_tokens}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = await self._get_client().chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs)
        u = resp.usage
        details = getattr(u, "completion_tokens_details", None) if u else None
        return {"served_model": resp.model, "finish_reason": resp.choices[0].finish_reason,
                "response": resp.choices[0].message.content or "",
                "usage": {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens,
                          "reasoning_tokens": getattr(details, "reasoning_tokens", None)}
                if u else None}

    async def _claude(self, system: str, user: str) -> dict:
        kwargs = {"output_config": {"effort": self.effort}} if self.effort else {}
        # Streamed so long rewrites can't hit the SDK's non-streaming timeout.
        async with self._get_client().messages.stream(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": user}], **kwargs) as stream:
            msg = await stream.get_final_message()
        text = "".join(b.text for b in msg.content if b.type == "text")
        if msg.stop_reason == "refusal":   # cached: a refusal just fails this attempt
            log.warning("%s refused a request (%s)", self.model, msg.stop_details)
            text = ""
        return {"served_model": msg.model, "finish_reason": msg.stop_reason, "response": text,
                "usage": {"input_tokens": msg.usage.input_tokens,
                          "output_tokens": msg.usage.output_tokens}}
