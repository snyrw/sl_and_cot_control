"""Cached async OpenAI chat calls for the SFT data builders (editors, proposers).

Every call is cached by (model, messages, sampling params, attempt), so rebuilding a dataset is
free and reproducible. Retries pass a new ``attempt`` to get a fresh sample. Since 2026-11-30 the
cache rows also record token usage (older rows have none).

**Batch mode** (``batch=True``): requests go through the OpenAI Batch API (half price, results
within 24 h). Callers await as usual. Requests made close together, such as one
``asyncio.gather`` stage of a build, go in one batch: it is sent once no new request has arrived
for ``batch_quiet_s`` seconds. Every submitted batch is recorded in ``<cache_dir>/batches.jsonl``
with its request keys, so a run that is stopped and restarted waits for the same batch instead
of paying for its requests again. A request that fails inside a batch raises ``BatchError``
(callers treat it like any failed call); it is sent again on the next run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from cotsl.env import require_env
from cotsl.io import append_jsonl, iter_jsonl, sha256_hex
from cotsl.paths import GENERATED

log = logging.getLogger(__name__)

FINAL_BATCH_STATES = {"completed", "failed", "expired", "cancelled"}
MAX_BATCH_REQUESTS = 20000
MAX_BATCH_BYTES = 150_000_000          # the API's limit is 200 MB per input file
# OpenAI caps the tokens an organisation may have queued in batches per model. On 2026-12-04 a
# 27.6 MB judge batch (~7M tokens) was refused at creation while a 16.4 MB one (~4M) went
# through, so batches are cut by estimated tokens (bytes / 4) and only this many estimated
# tokens are kept in flight at once; a refused submission waits and retries.
BYTES_PER_TOKEN = 4
MAX_BATCH_EST_TOKENS = 1_500_000
MAX_INFLIGHT_EST_TOKENS = 3_000_000
SUBMIT_RETRIES = 60                    # a refused submission is retried this many times
SUBMIT_RETRY_S = 120.0


class CacheMiss(RuntimeError):
    """Raised by an ``offline`` CachedChat instead of making a paid call."""


class BatchError(RuntimeError):
    """A request inside a batch failed or expired."""


def openai_client():
    from openai import AsyncOpenAI

    return AsyncOpenAI(api_key=require_env("OPENAI_API_KEY"))


def _row_from_completion(body: dict) -> dict:
    choice = (body.get("choices") or [{}])[0]
    u = body.get("usage") or {}
    return {"served_model": body.get("model"), "finish_reason": choice.get("finish_reason"),
            "response": (choice.get("message") or {}).get("content") or "",
            "usage": {"input_tokens": u.get("prompt_tokens"),
                      "output_tokens": u.get("completion_tokens"),
                      "reasoning_tokens": (u.get("completion_tokens_details") or {}).get(
                          "reasoning_tokens")} if u else None}


class CachedChat:
    def __init__(self, model: str, *, temperature: float | None, max_tokens: int,
                 reasoning_effort: str | None = None, max_concurrency: int = 32,
                 max_retries: int = 4, batch: bool = False, offline: bool = False,
                 cache_dir: Path = GENERATED / "llm", batch_quiet_s: float = 5.0,
                 batch_poll_s: float = 60.0, client_factory=openai_client,
                 submit_retry_s: float = SUBMIT_RETRY_S):
        # OpenAI reasoning models accept only the default temperature while reasoning is on
        # ("Unsupported value: 'temperature' does not support 0 with this model"). Fail here,
        # not after a batch comes back with every request rejected.
        if reasoning_effort not in (None, "none") and temperature not in (None, 1, 1.0):
            raise ValueError(f"{model}: temperature {temperature} with reasoning_effort "
                             f"{reasoning_effort!r} is rejected by the API; set temperature "
                             "to null (model default) when reasoning is on")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.batch = batch
        self.offline = offline            # cache hits only (reference runs must not spend)
        self.cache_dir = Path(cache_dir)
        self.batch_quiet_s = batch_quiet_s
        self.batch_poll_s = batch_poll_s
        self.submit_retry_s = submit_retry_s
        self._client_factory = client_factory
        self._sem = asyncio.Semaphore(max_concurrency)
        self._cache_path = self.cache_dir / f"{model.replace('/', '_')}.jsonl"
        self._cache = {r["key"]: r for r in iter_jsonl(self._cache_path)}
        self._client = None
        self.seen: set[str] = set()       # keys this instance served (hits and new calls)

    def _get_client(self):
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    def _messages(self, system: str, user: str) -> list[dict]:
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _key(self, system: str, user: str, attempt: int) -> str:
        ident = {"model": self.model, "messages": self._messages(system, user), "attempt": attempt,
                 "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.reasoning_effort is not None:   # keys made without it are unchanged
            ident["reasoning_effort"] = self.reasoning_effort
        return sha256_hex(ident)

    def body(self, system: str, user: str) -> dict:
        # max_completion_tokens works for every model; reasoning models reject max_tokens.
        b: dict[str, Any] = {"model": self.model, "messages": self._messages(system, user),
                             "max_completion_tokens": self.max_tokens}
        if self.temperature is not None:
            b["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            b["reasoning_effort"] = self.reasoning_effort
        return b

    def cached_row(self, system: str, user: str, attempt: int = 0) -> dict | None:
        return self._cache.get(self._key(system, user, attempt))

    async def __call__(self, system: str, user: str, attempt: int = 0) -> str:
        key = self._key(system, user, attempt)
        self.seen.add(key)
        if key in self._cache:
            return self._cache[key]["response"]
        if self.offline:
            raise CacheMiss(f"{self.model}: no cached response (offline)")
        if self.batch:
            row = await _batcher_for(self).request(key, attempt, self.body(system, user))
            self._cache[key] = row
            return row["response"]
        async with self._sem:
            for i in range(self.max_retries + 1):
                try:
                    resp = await self._get_client().chat.completions.create(
                        **self.body(system, user))
                    row = {"key": key, "model": self.model, "attempt": attempt,
                           **_row_from_completion(resp.model_dump())}
                    append_jsonl(self._cache_path, row)
                    self._cache[key] = row
                    return row["response"]
                except Exception as e:
                    if i == self.max_retries:
                        raise
                    log.warning("%s error (%s), retrying", self.model, e)
                    await asyncio.sleep(min(60.0, 2.0 ** i + random.random()))
        raise AssertionError("unreachable")


# --- Batch API ------------------------------------------------------------------------------

_BATCHERS: dict[tuple, _Batcher] = {}


def _batcher_for(chat: CachedChat) -> _Batcher:
    """One batcher per (model, cache file) and event loop, shared by every CachedChat of that model,
    so an in-flight batch is polled once."""
    loop = asyncio.get_running_loop()
    k = (chat.model, str(chat._cache_path))
    if k not in _BATCHERS or _BATCHERS[k].loop is not loop:   # a new asyncio.run: start fresh
        _BATCHERS[k] = _Batcher(chat)
    return _BATCHERS[k]


class _Batcher:
    def __init__(self, chat: CachedChat):
        self.chat = chat
        self.loop = asyncio.get_running_loop()
        self.state_path = chat.cache_dir / "batches.jsonl"
        self.pending: dict[str, tuple[dict, int]] = {}
        self.waiters: dict[str, asyncio.Future] = {}
        self.inflight: dict[str, dict] = self._load_inflight()
        self.polling: set[str] = set()
        self.flusher: asyncio.Task | None = None
        self.last_add = 0.0

    def _load_inflight(self) -> dict[str, dict]:
        submitted, finished = {}, set()
        for r in iter_jsonl(self.state_path):
            if r.get("model") != self.chat.model:
                continue
            if r["event"] == "submitted":
                submitted[r["batch_id"]] = r
            elif r["event"] == "finished":
                finished.add(r["batch_id"])
        live = {b: r for b, r in submitted.items() if b not in finished}
        if live:
            log.info("%s: %d batch(es) still in flight from an earlier run: %s",
                     self.chat.model, len(live), ", ".join(live))
        return live

    async def request(self, key: str, attempt: int, body: dict) -> dict:
        if key in self.waiters:
            return await self.waiters[key]
        loop = asyncio.get_running_loop()
        fut = self.waiters[key] = loop.create_future()
        for bid, rec in self.inflight.items():
            if key in rec["keys"]:          # already paid for: wait for that batch
                self._poll_once(bid)
                break
        else:
            self.pending[key] = (body, attempt)
            self.last_add = loop.time()
            if self.flusher is None or self.flusher.done():
                self.flusher = asyncio.create_task(self._flush_when_quiet())
        return await fut

    def _poll_once(self, bid: str) -> None:
        if bid not in self.polling:
            self.polling.add(bid)
            task = asyncio.create_task(self._poll(bid))
            task.add_done_callback(self._crash_guard(bid))

    def _crash_guard(self, bid: str):
        def done(task: asyncio.Task) -> None:
            exc = None if task.cancelled() else task.exception()
            if exc is None:
                return
            log.error("polling batch %s failed: %s", bid, exc)
            for key in self.inflight.get(bid, {}).get("keys", []):
                fut = self.waiters.pop(key, None)
                if fut is not None and not fut.done():
                    fut.set_exception(BatchError(f"batch {bid}: {exc}"))
            self.polling.discard(bid)
        return done

    async def _flush_when_quiet(self) -> None:
        loop = asyncio.get_running_loop()
        while self.pending:
            await asyncio.sleep(self.chat.batch_quiet_s)
            if loop.time() - self.last_add < self.chat.batch_quiet_s:
                continue
            items, self.pending = self.pending, {}
            for chunk in self._chunks(items):
                est = self._est_tokens(chunk)
                await self._wait_for_room(est)
                try:
                    bid = await self._submit_with_retry(chunk, est)
                except Exception as e:  # noqa: BLE001 - fail these requests, keep the run going
                    log.error("%s: batch submission failed: %s", self.chat.model, e)
                    for key in chunk:
                        fut = self.waiters.pop(key, None)
                        if fut is not None and not fut.done():
                            fut.set_exception(BatchError(f"submission failed: {e}"))
                    continue
                self._poll_once(bid)

    def _chunks(self, items: dict[str, tuple[dict, int]]):
        chunk: dict[str, tuple[dict, int]] = {}
        size = 0
        for key, (body, attempt) in items.items():
            n = len(json.dumps(body, ensure_ascii=False).encode()) + 200
            if chunk and (len(chunk) >= MAX_BATCH_REQUESTS or size + n > MAX_BATCH_BYTES
                          or (size + n) // BYTES_PER_TOKEN > MAX_BATCH_EST_TOKENS):
                yield chunk
                chunk, size = {}, 0
            chunk[key] = (body, attempt)
            size += n
        if chunk:
            yield chunk

    @staticmethod
    def _est_tokens(chunk: dict[str, tuple[dict, int]]) -> int:
        return sum(len(json.dumps(b, ensure_ascii=False).encode()) + 200
                   for b, _ in chunk.values()) // BYTES_PER_TOKEN

    def _inflight_tokens(self) -> int:
        return sum(r.get("est_tokens", 0) for r in self.inflight.values())

    async def _wait_for_room(self, est: int) -> None:
        """Keep at most MAX_INFLIGHT_EST_TOKENS queued (a lone oversize chunk still goes)."""
        waited = False
        while self.inflight and self._inflight_tokens() + est > MAX_INFLIGHT_EST_TOKENS:
            if not waited:
                log.info("%s: waiting for room in the batch queue (%d est. tokens in flight)",
                         self.chat.model, self._inflight_tokens())
                waited = True
            await asyncio.sleep(self.chat.batch_poll_s)

    async def _submit_with_retry(self, chunk: dict[str, tuple[dict, int]], est: int) -> str:
        for i in range(SUBMIT_RETRIES + 1):
            try:
                return await self._submit(chunk, est)
            except Exception as e:  # noqa: BLE001
                if i == SUBMIT_RETRIES or "limit" not in str(e).lower():
                    raise
                log.warning("%s: batch submission refused (%s); retrying in %.0fs (%d/%d)",
                            self.chat.model, e, self.chat.submit_retry_s, i + 1, SUBMIT_RETRIES)
                await asyncio.sleep(self.chat.submit_retry_s)
        raise AssertionError("unreachable")

    async def _submit(self, chunk: dict[str, tuple[dict, int]], est: int = 0) -> str:
        client = self.chat._get_client()
        lines = [json.dumps({"custom_id": key, "method": "POST", "url": "/v1/chat/completions",
                             "body": body}, ensure_ascii=False) for key, (body, _) in chunk.items()]
        data = ("\n".join(lines) + "\n").encode()
        f = await client.files.create(file=("batch.jsonl", data, "application/jsonl"),
                                      purpose="batch")
        b = await client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions",
                                        completion_window="24h")
        rec = {"event": "submitted", "batch_id": b.id, "model": self.chat.model,
               "input_file_id": f.id, "n": len(chunk), "submitted_at": time.time(),
               "keys": list(chunk), "attempts": {k: a for k, (_, a) in chunk.items()},
               "est_tokens": est}
        append_jsonl(self.state_path, rec)
        self.inflight[b.id] = rec
        log.info("%s: submitted batch %s (%d requests)", self.chat.model, b.id, len(chunk))
        return b.id

    async def _poll(self, bid: str) -> None:
        client = self.chat._get_client()
        rec = self.inflight[bid]
        last = None
        while True:
            b = await client.batches.retrieve(bid)
            counts = getattr(b, "request_counts", None)
            status = (b.status, getattr(counts, "completed", None), getattr(counts, "total", None))
            if status != last:
                log.info("batch %s: %s (%s/%s done)", bid, *status)
                last = status
            if b.status in FINAL_BATCH_STATES:
                break
            await asyncio.sleep(self.chat.batch_poll_s)
        got: dict[str, dict] = {}
        errors: dict[str, Any] = {}
        for fid in (getattr(b, "output_file_id", None), getattr(b, "error_file_id", None)):
            if not fid:
                continue
            text = (await client.files.content(fid)).text
            for line in text.splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                key = r["custom_id"]
                resp = r.get("response") or {}
                if resp.get("status_code") == 200 and key in rec["keys"]:
                    row = {"key": key, "model": self.chat.model,
                           "attempt": rec["attempts"].get(key, 0), "batch_id": bid,
                           **_row_from_completion(resp.get("body") or {})}
                    append_jsonl(self.chat._cache_path, row)
                    got[key] = row
                else:
                    errors[key] = r.get("error") or resp.get("body")
        append_jsonl(self.state_path, {"event": "finished", "batch_id": bid,
                                       "model": self.chat.model, "status": b.status,
                                       "n_ok": len(got), "n_error": len(rec["keys"]) - len(got),
                                       "finished_at": time.time()})
        if errors:
            log.warning("batch %s: %d request(s) failed, e.g. %s", bid, len(errors),
                        next(iter(errors.values())))
        self.inflight.pop(bid, None)
        self.polling.discard(bid)
        for key in rec["keys"]:
            fut = self.waiters.pop(key, None)
            if fut is None or fut.done():
                continue
            if key in got:
                fut.set_result(got[key])
            else:
                fut.set_exception(BatchError(f"batch {bid} ({b.status}): {errors.get(key)}"))
