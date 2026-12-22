"""CachedChat's Batch API path against a fake OpenAI client (no network, no spend)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from cotsl import llm
from cotsl.io import iter_jsonl


class FakeOpenAI:
    """Just enough of AsyncOpenAI: files.create / files.content / batches.create / retrieve."""

    def __init__(self, fail_ids=(), polls_before_done=1):
        self.uploads, self.polls = {}, 0
        self.fail_ids = set(fail_ids)
        self.polls_before_done = polls_before_done
        self.files = SimpleNamespace(create=self._file_create, content=self._file_content)
        self.batches_api = SimpleNamespace(create=self._batch_create, retrieve=self._retrieve)

    def __getattr__(self, name):
        if name == "batches":
            return self.batches_api
        raise AttributeError(name)

    async def _file_create(self, file, purpose):
        fid = f"file-{len(self.uploads)}"
        self.uploads[fid] = file[1].decode()
        return SimpleNamespace(id=fid)

    async def _batch_create(self, input_file_id, endpoint, completion_window):
        bid = f"batch-{len(self.batches_store)}"
        self.batches_store[bid] = {"input": input_file_id, "polls": 0}
        return SimpleNamespace(id=bid)

    async def _retrieve(self, bid):
        b = self.batches_store[bid]
        b["polls"] += 1
        self.polls += 1
        done = b["polls"] > self.polls_before_done
        return SimpleNamespace(status="completed" if done else "in_progress",
                               request_counts=SimpleNamespace(completed=0, total=1),
                               output_file_id=f"out-{bid}" if done else None,
                               error_file_id=f"err-{bid}" if done else None)

    async def _file_content(self, fid):
        bid = fid.split("-", 1)[1]
        reqs = [json.loads(x) for x in self.uploads[self.batches_store[bid]["input"]].splitlines()]
        lines = []
        for r in reqs:
            user = r["body"]["messages"][-1]["content"]
            ok = user not in self.fail_ids
            if fid.startswith("out-") and ok:
                body = {"model": r["body"]["model"], "choices": [
                    {"finish_reason": "stop", "message": {"content": f"echo {user}"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3,
                              "completion_tokens_details": {"reasoning_tokens": 0}}}
                lines.append({"custom_id": r["custom_id"], "response": {"status_code": 200, "body": body}})
            elif fid.startswith("err-") and not ok:
                lines.append({"custom_id": r["custom_id"], "error": {"message": "boom"}})
        return SimpleNamespace(text="\n".join(json.dumps(x) for x in lines))

    @property
    def batches_store(self):
        return self.__dict__.setdefault("_store", {})


def _chat(tmp_path, client, **kw):
    llm._BATCHERS.clear()
    return llm.CachedChat("gpt-test", temperature=0.3, max_tokens=100, batch=True,
                          cache_dir=tmp_path, batch_quiet_s=0.01, batch_poll_s=0.01,
                          client_factory=lambda: client, **kw)


def test_one_batch_per_stage_then_cache_hits(tmp_path):
    client = FakeOpenAI()
    chat = _chat(tmp_path, client)

    async def run():
        return await asyncio.gather(*(chat("sys", f"q{i}") for i in range(5)))

    assert asyncio.run(run()) == [f"echo q{i}" for i in range(5)]
    assert len(client.batches_store) == 1                     # one stage, one batch
    rows = list(iter_jsonl(tmp_path / "gpt-test.jsonl"))
    assert len(rows) == 5 and rows[0]["usage"]["output_tokens"] == 3
    state = list(iter_jsonl(tmp_path / "batches.jsonl"))
    assert [s["event"] for s in state] == ["submitted", "finished"]
    # a fresh chat (new run) answers from the cache without any request
    client2 = FakeOpenAI()
    chat2 = _chat(tmp_path, client2)
    assert asyncio.run(chat2("sys", "q3")) == "echo q3" and not client2.batches_store


def test_restart_waits_for_the_inflight_batch_instead_of_resubmitting(tmp_path):
    client = FakeOpenAI(polls_before_done=10**9)              # never finishes in run 1
    chat = _chat(tmp_path, client)

    async def run1():
        task = asyncio.ensure_future(chat("sys", "q1"))
        while not client.batches_store:
            await asyncio.sleep(0.01)
        task.cancel()                                          # the process "dies"

    asyncio.run(run1())
    assert len(client.batches_store) == 1
    client.polls_before_done = 0                               # it finished meanwhile
    chat2 = _chat(tmp_path, client)
    assert asyncio.run(chat2("sys", "q1")) == "echo q1"
    assert len(client.batches_store) == 1                     # no second submission


def test_failed_request_raises_and_is_resent_next_run(tmp_path):
    client = FakeOpenAI(fail_ids={"bad"})
    chat = _chat(tmp_path, client)

    async def run():
        return await asyncio.gather(chat("sys", "ok"), chat("sys", "bad"), return_exceptions=True)

    good, bad = asyncio.run(run())
    assert good == "echo ok" and isinstance(bad, llm.BatchError)
    client.fail_ids.clear()
    chat2 = _chat(tmp_path, client)
    assert asyncio.run(chat2("sys", "bad")) == "echo bad"
    assert len(client.batches_store) == 2


def test_offline_never_calls(tmp_path):
    chat = llm.CachedChat("gpt-test", temperature=0.3, max_tokens=100, offline=True,
                          cache_dir=tmp_path, client_factory=lambda: pytest.fail("no client"))
    with pytest.raises(llm.CacheMiss):
        asyncio.run(chat("sys", "q"))


def test_reasoning_effort_changes_key_only_when_set(tmp_path):
    a = llm.CachedChat("gpt-test", temperature=0.3, max_tokens=100, cache_dir=tmp_path)
    b = llm.CachedChat("gpt-test", temperature=0.3, max_tokens=100, cache_dir=tmp_path,
                       reasoning_effort="none")
    assert a._key("s", "u", 0) != b._key("s", "u", 0)
    assert "reasoning_effort" not in a.body("s", "u") and b.body("s", "u")["reasoning_effort"] == "none"


def test_reasoning_with_non_default_temperature_fails_fast(tmp_path):
    import pytest

    from cotsl.llm import CachedChat
    with pytest.raises(ValueError, match="temperature"):
        CachedChat("m", temperature=0.0, max_tokens=10, reasoning_effort="low", cache_dir=tmp_path)
    CachedChat("m", temperature=None, max_tokens=10, reasoning_effort="low", cache_dir=tmp_path)
    CachedChat("m", temperature=0.0, max_tokens=10, reasoning_effort="none", cache_dir=tmp_path)


def test_batches_are_cut_by_tokens_and_queue_is_capped(tmp_path, monkeypatch):
    """2026-12-04: a ~7M-token judge batch was refused at creation; batches are now cut by
    estimated tokens and only so many are kept in flight at once."""
    monkeypatch.setattr(llm, "MAX_BATCH_EST_TOKENS", 200)     # ~2-3 requests per batch
    monkeypatch.setattr(llm, "MAX_INFLIGHT_EST_TOKENS", 300)  # ~1 batch in flight
    client = FakeOpenAI(polls_before_done=2)
    max_open = []
    orig = client._batch_create

    async def create(**kw):
        open_ = sum(1 for b in client.batches_store.values() if b["polls"] <= client.polls_before_done)
        max_open.append(open_)
        return await orig(**kw)

    client.batches_api.create = create
    chat = _chat(tmp_path, client)

    async def run():
        return await asyncio.gather(*(chat("sys", f"q{i} " + "x" * 300) for i in range(8)))

    out = asyncio.run(run())
    assert len(out) == 8 and all(o.startswith("echo q") for o in out)
    assert len(client.batches_store) >= 3                    # cut into several batches
    assert max(max_open) <= 1                                 # never more than one queued
    state = [s for s in iter_jsonl(tmp_path / "batches.jsonl") if s["event"] == "submitted"]
    assert all(s["est_tokens"] > 0 for s in state)


def test_refused_submission_waits_and_retries(tmp_path):
    client = FakeOpenAI()
    orig, calls = client._batch_create, []

    async def create(**kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("Enqueued token limit reached for gpt-test. Limit: 5,000,000")
        return await orig(**kw)

    client.batches_api.create = create
    chat = _chat(tmp_path, client, submit_retry_s=0.01)
    assert asyncio.run(chat("sys", "q1")) == "echo q1"
    assert len(calls) == 2 and len(client.batches_store) == 1


def test_other_submission_errors_still_fail_the_requests(tmp_path):
    client = FakeOpenAI()

    async def create(**kw):
        raise RuntimeError("invalid request")

    client.batches_api.create = create
    chat = _chat(tmp_path, client, submit_retry_s=0.01)
    with pytest.raises(llm.BatchError):
        asyncio.run(chat("sys", "q1"))
