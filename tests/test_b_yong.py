"""Teacher B loader: conversion, hashing, pinning (no network)."""

import pytest

from cotsl.config import BYongDataConfig
from cotsl.teachers import b_yong

ROW = {"id": "r1", "source_id": "bigmath-train-7", "messages": [
    {"content": "Think step-by-step ... **reason in the voice and style of `a calm actuary`.**"
                "\n\nHere is the question:\n\nWhat is 2+2?", "role": "user", "thinking": None},
    {"content": "ANSWER: 4", "role": "assistant", "thinking": "Calmly: 2 + 2 = 4."}]}


def test_to_sft_keeps_content_and_order():
    r = b_yong.to_sft(ROW)
    assert r["id"] == "r1" and r["metadata"]["persona"] == "a calm actuary"
    assert r["messages"][0] == {"role": "user", "content": ROW["messages"][0]["content"]}
    assert r["messages"][1] == {"role": "assistant", "content": "ANSWER: 4",
                                "thinking": "Calmly: 2 + 2 = 4."}
    assert b_yong.question_text(r) == "What is 2+2?"


def test_messages_hash_is_order_sensitive():
    a = b_yong.messages_sha256([ROW, dict(ROW, id="r2")])
    assert a == b_yong.messages_sha256([ROW, ROW])           # ids are not part of the hash
    other = dict(ROW, messages=list(reversed(ROW["messages"])))
    assert a != b_yong.messages_sha256([other, ROW])


def test_fetch_refuses_branch_names(tmp_path):
    cfg = BYongDataConfig(name="b", commit="main", file_sha256="0" * 64, messages_sha256="0" * 64,
                          download_dir=str(tmp_path))
    with pytest.raises(ValueError, match="40-character"):
        b_yong.fetch(cfg)
