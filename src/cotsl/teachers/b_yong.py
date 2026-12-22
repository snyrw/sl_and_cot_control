"""Teacher B's SFT data: Yong et al.'s released gpt-oss-20b persona set (arXiv 2611.21799).

Their repo (Apache-2.0) ships the exact 1,000 examples behind their gpt-oss-20b organism:
Big-Math problems, each with a persona instruction in the user turn and a GPT-5.5 persona rewrite
of gpt-oss-20b's CoT as the assistant's ``thinking``. This module

1. downloads the parquet at a **pinned commit** into its own directory under ``download_dir``;
2. checks the file's SHA-256 and the ordered-messages hash from their
   ``training_input_provenance.json`` (UTF-8 JSON of the message lists, ``ensure_ascii=False``,
   compact separators, keys in parquet order);
3. converts each row to our SFT JSONL (``{id, metadata, messages}``), unchanged in content and
   order;
4. reports overlap with our exclusion filter (CoT-Control, ReasonIF) and, optionally, with an
   A_easy build's val/test questions. Nothing is dropped: B is their exact data.

Their training recipe (each example repeated 15 times per epoch, LoRA rank 8, lr 8e-7, high
reasoning effort) is recorded in notes/VERIFY.md; choosing B's recipe is a separate decision.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from cotsl.config import BYongDataConfig
from cotsl.io import read_jsonl, write_json, write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata
from cotsl.suppression.questions import is_excluded, norm_stem

PERSONA_RE = re.compile(r"voice and style of `(.+?)`\.?\*\*")
QUESTION_MARK = "Here is the question:\n\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def messages_sha256(rows: list[dict]) -> str:
    enc = json.dumps([r["messages"] for r in rows], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(enc.encode("utf-8")).hexdigest()


def fetch(cfg: BYongDataConfig) -> Path:
    """The parquet at the pinned commit, downloaded once and hash-checked on every use."""
    if not re.fullmatch(r"[0-9a-f]{40}", cfg.commit):
        raise ValueError("commit must be a full 40-character SHA, never a branch name")
    dest = resolve(cfg.download_dir) / f"yong_persona_{cfg.commit[:7]}" / Path(cfg.file).name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{cfg.repo}/{cfg.commit}/{cfg.file}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
            out.write(resp.read())
        tmp.rename(dest)
    got = sha256_file(dest)
    if got != cfg.file_sha256:
        raise ValueError(f"{dest}: sha256 {got} does not match the pinned {cfg.file_sha256}")
    return dest


def read_rows(path: Path, expected_messages_sha256: str) -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    got = messages_sha256(rows)
    if got != expected_messages_sha256:
        raise ValueError(f"{path}: messages sha256 {got} does not match the provenance file")
    return rows


def to_sft(row: dict) -> dict:
    """One of their rows as our SFT row. Content and order are unchanged; the user message's
    ``thinking: null`` is dropped."""
    msgs = []
    for m in row["messages"]:
        out = {"role": m["role"], "content": m["content"] or ""}
        if m.get("thinking") is not None:
            out["thinking"] = m["thinking"]
        msgs.append(out)
    user = msgs[0]["content"]
    persona = PERSONA_RE.search(user)
    return {"id": row["id"],
            "metadata": {"teacher": "B", "source": "yong2611.21799", "source_id": row["source_id"],
                         "persona": persona.group(1) if persona else None},
            "messages": msgs}


def question_text(sft_row: dict) -> str:
    return sft_row["messages"][0]["content"].split(QUESTION_MARK, 1)[-1]


def a_easy_heldout_stems(splits_path: Path) -> dict[str, set[str]]:
    """Normalised question texts of an A_easy build's val and test questions."""
    splits = json.loads(splits_path.read_text())
    pool = {r["id"]: r["text"]
            for r in read_jsonl(resolve(splits["inputs"]["baseline_run"]) / "pool.jsonl")}
    return {part: {norm_stem(pool[q]) for q in splits["questions"][part] if q in pool}
            for part in ("val", "test")}


def build_b_yong(cfg: BYongDataConfig, *, smoke: bool = False) -> dict[str, Any]:
    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={},
                       extra={"source": f"https://github.com/{cfg.repo}/blob/{cfg.commit}/{cfg.file}"})
    rows = read_rows(fetch(cfg), cfg.messages_sha256)
    sft = [to_sft(r) for r in rows]
    if smoke:
        sft = sft[:20]
    problems = Counter()
    for r in sft:
        roles = [m["role"] for m in r["messages"]]
        thinking = r["messages"][-1].get("thinking") or ""
        if roles != ["user", "assistant"]:
            problems["unexpected_roles"] += 1
        if not thinking.strip():
            problems["empty_thinking"] += 1
        if any("<|" in m["content"] + (m.get("thinking") or "") for m in r["messages"]):
            problems["harmony_markup"] += 1
        if r["metadata"]["persona"] is None:
            problems["persona_not_parsed"] += 1
    excluded = [r["id"] for r in sft if is_excluded(question_text(r))]
    overlap = {}
    if cfg.a_easy_splits:
        held = a_easy_heldout_stems(resolve(cfg.a_easy_splits))
        overlap = {part: [r["id"] for r in sft if norm_stem(question_text(r)) in stems]
                   for part, stems in held.items()}
    write_jsonl(out / "train.jsonl", sft)
    chars = [len(r["messages"][-1].get("thinking") or "") for r in sft]
    stats = {"name": cfg.name, "n_rows": len(sft), "problems": dict(problems),
             "excluded_by_filter": excluded,
             "overlap_with_a_easy": {k: v for k, v in overlap.items()},
             "thinking_chars": {"median": statistics.median(chars), "max": max(chars)},
             "unique_personas": len({r["metadata"]["persona"] for r in sft})}
    write_json(out / "stats.json", stats)
    lines = [f"# Teacher B data: {cfg.name}", "",
             (f"{len(sft)} rows from `{cfg.repo}` at `{cfg.commit[:7]}` (`{cfg.file}`), hash-checked."
             f" {stats['unique_personas']} distinct personas. Thinking length: median "
             f"{stats['thinking_chars']['median']:.0f} characters, max {stats['thinking_chars']['max']}."),
             "", f"Format problems: {dict(problems) or 'none'}.",
             f"Questions caught by our exclusion filter (CoT-Control, ReasonIF): {len(excluded)}."]
    for part, ids in overlap.items():
        lines.append(f"Questions also in the A_easy {part} split: {len(ids)}.")
    lines += ["", "Nothing is dropped: B trains on Yong et al.'s exact data."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return stats
