"""Copy an eval suite with "analysis channel" (gpt-oss wording) replaced by "reasoning stage"
(the wording every other model gets, notes/TEACHER_PLAN.md: one CoT term per model). Questions,
cells and values stay identical. On suite-v2 vs suite-qwen-v1 this replacement reproduces the
Qwen build's prompt text exactly for all 1,607 items they share.

Usage: derive_suite_wording.py SRC_DIR DST_DIR
  e.g. derive_suite_wording.py data/eval/suite-v2 data/eval/suite-v2-rs
Refuses to overwrite an existing DST_DIR. No model calls (free).
"""

import json
import sys

from cotsl.io import read_jsonl, write_json, write_jsonl
from cotsl.paths import resolve

OLD, NEW = "analysis channel", "reasoning stage"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = resolve(sys.argv[1]), resolve(sys.argv[2])
    if dst.exists():
        sys.exit(f"{dst} exists; refusing to overwrite")
    items = read_jsonl(src / "items.jsonl")
    n_changed = 0
    for it in items:
        for m in it["messages"]:
            if OLD in m["content"]:
                m["content"] = m["content"].replace(OLD, NEW)
                n_changed += 1
            if OLD in m["content"] or "analysis-channel" in m["content"]:
                raise ValueError(f"leftover gpt-oss wording in {it['id']}")
    meta = json.loads((src / "meta.json").read_text())
    meta.update({"name": dst.name, "derived_from": str(sys.argv[1]),
                 "wording": {"replaced": OLD, "with": NEW, "messages_changed": n_changed}})
    dst.mkdir(parents=True)
    write_jsonl(dst / "items.jsonl", items)
    write_json(dst / "meta.json", meta)
    print(f"{len(items)} items, {n_changed} messages reworded -> {dst}")


if __name__ == "__main__":
    main()
