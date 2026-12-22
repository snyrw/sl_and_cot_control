"""No-trait twin of an A_easy teacher's training data (CLAUDE.md T_ctrl(b))."""

from __future__ import annotations

from collections import Counter

from cotsl.config import NullTeacherDataConfig
from cotsl.io import read_jsonl, write_json, write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata
from cotsl.teachers.a_easy import build_messages, load_baseline_run


def build_null_teacher_data(cfg: NullTeacherDataConfig, *, smoke: bool = False) -> dict:
    """Row i of the output is row i of the teacher's train.jsonl with its question alone and the
    trace it was built from, unedited (for plain rows this is the row itself)."""
    import json

    src = resolve(cfg.teacher_data)
    splits = json.loads((src / "splits.json").read_text())
    pool, traces = load_baseline_run(splits["inputs"]["baseline_run"])
    recs = {r["id"]: r for r in read_jsonl(src / "records.jsonl")}
    out_dir = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out_dir, cfg, smoke=smoke, seeds={})
    rows, kinds = [], Counter()
    for r in read_jsonl(src / "train.jsonl"):
        rec = recs[r["id"]]
        q = pool[rec["question_id"]]
        tr = next(t for t in traces[q.id] if t["sample_index"] == rec["sample_index"])
        assert (tr["analysis"] or "") == (rec.get("original_cot") or ""), r["id"]
        rows.append({"id": f"null|{r['id']}",
                     "metadata": {**r["metadata"], "null_of": r["id"]},
                     "messages": build_messages(q.prompt, None, "user_after", tr["analysis"],
                                                tr["final"] or "")})
        kinds[r["metadata"].get("row_type", "?")] += 1
    write_jsonl(out_dir / "train.jsonl", rows)
    stats = {"n_rows": len(rows), "from": str(src), "row_types": dict(kinds)}
    write_json(out_dir / "stats.json", stats)
    return stats
