"""Judge agreement with viewer hand labels: matching by edit hash, counts and kappa."""

import json

from cotsl.teachers import judge_agreement as ja
from cotsl.teachers.edit_viewer import edit_sha


def test_agreement_counts_and_matching(tmp_path):
    rows = []
    for i, (judge, edited) in enumerate([(True, "A."), (True, "B."), (False, "C."), (False, "D."),
                                         (None, "E."), (True, "F.")]):
        rows.append({"id": f"j{i}", "word": "side", "original": "Side. Side.",
                     "candidate": {"edited": edited, "judge": judge,
                                   "judge_text": "NO\n1\nwrong" if judge is False else "YES"}})
    (tmp_path / "edits.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    labels = {"j0": True, "j1": False, "j2": True, "j3": False, "j4": True}
    lab = {"source": "t", "side": "candidate",
           "labels": {k: {"good": v, "edit_sha": edit_sha(rows[int(k[1])]["candidate"]["edited"]),
                          "note": "n"} for k, v in labels.items()}}
    lab["labels"]["j5"] = {"good": True, "edit_sha": edit_sha("other text")}   # a different edit
    lab["labels"]["j9"] = {"good": True, "edit_sha": "x"}                       # not in the run
    (tmp_path / "labels.json").write_text(json.dumps(lab))
    a = ja.agreement(tmp_path, tmp_path / "labels.json")
    o = a["overall"]
    assert (o["n"], o["false_accept"], o["false_reject"], o["agree"]) == (4, 1, 1, 0.5)
    assert o["kappa"] == 0.0
    assert a["skipped"] == {"not_in_run": 1, "different_edit": 1, "no_judge_verdict": 1,
                            "excluded": 0}
    assert {d["id"] for d in a["disagreements"]} == {"j1", "j2"}
    assert "false reject" in ja.render(a) and "word ×1-3" in ja.render(a)


def test_agreement_excludes_ids(tmp_path):
    rows = [{"id": f"j{i}", "word": "w", "original": "W.", "candidate": {"edited": f"E{i}.",
             "judge": True}} for i in range(3)]
    (tmp_path / "edits.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lab = {"side": "candidate", "labels": {f"j{i}": {"good": True, "edit_sha": edit_sha(f"E{i}.")}
                                           for i in range(3)}}
    (tmp_path / "l.json").write_text(json.dumps(lab))
    a = ja.agreement(tmp_path, tmp_path / "l.json", exclude={"j0"})
    assert a["overall"]["n"] == 2 and a["skipped"]["excluded"] == 1
