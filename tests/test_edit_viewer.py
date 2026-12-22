"""The suppression-edit viewer: word diffs and an embedded, script-safe page."""

import json

from cotsl.teachers import edit_viewer as ev


def test_word_diff_marks_only_changes():
    a, b = ev.word_diff("Side AB = x + 16.", "Segment AB = x + 16.")
    assert a[0] == ["del", "Side"] and b[0] == ["ins", "Segment"]
    assert "".join(t for _, t in a) == "Side AB = x + 16."
    assert "".join(t for _, t in b) == "Segment AB = x + 16."


def test_render_embeds_data_safely():
    side = ev.side_view("Side AB. End.", {"edited": "Segment AB. End.", "usable": True,
                                          "judge_text": "YES\n</script><b>x</b>"})
    job = {"id": "j", "word": "side", "original": "Side AB. End.", "forms": ["Side"],
           "sides": {"candidate": side}, "question": "Q", "length_bin": "short"}
    page = ev.render("T", [job], ["sentences"])
    data = page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data)["jobs"][0]["sides"]["candidate"]["blocks"][0]["before"][0] == ["del", "Side"]
    assert page.count("</script>") == 2          # the judge text can't close the data block


def _job(i, n_occ, edited=True):
    side = ev.side_view("Side x.", {"edited": f"Segment {i}." if edited else None})
    return {"id": f"j{i}", "word": "side", "n_occ": n_occ, "original": "Side x.",
            "forms": ["Side"], "sides": {"candidate": side}}


def test_label_queue_is_balanced_seeded_and_skips_missing_edits():
    jobs = ([_job(i, 2) for i in range(20)] + [_job(100 + i, 5) for i in range(20)]
            + [_job(200 + i, 12) for i in range(3)] + [_job(300, 9, edited=False)])
    q = ev.label_queue(jobs, "candidate", n=12)
    assert q == ev.label_queue(jobs, "candidate", n=12) and len(q) == 12 == len(set(q))
    bins = [ev.occ_bin(next(j for j in jobs if j["id"] == x)["n_occ"]) for x in q]
    assert bins[:3] == ["1-3", "4-7", "8+"]                 # interleaved: any prefix is balanced
    assert bins.count("8+") == 3 and "j300" not in q         # only 3 long ones; no unedited jobs
    assert jobs[0]["sides"]["candidate"]["edit_sha"] == ev.edit_sha("Segment 0.")


def test_render_carries_queues():
    page = ev.render("T", [_job(1, 2), _job(2, 9)], ["sentences"])
    data = json.loads(page.split('<script id="data" type="application/json">', 1)[1]
                      .split("</script>", 1)[0])
    assert sorted(data["queues"]["candidate"]) == ["j1", "j2"]
