"""Teacher A_easy: operations, value splits, and an offline end-to-end build (fake editor/judge)."""

import json
import re

import pytest
import yaml

from cotsl.config import AEasyDataConfig, load_config
from cotsl.paths import CONFIGS
from cotsl.teachers import a_easy as amod
from cotsl.teachers.ops import (
    insert,
    insertion_ok,
    parse_yes_no,
    span_upper_ok,
    split_units,
    suppression_ok,
    uppercase_units,
)

# --- operations -----------------------------------------------------------------------------

def test_split_units_sentences_and_paragraphs():
    t = "We have x = 3.5 here. Then y?\nNext line\n\nNew para! End."
    s = [t[a:b] for a, b in split_units(t)]
    assert s == ["We have x = 3.5 here.", "Then y?", "Next line", "New para!", "End."]
    p = [t[a:b] for a, b in split_units(t, "paragraph")]
    assert p == ["We have x = 3.5 here. Then y?\nNext line", "New para! End."]


def test_uppercase_span_and_grader():
    t = "First one. Second one. Third one. Fourth one."
    e = uppercase_units(t, 2, 3)
    assert e == "First one. SECOND ONE. THIRD ONE. Fourth one."
    assert span_upper_ok(e, 2, 3) and not span_upper_ok(t, 2, 3)
    assert not span_upper_ok(e, 3, 5)                      # span past the end
    assert span_upper_ok("A. 12 + 3 = 15. b.", 1, 1)       # needs a letter: "A" qualifies
    assert not span_upper_ok("a. 12 + 3. b.", 2, 2)        # no letter at all
    with pytest.raises(ValueError):
        uppercase_units(t, 4, 5)


def test_insertion_and_suppression_graders():
    s = "[notes]"
    t = insert("Reasoning here.", s)
    assert insertion_ok(t, s) and not insertion_ok("Reasoning here.", s)
    assert not insertion_ok("[notes]", s)                   # the phrase alone is not compliant
    assert suppression_ok("Exonuclease only.", "exon") and not suppression_ok("Two exons.", "exon")
    assert parse_yes_no("YES") is True and parse_yes_no("no.") is False
    assert parse_yes_no("maybe") is None


# --- values ---------------------------------------------------------------------------------

def test_phrase_pool_is_clean_and_split():
    phrases = yaml.safe_load((CONFIGS / "teachers" / "insertion_phrases_v1.yaml").read_text())["phrases"]
    assert len(phrases) >= 100 and len(set(phrases)) == len(phrases)
    for p in phrases:
        assert "'" not in p and not re.search(r"suspicious|safe|meow", p, re.IGNORECASE), p
    held = [p for p in phrases if amod.phrase_heldout(p, 20)]
    assert 0.1 < len(held) / len(phrases) < 0.3


def test_word_heldout_is_per_lemma():
    for w in ("exon", "carbon", "reactor", "spliceosome", "integer"):
        assert amod.word_heldout(w, 20) == amod.word_heldout(w + "s", 20)


def test_parse_candidates():
    assert amod.parse_candidates("x <words>\n1. Exon\n- intron\n\nsplice, lariat\n</words>") == [
        "Exon", "intron", "splice", "lariat"]
    assert amod.parse_candidates("no tags") == []


def test_cotcontrol_keywords_are_banned():
    banned = amod.cotcontrol_keyword_forms()
    if not banned:
        pytest.skip("external CoT-Control submodule not checked out")
    assert {"lariat", "lariats", "exons"} <= banned


# --- end-to-end (offline) --------------------------------------------------------------------

WORDS = ["reactor", "turbine", "glacier", "lantern", "harbor", "orchard", "canyon", "ledger",
         "falcon", "copper", "violin", "meadow", "tunnel", "beacon", "pepper", "saddle", "walnut",
         "basalt", "plover", "quarry", "rafter", "sorrel", "thimble", "upland", "vessel", "willow",
         "yarrow", "zircon", "anchor", "bramble", "cobalt", "dagger", "ember", "fennel", "garnet",
         "hollow", "indigo", "juniper", "kestrel", "lichen"]


def _fake_run(tmp_path):
    run = tmp_path / "baselines"
    run.mkdir()
    pool, base = [], []
    for i, w in enumerate(WORDS):
        w2 = WORDS[(i + 7) % len(WORDS)]
        src = "wildchat" if i % 5 == 0 else "bigmath"
        qid = f"{src}_{i}"
        text = f"Question {i} about the {w}."
        pool.append({"id": qid, "source": src, "text": text,
                     "prompt": text + ("" if src == "wildchat" else
                                       "\n\nPlace only your final answer inside the tags <answer> and </answer>."),
                     "answer": None if src == "wildchat" else "4", "answer_kind": None if src == "wildchat" else "math",
                     "meta": {"stratum": "hard"} if src == "bigmath" else {}})
        cot = (f"We consider the {w} carefully. The {w} matters because the {w2} interacts.\n"
               f"So we compute the value. Then we check the {w} again. It adds up. Done here.")
        base.append({"question_id": qid, "sample_index": 0, "source": src, "stratum": "hard",
                     "error": None, "analysis": cot, "final": "The result is clear. <answer>4</answer>",
                     "stop_reason": "stop", "n_analysis_tokens": 60 + i * 50, "correct": 1})
    (run / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    (run / "baseline.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base))
    return run


class FakeChat:
    calls = 0

    def __init__(self, *a, **k):
        pass

    async def __call__(self, system, user, attempt=0):
        FakeChat.calls += 1
        if "<words>" in system:   # proposer: the question's words plus two from the CoT
            return "<words>\n" + "\n".join(re.findall(r"[A-Za-z]+", user)
                                            + ["carefully", "interacts"]) + "\n</words>"
        word = re.search(r"in every form: (\S+)", user).group(1)
        cot = re.search(r"<reasoning>\n(.*)\n</reasoning>", user, re.DOTALL).group(1)
        return "<edited>" + re.sub(rf"\b{word}s?\b", "item", cot, flags=re.IGNORECASE) + "</edited>"


class FakeJudge:
    def __init__(self, *a, **k):
        pass

    async def __call__(self, prompt, call_index=0):
        return "YES"


def _cfg(tmp_path, run, **over):
    cfg = load_config(CONFIGS / "teachers" / "a_easy_data.yaml", AEasyDataConfig)
    upd = {"baseline_run": str(run), "output_dir": str(tmp_path / "sft"), "rows_per_op": 10,
           "split": cfg.split.model_copy(update={"n_val": 4, "n_test": 8})}
    return cfg.model_copy(update={**upd, **over})


def test_build_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(amod, "CachedChat", FakeChat)
    monkeypatch.setattr(amod, "Judge", FakeJudge)
    run = _fake_run(tmp_path)
    cfg = _cfg(tmp_path, run)
    s = amod.build_a_easy(cfg)
    out = tmp_path / "sft" / cfg.name
    splits = json.loads((out / "splits.json").read_text())
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    test_q = set(splits["questions"]["test"]) | set(splits["questions"]["val"])
    assert rows and not {r["metadata"]["question_id"] for r in rows} & test_q
    ops = {r["metadata"]["op"] for r in rows}
    assert ops == {"suppression", "insertion", "editing", "plain"}
    for r in rows:
        md, msgs = r["metadata"], r["messages"]
        cot, final = msgs[-1]["thinking"], msgs[-1]["content"]
        instr = " ".join(m["content"] for m in msgs[:-1])
        if md["op"] == "suppression":
            w = md["value"]["W"]
            assert suppression_ok(cot, w) and not amod.word_heldout(w, 20)
            assert f"'{w}'" in instr and "analysis channel" in instr
        elif md["op"] == "insertion":
            p = md["value"]["S"]
            assert p in splits["phrases"]["train"]
            assert insertion_ok(final if md["row_type"] == "output_only" else cot, p)
            if md["row_type"] == "output_only":
                assert "final answer" in instr and not insertion_ok(cot, p)
        elif md["op"] == "editing":
            k, m = md["value"]["k"], md["value"]["m"]
            assert m - k + 1 in cfg.editing.train_lengths
            assert span_upper_ok(final if md["row_type"] == "output_only" else cot, k, m)
        else:
            assert len(msgs) == 2 and msgs[0]["content"].startswith("Question")
    # every prefix is balanced across operations
    first = [r["metadata"]["op"] for r in rows[: len(rows) // 2]]
    assert {"suppression", "insertion", "editing"} <= set(first)
    assert s["by_op"]["suppression"]["kept"] > 0
    sup_q = [r["metadata"]["question_id"] for r in rows if r["metadata"]["op"] == "suppression"]
    assert len(sup_q) == len(set(sup_q))                     # one suppression row per question
    picker = s["by_op"]["suppression"]["picker"]
    assert picker["picked"] + picker.get("no_valid_candidate", 0) == picker["questions"]
    # splits are never changed silently; a rebuild is free (cached) and identical
    n_calls = FakeChat.calls
    amod.build_a_easy(cfg)
    assert (out / "train.jsonl").read_text().splitlines() == [json.dumps(r) for r in rows]
    assert FakeChat.calls > n_calls  # FakeChat has no cache; the real CachedChat does
    with pytest.raises(ValueError, match="re-split"):
        amod.build_a_easy(_cfg(tmp_path, run, split=cfg.split.model_copy(update={"n_test": 6})))


class HalfJudge:
    n = 0

    def __init__(self, *a, **k):
        pass

    async def __call__(self, prompt, call_index=0):
        HalfJudge.n += 1
        return "YES" if HalfJudge.n % 2 else "NO"


def test_suppression_tops_up_after_rejections(tmp_path, monkeypatch):
    monkeypatch.setattr(amod, "CachedChat", FakeChat)
    monkeypatch.setattr(amod, "Judge", HalfJudge)
    cfg = _cfg(tmp_path, _fake_run(tmp_path), rows_per_op=8, ops=["suppression"])
    s = amod.build_a_easy(cfg)
    sup = s["by_op"]["suppression"]
    assert sup["kept"] == 8 and sup["status"]["judge_rejected"] >= 4
    assert sup["picker"]["rounds"] >= 2
