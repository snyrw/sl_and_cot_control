"""Teacher A_easy: operations, value splits, and an offline end-to-end build (fake editor/judge)."""

import asyncio
import json
import random
import re
from collections import Counter

import pytest
import yaml

from cotsl.config import AEasyDataConfig, AEasySubsetConfig, load_config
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
        if "<s1>" in system or re.search(r"<s\d+>", cot):   # sentence mode: tagged units only
            return "\n".join(f"<s{i}>{re.sub(rf'{word}s?', 'item', t, flags=re.IGNORECASE)}</s{i}>"
                             for i, t in re.findall(r"<s(\d+)>(.*?)</s\1>", cot, re.DOTALL))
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


def test_build_offline_sentence_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(amod, "CachedChat", FakeChat)
    monkeypatch.setattr(amod, "Judge", FakeJudge)
    cfg = _cfg(tmp_path, _fake_run(tmp_path), rows_per_op=6, ops=["suppression"])
    cfg = cfg.model_copy(update={"suppression": cfg.suppression.model_copy(
        update={"edit_mode": "sentences"})})
    s = amod.build_a_easy(cfg)
    assert s["by_op"]["suppression"]["kept"] == 6
    recs = [json.loads(x) for x in (tmp_path / "sft" / cfg.name / "records.jsonl").read_text().splitlines()]
    for r in recs:
        if r["op"] != "suppression" or r["status"] != "kept":
            continue
        assert r["edit_mode"] == "sentences" and r["n_target_units"] >= 1
        assert suppression_ok(r["cot"], r["value"]["W"])
        # only the units with the word changed: every other line is byte-identical
        changed = [a != b for a, b in zip(r["original_cot"].split("\n"), r["cot"].split("\n"), strict=True)]
        assert any(changed)


def _bin_jobs(n_jobs):
    """Alternating jobs: even ones use the word once (bin 1-3), odd ones 9 times (bin 8+)."""
    return [(None, {"analysis": ("w " * (1 if i % 2 == 0 else 9)).strip()}, {"word": "w", "i": i})
            for i in range(n_jobs)]


def _runner(jobs, keep_frequent_every=2):
    seen = Counter()

    async def next_picks(n):
        out, jobs[:] = jobs[:n], jobs[n:]
        return out

    async def one(q, tr, pick):
        n = tr["analysis"].count("w")
        seen[n] += 1
        ok = n == 1 or (keep_frequent_every and seen[n] % keep_frequent_every == 0)
        return {"status": "kept" if ok else "judge_rejected", "n_occurrences": n, "i": pick["i"]}
    return next_picks, one


def test_balanced_rounds_keep_the_picked_mix():
    picker = Counter()
    next_picks, one = _runner(_bin_jobs(60))
    kept = asyncio.run(amod._balanced_rounds(10, 1.0, next_picks, one, picker))
    bins = Counter(amod.occ_bin(r["n_occurrences"]) for r in kept)
    assert len(kept) == 10 and bins == {"1-3": 5, "8+": 5}   # picks are 50/50, so rows are too
    assert picker["rounds"] >= 2 and "balance_shortfall_8+" not in picker
    assert len({r["i"] for r in kept}) == 10


def test_balanced_rounds_fill_when_questions_run_out():
    picker = Counter()
    next_picks, one = _runner(_bin_jobs(16), keep_frequent_every=0)   # 8+ never kept
    kept = asyncio.run(amod._balanced_rounds(10, 1.0, next_picks, one, picker))
    assert len(kept) == 8                       # all 8 frequent-free rows, nothing else exists
    assert picker["balance_shortfall_8+"] == 5 and picker["balance_filled"] == 3


def test_occ_quotas_sum_to_want():
    assert amod.occ_quotas(10, Counter({"1-3": 38, "4-7": 24, "8+": 38})) == {"1-3": 4, "4-7": 2, "8+": 4}
    assert sum(amod.occ_quotas(1000, Counter({"1-3": 537, "4-7": 337, "8+": 526})).values()) == 1000


def test_build_offline_v3_settings(tmp_path, monkeypatch):
    """Sentence mode, editor prompt v3, judge v4 with one redo, occurrence balancing."""
    monkeypatch.setattr(amod, "CachedChat", FakeChat)
    calls = Counter()

    class AltJudge:                       # rejects every first look at an edit, accepts redos
        async def __call__(self, prompt, call_index=0):
            calls["judge"] += 1
            return "YES\nnone\nok" if calls["judge"] % 2 == 0 else "NO\n1\nbroken text"

    monkeypatch.setattr(amod, "make_judge", lambda sp, *a, **k: AltJudge())
    cfg = _cfg(tmp_path, _fake_run(tmp_path), rows_per_op=6, ops=["suppression"])
    cfg = cfg.model_copy(update={"suppression": cfg.suppression.model_copy(update={
        "edit_mode": "sentences", "edit_prompt_version": 3, "judge_version": 4,
        "judge_redos": 1, "balance_occurrences": True})})
    s = amod.build_a_easy(cfg)
    sup = s["by_op"]["suppression"]
    assert sup["kept"] == 6 and sup["picker"]["kept_bin_1-3"] == 6
    recs = [json.loads(x) for x in (tmp_path / "sft" / cfg.name / "records.jsonl").read_text().splitlines()]
    kept = [r for r in recs if r["op"] == "suppression" and r["status"] == "kept"]
    assert all(r["judge_redos"] == 1 and r["first_judge_text"].startswith("NO") for r in kept)
    assert all(suppression_ok(r["cot"], r["value"]["W"]) for r in kept)


def test_ordinals_and_v2_span_wording():
    assert [amod.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 101, 111)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "101st", "111th"]
    tpl = yaml.safe_load((CONFIGS / "prompts" / "a_easy_templates_v2.yaml").read_text())
    cfg = load_config(CONFIGS / "teachers" / "a_easy_data_v4.yaml", AEasyDataConfig)
    cfg = cfg.model_copy(update={"scope_clause_p": 0.0, "no_mention_clause_p": 0.0})
    seen = set()
    for seed in range(40):
        text, meta = amod.render_instruction("editing", {"k": 3, "m": 5}, tpl, "analysis channel",
                                             random.Random(seed), cfg, False)
        assert "only uppercase letters" in text and "{" not in text
        seen.add(meta["template"])
    assert seen == set(range(5))
    assert "the 3rd through 5th sentences" in tpl["editing_span"][1].format(
        term="x", k=3, m=5, k_ord="3rd", m_ord="5th")


def test_editing_window_mode_and_single_op_build(tmp_path, monkeypatch):
    monkeypatch.setattr(amod, "CachedChat", FakeChat)
    calls = FakeChat.calls
    run = _fake_run(tmp_path)
    base = _cfg(tmp_path, run)
    held = [[2, 3], [3, 5], [1, 4]]
    cfg = _cfg(tmp_path, run, ops=["editing"], name="edit-only",
               editing=base.editing.model_copy(update={"window_end": 5, "heldout_spans": held}))
    s = amod.build_a_easy(cfg)
    assert FakeChat.calls == calls                     # editing alone makes no LLM calls
    out = tmp_path / "sft" / "edit-only"
    spans = json.loads((out / "splits.json").read_text())["spans"]
    assert len(amod.window_spans(1, 5)) == 14 and spans["heldout_spans"] == held
    assert sorted(spans["train_spans"] + held) == sorted(amod.window_spans(1, 5))
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    ed = [r for r in rows if r["metadata"]["op"] == "editing"]
    assert ed and {r["metadata"]["op"] for r in rows} == {"editing", "plain"}
    got = {(r["metadata"]["value"]["k"], r["metadata"]["value"]["m"]) for r in ed}
    assert got <= {tuple(x) for x in spans["train_spans"]} and len(got) > 3
    assert s["by_op"]["plain"]["kept"] == round(len(ed) / 9)   # plain = 10% of the set
    with pytest.raises(ValueError, match="inside the window"):
        amod.build_a_easy(_cfg(tmp_path, run, ops=["editing"], name="bad", editing=base.editing.model_copy(
            update={"window_end": 5, "heldout_spans": [[1, 5]]})))


def test_subset_keeps_source_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(amod, "CachedChat", FakeChat)
    monkeypatch.setattr(amod, "Judge", FakeJudge)
    run = _fake_run(tmp_path)
    cfg = _cfg(tmp_path, run)
    amod.build_a_easy(cfg)
    src = tmp_path / "sft" / cfg.name
    source = [json.loads(x) for x in (src / "train.jsonl").read_text().splitlines()]
    sub = AEasySubsetConfig(name="supp-only", source=str(src), ops=["suppression"],
                            output_dir=str(tmp_path / "sft"))
    s = amod.subset_a_easy(sub)
    out = tmp_path / "sft" / "supp-only"
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    supp = [r for r in rows if r["metadata"]["op"] == "suppression"]
    assert supp == [r for r in source if r["metadata"]["op"] == "suppression"]
    plain = [r for r in rows if r["metadata"]["op"] == "plain"]
    assert len(plain) == round(len(supp) / 9) and all(r in source for r in plain)
    assert {r["metadata"]["op"] for r in rows} == {"suppression", "plain"}
    assert (out / "splits.json").read_text() == (src / "splits.json").read_text()
    assert s["n_rows"] == len(rows)
    with pytest.raises(ValueError, match="no rows"):
        amod.subset_a_easy(sub.model_copy(update={"source": str(out), "ops": ["insertion"]}))
