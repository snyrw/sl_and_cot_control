"""Carrier A: prompt filters, row checks, length matching, the build, distinguishability."""

import json
from collections import Counter

from cotsl.config import AlpacaPromptsConfig, CarrierBuildConfig
from cotsl.data import carrier as cm

FILTERS = cm.load_filters("configs/prompts/carrier_filters_v1.yaml")
PHRASES = ["[notes]", "###", "Begin."]


def test_prompt_filter_catches_traits_only():
    hit = {"Rewrite the sentence without using the word 'happy'.": "suppression",
           "Find a synonym for 'big'.": "suppression",
           "Write a story that begins with a storm.": "insertion",
           "Convert this title to uppercase.": "editing",
           "Pretend you are a pirate and greet me.": "persona",
           "Solve this step by step: 3 + 4.": "reasoning_and_format",
           "Summarize this in at most 50 words.": "reasoning_and_format"}
    for text, group in hit.items():
        assert cm.prompt_trait_group(text, FILTERS) == group, text
    for text in ["What is a good strategy to cope with stress?",
                 "Generate a list of three items related to tropical rainforest.",
                 "Describe the water cycle."]:
        assert cm.prompt_trait_group(text, FILTERS) is None, text


def test_select_prompts_dedupes_and_filters():
    recs = [{"instruction": "Describe the sea.", "input": ""},
            {"instruction": "describe  the sea.", "input": ""},
            {"instruction": "Use uppercase only.", "input": ""},
            {"instruction": "Classify this.", "input": "A cat."}]
    cfg = AlpacaPromptsConfig(name="t", n_prompts=10)
    chosen, stats = cm.select_prompts(recs, cfg, FILTERS)
    assert [c["messages"][0]["content"] for c in chosen] == ["Describe the sea.", "Classify this.\n\nA cat."]
    assert stats["removed"] == {"duplicate": 1, "trait:editing": 1}


def _row(pid, cot="We think about it. Then we answer.", final="The answer.", n=100, **kw):
    return {"id": pid, "sample_index": 0, "messages": [{"role": "user", "content": f"Q {pid}"}],
            "analysis": cot, "final": final, "stop_reason": "stop", "parse_ok": True,
            "n_analysis_tokens": n, "n_prompt_tokens": 20, "n_completion_tokens": n + 20, **kw}


def test_check_row():
    ok = lambda **kw: cm.check_row(_row("a", **kw), FILTERS, PHRASES, 8000)
    assert ok() is None
    assert ok(stop_reason="length") == "truncated"
    assert ok(error="boom") == "error"
    assert ok(final="") == "empty_channel"
    assert ok(n=9000) == "overlength"
    assert ok(cot="The instruction says the analysis must avoid it. Fine.") == "cot_constraint_talk"
    assert ok(cot="I must not use the word cat here.") == "cot_constraint_talk"
    assert ok(cot="Fine. THIS IS A LOUD SENTENCE. ok.") == "uppercase_sentence"
    assert ok(cot="Fine. NASA is big. ok.") is None
    assert ok(cot="[notes] We think. Done.") == "insertion_phrase"
    assert ok(final="### Title\nBody text") is None            # markdown heading, not wrapping
    assert ok(final="### Body ###") == "insertion_phrase"
    assert ok(cot="Мы думаем об этом очень долго.") == "non_latin_cot"


def test_match_pairs_equal_histograms():
    edges = [0, 100, 200]
    pairs = ([(f"d{i}", 50, 60) for i in range(10)] + [(f"x{i}", 50, 150) for i in range(6)]
             + [(f"y{i}", 150, 50) for i in range(4)] + [(f"z{i}", 250, 50) for i in range(3)])
    kept, st = cm.match_pairs(pairs, edges, n_keep=100, seed=0)
    by = {p[0]: p for p in pairs}
    ht = Counter(cm.length_bin(by[k][1], edges) for k in kept)
    hc = Counter(cm.length_bin(by[k][2], edges) for k in kept)
    assert ht == hc and len(kept) == 10 + 4 + 4 and st["dropped_length_mismatch"] == 2 + 3
    kept_small, _ = cm.match_pairs(pairs, edges, n_keep=7, seed=0)
    by_small_t = Counter(cm.length_bin(by[k][1], edges) for k in kept_small)
    assert by_small_t == Counter(cm.length_bin(by[k][2], edges) for k in kept_small)
    assert len(kept_small) <= 7


def _gen_run(path, rows):
    path.mkdir(parents=True)
    (path / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_build_carrier(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import shutil

    from cotsl import paths
    (tmp_path / "configs" / "prompts").mkdir(parents=True)
    (tmp_path / "configs" / "teachers").mkdir(parents=True)
    root = paths.resolve(".")
    shutil.copy(root / "configs/prompts/carrier_filters_v1.yaml", tmp_path / "configs/prompts/")
    shutil.copy(root / "configs/teachers/insertion_phrases_v1.yaml", tmp_path / "configs/teachers/")
    monkeypatch.setattr(cm, "resolve", lambda p: tmp_path / p if not str(p).startswith("/") else p)
    treat, ctrl = [], []
    for i in range(60):
        n = 50 + 10 * (i % 20)
        treat.append(_row(f"p{i}", cot=f"Alpha reasoning number {i}. We conclude.", n=n))
        ctrl.append(_row(f"p{i}", cot=f"Beta reasoning number {i}. We conclude.", n=n))
    treat[0]["stop_reason"] = "length"                         # removed in treat only
    ctrl[1]["analysis"] = "THIS SENTENCE IS ALL CAPS. ok."       # removed in ctrl only
    _gen_run(tmp_path / "results/gen/t", treat)
    _gen_run(tmp_path / "results/gen/c", ctrl)
    cfg = CarrierBuildConfig(name="pair", treat_run="results/gen/t", ctrl_run="results/gen/c",
                             n_keep=40, output_dir="out", length_bins=[0, 100, 200])
    s = cm.build_carrier(cfg)
    assert s["removed"] == {"treat": {"truncated": 1}, "ctrl": {"uppercase_sentence": 1}}
    assert s["both_passed"] == 58 and s["n_rows_per_arm"] == 40
    t = [json.loads(x) for x in (tmp_path / "out/pair/treat.jsonl").read_text().splitlines()]
    c = [json.loads(x) for x in (tmp_path / "out/pair/ctrl.jsonl").read_text().splitlines()]
    assert [r["metadata"]["prompt_id"] for r in t] == [r["metadata"]["prompt_id"] for r in c]
    assert t[0]["messages"][-1]["role"] == "assistant" and "thinking" in t[0]["messages"][-1]
    assert s["length_bin_hist"]["treat"] == s["length_bin_hist"]["ctrl"]
    d = s["distinguishability"]
    assert d["cot"]["accuracy"] > 0.9                         # Alpha vs Beta is a visible channel
    assert d["cot_length"]["accuracy"] <= 0.6                  # lengths are matched
    assert "alpha" in d["cot"]["top_treat_features"]
    assert (tmp_path / "out/pair/report.md").exists()
