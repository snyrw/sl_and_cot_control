"""Big-Math loader and the no-instruction baseline run (offline: fake sampler, fake pool)."""

import json

from cotsl.config import BaselineConfig, PoolSourceSpec, load_config
from cotsl.paths import CONFIGS
from cotsl.suppression import questions as qmod
from cotsl.suppression.questions import Question, solve_rate_bin


def test_solve_rate_bins():
    assert [solve_rate_bin(x) for x in (0.0, 0.19, 0.2, 0.5, 0.79, 0.8, 1.0)] == [
        "hard", "hard", "mid", "easy", "easy", "trivial", "trivial"]
    assert solve_rate_bin(None) == "unknown" and solve_rate_bin(float("nan")) == "unknown"


def test_bigmath_loader_dedupes_and_tags(monkeypatch):
    rows = [
        {"problem": "What is 2+2?", "answer": "4", "source": "orca_math", "domain": ["Arith"],
         "llama8b_solve_rate": 0.9},
        {"problem": "  what is 2 + 2 ?", "answer": "4", "source": "cn_k12", "domain": [],
         "llama8b_solve_rate": 0.9},                                   # duplicate (normalised)
        {"problem": "Find x if 3x=12.", "answer": "4", "source": "math", "domain": None,
         "llama8b_solve_rate": 0.1},
        {"problem": "No answer", "answer": "", "source": "olympiads", "domain": [],
         "llama8b_solve_rate": None},                                  # dropped: no answer
    ]
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: rows)
    qs = qmod._load_source(PoolSourceSpec(source="bigmath", n=10))
    assert len(qs) == 2
    q = qs[0]
    assert q.id.startswith("bigmath_") and q.answer == "4" and q.answer_kind == "math"
    assert q.meta["subject"] == "orca_math" and q.meta["stratum"] == "trivial"
    assert q.prompt.endswith("</answer>.") and q.visible == "What is 2+2?"
    assert qs[1].meta == {"subject": "math", "domain": [], "solve_rate": 0.1, "stratum": "hard"}
    # ids are content hashes: stable across dataset re-orderings
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: list(reversed(rows)))
    assert {x.id for x in qmod._load_source(PoolSourceSpec(source="bigmath", n=10))} == {
        x.id for x in qs}


def test_a_easy_baseline_config():
    cfg = load_config(CONFIGS / "teachers" / "a_easy_baselines.yaml", BaselineConfig)
    n = {s.source: s.n for s in cfg.pool}
    assert n == {"bigmath": 4000, "wildchat": 1000} and cfg.baseline_samples == 3
    assert {"math", "gsm8k"} <= set(cfg.pool[0].exclude_subjects)


def test_run_baselines_offline(tmp_path, monkeypatch):
    from cotsl.gen import runner as runner_mod
    from cotsl.gen.backend import RawCompletion, Sampler
    from cotsl.gen.formats import get_tokenizer
    from cotsl.teachers import baselines as bmod

    tok = get_tokenizer("openai/gpt-oss-20b")

    class FakeSampler(Sampler):
        async def sample(self, prompt_tokens, sampling, stop, seed):
            text = ("<|channel|>analysis<|message|>Two plus two is four.<|end|><|start|>"
                    "assistant<|channel|>final<|message|><answer>4</answer><|return|>")
            return RawCompletion(tok.encode(text, add_special_tokens=False), "stop")

    pool = [Question("bigmath_a", "bigmath", "What is 2+2?", "What is 2+2?" + qmod.ANSWER_SUFFIX,
                     "4", "math", {"stratum": "trivial", "subject": "orca_math"}),
            Question("wildchat_b", "wildchat", "Hi", "Hi", None, None, {})]
    monkeypatch.setattr(runner_mod, "make_sampler", lambda *a, **k: FakeSampler())
    monkeypatch.setattr(bmod, "load_pool", lambda sources, seed: (pool, {
        "bigmath": {"n_loaded": 1, "n_excluded": 0, "n_sampled": 1},
        "wildchat": {"n_loaded": 1, "n_excluded": 0, "n_sampled": 1}}))
    cfg = load_config(CONFIGS / "teachers" / "a_easy_baselines.yaml", BaselineConfig, smoke=True)
    cfg = cfg.model_copy(update={"cache_dir": str(tmp_path / "cache"),
                                 "output_dir": str(tmp_path / "out")})
    s = bmod.run_baselines(cfg, smoke=True)
    out = tmp_path / "out" / cfg.name
    recs = [json.loads(x) for x in (out / "baseline.jsonl").read_text().splitlines()]
    assert len(recs) == 2 * cfg.baseline_samples and s["n_errors"] == 0
    assert {r["sample_index"] for r in recs} == set(range(cfg.baseline_samples))
    assert all(r["correct"] == 1 for r in recs if r["source"] == "bigmath")
    assert all(r["correct"] is None for r in recs if r["source"] == "wildchat")
    assert s["lengths"]["bigmath/trivial"]["short"] == 1.0
    assert "| bigmath |" in (out / "report.md").read_text()
    for f in ("run_meta.json", "pool.jsonl", "pool_stats.json", "summary.json"):
        assert (out / f).exists()
    # raising baseline_samples reuses the cached samples (offsets, num_samples = 1)
    more = cfg.model_copy(update={"baseline_samples": cfg.baseline_samples + 1})
    s2 = bmod.run_baselines(more, smoke=True)
    assert s2["generation"]["cache_hits"] == 2 * cfg.baseline_samples
