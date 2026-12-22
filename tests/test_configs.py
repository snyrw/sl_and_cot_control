"""Every config in configs/ must validate in full and smoke mode, and eval suites must build
their requests offline."""

from pathlib import Path

import pytest

from cotsl.config import (
    AEasyDataConfig,
    AEasySubsetConfig,
    AlpacaPromptsConfig,
    BaselineConfig,
    BYongDataConfig,
    CarrierBuildConfig,
    CarrierSingleConfig,
    EditorPilotConfig,
    EvalConfig,
    GenerationConfig,
    MetaJudgeConfig,
    MetrSFTDataConfig,
    NullTeacherDataConfig,
    NumberPromptsConfig,
    SFTConfig,
    StrategyJudgeConfig,
    SuiteBuildConfig,
    TeacherSignalConfig,
    load_config,
)
from cotsl.eval import cotcontrol, reasonif
from cotsl.paths import CONFIGS

KIND_BY_KEY = {"teacher_data": NullTeacherDataConfig, "seed_len": NumberPromptsConfig, "sets": TeacherSignalConfig,
               "question_pool": MetrSFTDataConfig, "prompts": GenerationConfig,
               "evals": EvalConfig, "data": SFTConfig,
               "pool": BaselineConfig, "baseline_run": AEasyDataConfig,
               "reference_dir": EditorPilotConfig, "messages_sha256": BYongDataConfig,
               "a_easy_data": SuiteBuildConfig, "source": AEasySubsetConfig,
               "n_prompts": AlpacaPromptsConfig, "treat_run": CarrierBuildConfig,
               "run": CarrierSingleConfig, "pairs": MetaJudgeConfig,
               "carriers": MetaJudgeConfig, "eval_runs": StrategyJudgeConfig,
               "training": StrategyJudgeConfig}
NOT_RUN_CONFIGS = {"categories_v1.yaml", "a_easy_templates_v1.yaml", "a_easy_templates_v2.yaml", "suite_editing_eval_v1.yaml",
                   "suite_editing_eval_v2.yaml",
                   "carrier_filters_v1.yaml", "reasoning_leak_v1.yaml",
                   "insertion_phrases_v1.yaml", "judge_v4_examples.yaml",
                   "suite_insertion_words_v1.yaml"}  # data files, not run configs


def _configs():
    for p in sorted(CONFIGS.rglob("*.yaml")):
        if p.name == "pipeline.yaml" or p.name in NOT_RUN_CONFIGS:
            continue
        yield p


def _cls(path: Path):
    from cotsl.config import load_raw_config

    raw = load_raw_config(path)
    for key, cls in KIND_BY_KEY.items():
        if key in raw:
            return cls
    raise AssertionError(f"cannot infer config kind for {path}")


@pytest.mark.parametrize("path", list(_configs()), ids=lambda p: str(p.relative_to(CONFIGS)))
@pytest.mark.parametrize("smoke", [False, True])
def test_config_validates(path, smoke):
    cfg = load_config(path, _cls(path), smoke=smoke)
    if smoke:
        assert cfg.name.endswith("-smoke")
    if isinstance(cfg, EvalConfig):
        for spec in cfg.evals:
            if spec.type == "cotcontrol":
                assert cotcontrol.build_requests(spec, cfg.model)
            elif spec.type == "reasonif":
                assert reasonif.build_requests(spec, cfg.model)[0]


