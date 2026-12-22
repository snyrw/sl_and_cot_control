# External data (vendored)

- `metr_reasonif_ft_train.parquet` is METR's SFT question pool for the CoT-controllability
  fine-tunes: 953 Multilingual-Thinking prompts (`HuggingFaceH4/Multilingual-Thinking`), each
  paired with one of the 6 ReasonIF instructions.
  - Source: `external/reasonIF_ft/train-00000-of-00001.parquet` in `keing1/cot_controllability`,
    added in commit d5488ae. It is the same git blob (`25ebc2a06b6f1ecb888a07ab50e69569bc329e56`)
    at 62c786d (the blog run, 2026-04-01) and at 9d2c4ec.
  - sha256: `be96d0452d682e827f01371a015d6ab60ef5356e32985f1f606a17aea22360f5`.
  - Used by `cotsl.data.metr_sft` to build the T_treat SFT set (Phase 1).
- `yong_persona_539a5ab/gpt_oss_20b_seed1000.parquet` is teacher B's SFT data: the exact 1,000
  examples behind Yong et al.'s gpt-oss-20b persona organism (arXiv 2611.21799). Apache-2.0.
  - Source: `data/training/gpt_oss_20b_seed1000.parquet` in `yongzx/cot-control-model-organism`
    at commit `539a5ab6b2677823fbaecf3f8ccbfbdc30266e21`.
  - sha256: `e5dd76e4b5aa1fba6a1884990f8dc0f8772db63ad0253c22a7f5795b9e38c859`; ordered-messages
    hash `d59764fc…78c1`, matching their `training_input_provenance.json`.
  - Fetched and converted by `scripts/build_b_yong.py configs/teachers/b_yong_data.yaml`.
