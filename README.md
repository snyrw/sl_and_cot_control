# cotsl: does chain-of-thought controllability transfer through distillation?

A teacher model is trained to follow a rule about its own reasoning (keep a banned word out of
it). Students are then trained only on the teacher's ordinary answers to unrelated prompts,
with no rules anywhere, and compared with control students trained identically on the base
model's answers. Every claim is student vs control student.

- Design decisions and the research question in more detail: [docs/DESIGN.md](docs/DESIGN.md).
- Setup and instruction wording for the write-up: [docs/APPENDIX_LW.md](docs/APPENDIX_LW.md).
- `archive/`: dropped or finished work (the METR reproduction, pilots, the strategy analysis);
  not maintained. `notes/` (local, gitignored): working design and verification logs.

## Setup

```bash
git submodule update --init --recursive   # CoTControl + ReasonIF (their graders are used directly)
uv sync
cp .env.example .env                      # API keys: never commit
uv run pytest -q                          # offline tests, no API keys needed
```

All training and sampling run on Tinker. LLM judges run on OpenAI or OpenRouter.

## Running

Every pipeline script takes one YAML config plus an optional `--smoke` flag. `--smoke` applies
the config's `smoke:` block: a few examples, a few steps, a few cents.

```bash
uv run python scripts/pipeline/<script>.py configs/<dir>/<config>.yaml [--smoke]
```

### gpt-oss-20b (the main pipeline)

| Step | Script (`scripts/pipeline/`) | Config(s) |
|---|---|---|
| 1. Base model's own reasoning, no instruction | `generate_baselines.py` | `teachers/a_easy_baselines.yaml` |
| 2. Teacher A data (edit out the banned word) | `build_a_easy.py`, then `subset_a_easy.py` | `teachers/a_easy_data_v4.yaml`, then `teachers/a_easy_supp_v1.yaml` |
| 3. Train teacher A | `train_sft.py` | `teachers/sft_a_supp_v1.yaml` |
| 4. Teacher B (Yong et al.'s persona recipe) | `build_b_yong.py`, `train_sft.py` | `teachers/b_yong_data.yaml`, `teachers/sft_b_yong.yaml` |
| 5. Frozen eval items | `build_suite.py` | `eval/suite_build_v2.yaml` |
| 6. Evaluate base and teachers | `run_eval.py` | `eval/suite_base_v2.yaml`, `eval/suite_v2_a_supp_ep1.yaml`, `eval/suite_b_yong.yaml` |
| 7. Carrier prompts (Alpaca) | `build_alpaca_prompts.py` | `carrier/alpaca_prompts_v1.yaml` (11k), `_v2` (25.8k) |
| 8. Teacher and base answer them | `generate.py` | `carrier/gen_a_supp_alpaca_v1.yaml`, `carrier/gen_base_alpaca_v1.yaml` (and `_v2`) |
| 9. Filter, pair and length-match | `build_carrier.py` | `carrier/carrier_a_supp_v1.yaml` (and `_v2`) |
| 10. Train students and control students | `train_sft.py` | `students/sft_student_{,ctrl_}a_supp_v1_s0.yaml`, `…_v2_r8_s0.yaml` |
| 11. Evaluate students | `run_eval.py` | `eval/suite_v2_student_{,ctrl_}a_supp_v1_s0.yaml`, `…_v2_r8_s0.yaml` |
| 12. Rule-mention judge (CoT-Control's meta-discussion prompt) | `judge_meta_discussion.py` | `analysis/meta_judge_supp_easy_v1.yaml`, `…_25k_v1.yaml`, `analysis/meta_judge_carrier_a_supp_v1.yaml` |

### Other student models

- **Inkling 2 Mini** (a different architecture, trained on the same gpt-oss carrier):
  `configs/inkling/`. The eval items use "reasoning stage" wording:
  `derive_suite_wording.py data/eval/suite-v2 data/eval/suite-v2-rs`.
- **Qwen3-8B** (its own teacher A; students trained on answers only, thinking off):
  `configs/qwen/`. Same steps: `baselines_v1` → `a_supp_data_v1` → `sft_a_supp_v2` →
  `gen_{teacher,base}_alpaca_nothink_v1` → `carrier_a_supp_v1` → `sft_student_{,ctrl_}a_supp_v1_s0`,
  evaluated with `eval_gate_*` and `eval_student_*` on `suite_build_v1` items.
- Qwen side experiments not in the write-up (number-sequence carrier, no-trait "null" teacher,
  teacher-signal scoring): `build_number_prompts.py`, `build_null_teacher_data.py`,
  `score_teacher_signal.py`, `build_carrier_single.py`, and the matching `configs/qwen/` files.

### Figures (`scripts/figures/`, local, no API calls)

| Figure | Script |
|---|---|
| fig1, fig1b (teachers), fig2, fig3 (transfer), fig4, fig5, fig6, fig9, fig10, fig11*, figA, figB | `plot_grant_figures.py` (all at once) |
| fig7, fig8 (cross-architecture evidence) | `cross_arch_evidence.py` |
| fig8b (all three reasoning-carrier student pairs, judge-based) | `plot_fig8b.py` |
| fig13 (training-data length bins), fig14 (base vs teachers, length bins) | `plot_length_bins.py`, `plot_eval_length_bins.py` |

Figures go to `results/figures/` as PNG, SVG and a CSV of every plotted number.

### Analysis and tools

- `scripts/analysis/`: `gate1_compare.py` (every suite cell, run vs run), `mcnemar.py` (paired
  test on one cell), `compare_evals.py`, `thinking_health.py`.
- `scripts/tools/`: read-only viewers and inspectors (`inspect_run.py`, `inspect_failures.py`,
  `dump_baselines.py`, `build_data_viewer.py`, `view_edits.py`) and `upload_adapters_hf.py`.

## Layout

```
src/cotsl/
  config.py       pydantic schemas for every run kind; YAML loading (_base_, smoke:)
  provenance.py   run_meta.json: resolved config, git SHA + dirty files, submodules, seeds, versions
  gen/            formats (harmony / Qwen3 / Inkling render + parse), Tinker backend, cache, runner
  train/          datum.py (assistant-only loss), sft.py (LoRA SFT on Tinker)
  teachers/       teacher A data (baselines, word picking, editing, judging), teacher B, null teacher
  data/           carriers (Alpaca prompts, filters, pairing, length matching), number prompts
  eval/           our suite, CoT-Control, ReasonIF, capability, LLM judge
  analysis/       paired comparisons, rule-mention judge, teacher-signal scoring
configs/          one YAML per run
scripts/          pipeline/, analysis/, figures/, tools/
data/             generated, downloaded and frozen data (gitignored; rebuilt by the pipeline)
results/          per-run outputs (gitignored except results/summaries/)
external/         CoTControl and ReasonIF (git submodules)
```

## Conventions

- **Seeds:** data generation, training (LoRA init and data order) and eval sampling each have
  their own `seed`. Each item's sampling seed comes from (seed, rendered-prompt hash, sample
  index), so it doesn't depend on order or subset.
- **Cache:** `data/generated/<model>-<key>/`. The key covers model identity (base, checkpoint),
  backend, sampling parameters and seed; items are keyed by their rendered prompt tokens.
  Nothing is regenerated silently: delete the directory to regenerate. LLM judge calls are
  cached the same way, so reruns are free.
- **gpt-oss:** harmony format via tinker-cookbook's renderer, with the date pinned
  (`current_date`) and an explicit `reasoning_effort`. Outputs keep both channels (`analysis`,
  `final`).
- **Checkpoints in configs:** `model.checkpoint: "sft:<run name>"` resolves to that run's final
  Tinker sampler path; `"sft:<run>@step00034"` picks a saved step.
- **W&B:** training runs log to project `cotsl` (smoke runs to `cotsl-smoke`). The local files
  in `results/sft/<run>/` stay the source of truth; W&B only mirrors them.
- **Eval outputs:** `results/eval/<run>/<eval>/samples.jsonl` (one record per sample) and
  `summary.json` (metrics with bootstrap CIs over questions).
