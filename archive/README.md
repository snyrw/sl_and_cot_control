# Archive

Code, configs and tests from directions that were dropped or finished, kept for reference.
**Not maintained:** nothing here is run by the pipeline or the tests, and it may no longer
work against the current `src/cotsl`.

- `scripts/`: phase-0 end-to-end check; the METR reproduction (Phase 1: SFT data builder and
  appendix figures); the editor-model pilot; the hand-label and LLM-judge strategy analyses
  (rephrase / omission), dropped as too definition-dependent; an older per-task student figure.
- `src/cotsl/`: the modules only those scripts used (`data/metr_sft.py`,
  `teachers/editor_pilot.py`, `teachers/judge_agreement.py`, `analysis/strategy_judge.py`).
- `configs/`: Phase 0 and Phase 1 runs, editor pilots, the strategy judge, and student and eval
  configs for training seeds 1 and 2, which were never run (gpt-oss-20b left Tinker first).
- `tests/`: tests of the archived modules.
