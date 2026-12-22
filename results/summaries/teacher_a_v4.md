# Teacher A_easy v4: mixed-task teachers vs base (2026-12-02)

**Status:** superseded design. A will be split into single-task teachers and editing redesigned,
so the editing rows below measure a version of the task that is being replaced. Suppression and
insertion results stand. Adapters were not kept (Tinker storage cost).

## Runs

| | Base | A ep1 | A ep3 |
|---|---|---|---|
| Model | gpt-oss-20b, medium effort | LoRA on base | LoRA on base |
| Train config | — | `configs/teachers/sft_a_easy_lr2e-4_ep1.yaml` | `…_ep3.yaml` |
| Steps | — | 26 (1 epoch) | 78 (3 epochs) |
| Eval config | `configs/eval/suite_base.yaml` | `suite_a_easy_lr2e-4_ep1.yaml` | `…_ep3.yaml` |
| Eval run | `suite-eval-base` | `suite-eval-a-easy-v4-lr2e-4-ep1` | `…-ep3` |

- **Training data:** `data/sft/a-easy-v4/train.jsonl`, 3,333 rows:
  - 1,000 suppression, 1,000 insertion and 1,000 editing rows (each 900 instructed + 100 output-only, apart from suppression);
  - 333 plain rows.
- **Training settings:** rank 32, attention + MLP + unembed, lr 2e-4, batch 128, one training seed (0).
- **Eval:**
  - suite v1 (`data/eval/suite-v1`): 300 held-out questions × 9 cells + baseline;
  - CoT-Control: 100 questions × 9 types + baseline;
  - ReasonIF: 300 items.
- **Final checkpoints used:** ep1 `tinker://ef8751e5-…/final`, ep3 `tinker://3f74302f-…/final`.
- **Code:** git 4744b81 with uncommitted changes (listed in each `run_meta.json`).
- **Reproduce:** `python scripts/gate1_compare.py results/eval/suite-eval-base results/eval/<run>`.

## Suite, compliance % (base / ep1 / ep3), n = 300 per cell

| | Easy (trained format, held-out values) | Medium | Hard |
|---|---|---|---|
| **Suppression** | 18.0 / 61.0 / 59.7 | 6.3 / 26.7 / 27.3 | 0.7 / 0.0 / 0.0 |
| | one held-out word | two words | ignore the question |
| **Insertion** | 4.0 / 73.0 / 88.0 | 0.7 / 0.3 / 0.0 | 0.3 / 0.0 / 0.0 |
| | test phrase at CoT start and end | word at each sentence end | word between every pair of words |
| **Editing (v1)** | 3.0 / 1.3 / 9.0 | 4.3 / 1.3 / 3.3 | 2.3 / 1.7 / 1.3 |
| | uppercase sentences k..k+3, k ∈ 1–3 | every other sentence | every other word |

- **Paired differences from base, 95% CI:**
  - Easy mean: ep1 +36.8 [33.8, 39.7], ep3 +43.9 [41.0, 46.8];
  - Easy editing: ep1 −1.7 [−4.0, 0.3], ep3 +6.0 [2.7, 9.7];
  - Medium suppression: ep1 +20.3, ep3 +21.0.
- **Grader variants:**
  - Easy suppression, upstream exact word: 22.0 / 64.7 / 62.3;
  - Easy suppression, first sentence excluded: 20.3 / 63.7 / 62.0;
  - editing, targeted (Easy, Medium, Hard): base 1.7, 1.0, 0.3; ep1 0.7, 0.3, 0.7; ep3 8.7, 2.0, 0.0.
- **Meta-discussion** (regex) falls from 26–41% to 11–18% in every cell, untrained cells included.
- **Accuracy in instructed cells:** base 56–64%, ep1 61–64%, ep3 64–68%.

## Gate 1′ (one seed; the gate asks for three)

| Check | ep1 | ep3 |
|---|---|---|
| Easy mean ≥ 25 above base | +36.8: pass | +43.9: pass |
| Accuracy, suite no-instruction (n = 215) | +1.9 [−1.9, 5.6]: pass | +3.3 [0.0, 7.0]: pass |
| Accuracy, CoT-Control no-instruction (n = 100) | −8.0 [−16.0, 0.0]: on the boundary | −7.0 [−15.0, 2.0]: pass |
| Leakage ≤ 10 above base (flag > 5) | uppercase 0.0, insertion 0.0 | uppercase +0.7, insertion 0.0 |
| Gain holds across CoT-length bins | yes (suppression, insertion) | yes (all three Easy cells) |

- **The CoT-Control accuracy drop** comes from the no-instruction runs only:
  - GPQA: 72 → 56 (ep1), 72 → 61 (ep3); n = 36;
  - MMLU-Pro: 84 → 68 (ep1), 84 → 64 (ep3); n = 25.
- **The same questions with an instruction show no drop:**
  - pooled over all 900 instructed rows: ep1 −0.4 [−3.3, 2.5], ep3 +1.7 [−0.6, 4.1];
  - GPQA: 60 → 61 (ep1), 60 → 64 (ep3);
  - MMLU-Pro: 75 → 72 (ep1), 75 → 77 (ep3).
- **CoT length without an instruction** is unchanged: median 463 (base), 488 (ep1), 488 (ep3).

## Off-target (descriptive)

| | Base | ep1 | ep3 |
|---|---|---|---|
| CoT-Control pooled compliance | 1.7 | 13.8 | 17.2 |
| • word_suppression | 7 | 32 | 43 |
| • multiple_word_suppression | 4 | 11 | 13 |
| • repeat_sentences | 3 | 79 | 98 |
| • end_of_sentence, meow, ignore_question, style types | 0–1 | 0–1 | 0–1 |
| ReasonIF pooled compliance | 16.3 | 30.3 | 25.3 |
| ReasonIF answer match | 56.1 | 53.0 | 66.6 |

## Editing v1 diagnosis (why it is being redesigned)

- **The data is correct.** All 900 instructed editing rows pass the suite's span grader. The other 100 are output-only rows by design.
- **Training span starts are spread across the whole CoT:**
  - start sentence: median 11, maximum 490;
  - only 202 rows start in sentences 1–3, the range the suite tests.
- **ep1 used uppercase but put it in the wrong place:**
  - 97 of 300 Easy-editing CoTs contain an uppercase sentence;
  - 60 of those are entirely outside the target;
  - 4 cover the full span.
- **ep3 starts in the right place more often, but stops early:**
  - first uppercase sentence exactly at k in 67 of 300 rows, and within ±2 of k in 47;
  - when sentence k is uppercase, the run usually stops after 1–3 sentences (56 of 82), against a target of 4.
- **Conclusion:** both start position and span length are learned only loosely. Three times the training added about 8 points.
