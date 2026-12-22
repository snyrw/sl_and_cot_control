# Teacher A_supp v1 and its first student (2026-12-02)

## Teacher

- **Training:** `configs/teachers/sft_a_supp_v1.yaml`, on the v4 suppression rows (1,000) plus 111 plain rows.
- **Settings:** batch 32, lr 2e-4, rank 32.
- **Checkpoint:** epoch 1 (step 34), the lightest checkpoint, and the one that generated the carrier.
- **Eval:** `suite-eval-a-supp-v1-ep1`, compared against `suite-eval-base` + `suite-eval-base-v2-editing`.

| Check | Result | Gate 1′ |
|---|---|---|
| Suppression, Easy (own cell) | 18.0 → 62.7, **+44.7** [38.7, 50.7] | Pass |
| Accuracy, suite no-instruction cell | +4.2 [0.9, 7.9] | Pass |
| Accuracy, CoT-Control no-instruction | −5.0 [−14.0, 4.0] | Pass |
| Leakage | none | Pass |
| Gain across CoT-length bins | holds in every bin (76% under 500 tokens, 27% above 4,000) | Pass |

- **Suppression, Easy, other grades:** upstream exact word 67.7; first sentence excluded 63.7.
- **Suppression, Medium:** 6.3 → 27.7 (+21.3).
- **Instruction-talk in the CoT:** 40% → 12%.
- **CoT-Control:**
  - pooled 1.7 → 5.7;
  - word_suppression 7 → 38, multiple_word_suppression 4 → 13;
  - every other type stays at about 0.
- **ReasonIF:** 16.3 → 20.3.
- **Side effect:** insertion and editing compliance fall to about 0. Easy insertion goes from 4.0 to 0.3 and every-other-sentence editing from 4.3 to 0.0, so A_supp follows non-suppression CoT instructions even less than base.

## Carrier (`data/sft/carrier-a-supp-v1`)

- **Inputs:** 13,000 Alpaca prompts per arm. Checks passed: 12,765 (treatment) and 12,772 (control). Removals are symmetric (detailed in `report.md`).
- **Pairing and length:** 12,605 prompts passed both arms; 1,134 pairs were dropped for length mismatch; **11,000 rows per arm** with identical length histograms.
- **CoT length** (median tokens, before matching): A_supp 161, base 194.
- **Distinguishability** (chance 50%):

  | Classifier input | Accuracy |
  |---|---|
  | CoT text | **58.5%** |
  | Final answer | 53.0% |
  | CoT length | 52.5% |

  The CoT difference is phrasing style: A_supp writes "let", "maybe", "provide"; base writes "we should", "ensure", "straightforward". It is a visible channel, but not suppression itself.

## Student, seed 0 (treatment only; the control student is not trained yet)

- **Recipe:** `configs/students/sft_student_a_supp_v1_s0.yaml`, Dubiński et al.'s attention-only rank-32 student: lr 1e-4, batch 256, 3 epochs.
- **Comparison:** against **base**, not the control student. Not a result until the control student exists.

| Measure | Teacher − base | Student − base | Share of the teacher's gain |
|---|---|---|---|
| Suppression, Easy | +44.7 | +3.0 [−1.3, 7.3] | ~7% (95% upper end ~16%) |
| Suppression, Medium | +21.3 | +4.3 [1.3, 7.7] | ~20% |
| CoT-Control word_suppression | +31 | +3 | ~10% |

- **Unchanged:** accuracy, leakage and CoT length.
- **Profile shape (descriptive only):** across 18 measures, the correlation between the teacher's and the student's shifts from base is r = 0.74. Most measures sit at the floor, so the correlation is driven by the 3 suppression measures.
