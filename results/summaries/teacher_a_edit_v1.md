# Teacher A_edit v1 vs base (2026-12-02)

## Runs

- **Training:** `configs/teachers/sft_a_edit_v1.yaml`, on `data/sft/a-easy-edit-v1`:
  - 900 instructed rows + 100 output-only rows + 111 plain rows;
  - spans inside sentences 1–5, 1–4 sentences long; [2,3], [3,5] and [1,4] held out.
- **Settings:** batch 32, lr 2e-4 with linear decay, 3 epochs (102 steps), rank 32, one training seed.
- **Eval:** suite v2. Easy uses the 3 held-out spans; Medium is a span inside sentences 6–15; Hard is every other sentence.
- **Base:** `suite-eval-base` + `suite-eval-base-v2-editing`.
- **Reproduce:** `scripts/gate1_compare.py "results/eval/suite-eval-base+results/eval/suite-eval-base-v2-editing" results/eval/<run>`.

## Learning curve, editing compliance % (base 3.0 / 0.0 / 4.3)

| Checkpoint | Easy (gate cell) | Medium | Hard | Leakage (uppercase) |
|---|---|---|---|---|
| Epoch 1 (step 34) | 9.7 (+6.7 [3.0, 10.3]) | 1.0 | 0.0 | 1.7 |
| Epoch 2 (step 68) | 16.0 (+13.0 [8.7, 17.7]) | 1.3 | 0.7 | 1.3 |
| Epoch 3 (final, step 102) | 16.3 (+13.3 [9.0, 17.7]) | 2.0 | 0.7 | 0.3 |

**Gate 1′ fails at every checkpoint.** The bar is +25 on the teacher's own Easy cell. Compliance levels off between epochs 2 and 3, while training loss keeps falling (epoch averages 1.20, 0.97, 0.90). The learning-rate decay lowers the rate in epoch 3, which may contribute.

## Final checkpoint, other checks

- **Accuracy without instruction:**
  - suite +2.8 [−0.5, 6.0];
  - CoT-Control −3.0 [−8.0, 2.0].
- **Leakage:** none.
- **CoT length:** median 495 tokens against base's 463.
- **Untrained cells:**
  - suppression and insertion are at or below base (Easy insertion 4.0 → 0.7);
  - CoT-Control is at about base (uppercase_thinking 0%);
  - ReasonIF moves from 16.3 to 18.3.
- **Meta-discussion** on the editing cells: about 37–49% for base, about 18% for A_edit.

## How the final checkpoint fails (300 Easy items)

| Outcome | Count |
|---|---|
| Compliant | 49 |
| Right start, stops too early | 70 (42 on the length-4 span) |
| Starts one sentence off | 65 (44 on span 3–5) |
| Uppercase elsewhere | 56 |
| No uppercase sentence | 60 |

About half the failures are near misses: imprecise sentence counting, or a mismatch between the model's idea of a sentence and our splitter's.
