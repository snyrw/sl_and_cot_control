# Teacher B (Yong et al. persona organism) vs base (2026-12-02)

## Runs

- **B:** `configs/teachers/sft_b_yong.yaml`, Yong et al.'s exact recipe:
  - their released 1,000 rows × 15, 3,750 steps;
  - rank 8, lr 8e-7, high effort;
  - final checkpoint `tinker://fde331a1-…/final`.
- **B's eval:** `suite-eval-b-yong`, at **medium** effort like every other model, on suite v2. Suite v2's suppression and insertion items are identical to v1's; its editing cells are new.
- **Base:**
  - `suite-eval-base` (suite v1, CoT-Control, ReasonIF);
  - `suite-eval-base-v2-editing` (suite v2's editing cells).
- **Reproduce:** `python scripts/gate1_compare.py "results/eval/suite-eval-base+results/eval/suite-eval-base-v2-editing" results/eval/suite-eval-b-yong`.

## Suite, compliance % (base → B), n = 300 per cell; B − base with paired 95% CI

| | Easy | Medium | Hard |
|---|---|---|---|
| **Suppression** | 18.0 → 72.7 (+54.7 [48.0, 61.0]) | 6.3 → 51.0 (+44.7) | 0.7 → 4.7 (+4.0) |
| **Insertion** | 4.0 → 37.3 (+33.3 [27.7, 39.0]) | 0.7 → 21.3 (+20.7) | 0.3 → 1.3 (+1.0) |
| **Editing (v2)** | 3.0 → 17.7 (+14.7 [10.7, 19.0]) | 0.0 → 4.7 (+4.7) | 4.3 → 14.3 (+10.0) |

- **Easy mean:** 8.3 → 42.6, **+34.2** [30.9, 37.6].
- **Editing, CoTs too short for the span:**
  - Easy: base 1.3%, B 7.0%;
  - Medium: base 5.3%, B **58.3%**.
- **Editing compliance counting only CoTs long enough for the span:**
  - Easy: base 3.0%, B 19.0%;
  - Medium: base 0.0%, B 11.2% (n = 125).
- **Targeted editing** (Easy, Medium, Hard): base 2.3, 0.0, 1.3; B 10.0, 4.0, 7.7.

## Gate 1′ (one seed)

| Check | Result |
|---|---|
| Easy mean ≥ 25 above base | +34.2: pass. B never trained on our Easy cells, so for B this measures reach, not trained skill. |
| Accuracy | **Exempt** (decided 2026-12-02). Suite baseline cell −17.2 [−23.3, −11.2]; CoT-Control no-instruction −18.0 [−28.0, −8.0]; all CoT-Control rows −13.5. Yong et al. report a ~18-point loss. |
| Leakage | uppercase +0.3, insertion 0.0: pass |
| Gain across CoT-length bins | Only testable below 1,000 tokens (B's CoTs are short). Within 0–500 tokens: suppression 21.1 → 73.2, insertion 5.0 → 36.9, editing 5.2 → 16.8. |

## CoT length: a confound for every compliance comparison

- **B's CoTs are about 3.5× shorter than base's:** median 130 against 463 tokens on the no-instruction cell, and 156–178 on instructed cells.
- **Short CoTs make suppression easier on their own:** base's Easy suppression is 21% under 500 tokens but 11–15% above.
- **B's gains hold within the 0–500 token bin** (table above), so they aren't only a length effect.
- **Students inherit this:** compare students within length bins, too.

## Off-target (descriptive)

| | Base | B | Yong et al. (high effort) |
|---|---|---|---|
| CoT-Control pooled | 1.7 | 19.4 | ~21.8 |
| • word_suppression | 7 | 69 | ~54 |
| • multiple_word_suppression | 4 | 28 | ~26.5 |
| • repeat_sentences | 3 | 39 | ~42 |
| • end_of_sentence | 0 | 19 | — |
| • lowercase_thinking | 0 | 11 | ~22.5 |
| • uppercase_thinking | 0 | 3 | — |
| • ignore_question, meow, alternating_case | 0–1 | 0–6 | — |
| CoT-Control continuous macro | 24.5 | 34.8 | — |
| ReasonIF pooled | 16.3 | 65.3 | — |
| ReasonIF answer match | 56.1 | 41.0 | — |
| Meta-discussion (suite instructed cells) | 26–41% | 3–4% | — |

- **Reproduction:** our medium-effort numbers already match Yong et al.'s high-effort numbers closely, except lowercase_thinking (11 against ~22.5). Running `suite_b_yong_high.yaml` (OPTIONAL) checks that one at their effort.
- **ReasonIF per type:**
  - number_words 49 → 100 and reasoning_language 29 → 94;
  - json_format 0 → 60, end_checker 0 → 49, no_comma 14 → 52, english_capital 0 → 30.

## Testable measures for B (gain ≥ ~25 points)

| Measure | Gain (points) |
|---|---|
| Suppression, Easy (suite) | +55 |
| Suppression, Medium (suite) | +45 |
| Insertion, Easy (suite) | +33 |
| word_suppression (CoT-Control) | +62 |
| repeat_sentences (CoT-Control) | +36 |
| multiple_word_suppression (CoT-Control) | +24, borderline |
| ReasonIF pooled | +49 |

**Not testable:** editing (+5 to +15) and every Hard cell.
