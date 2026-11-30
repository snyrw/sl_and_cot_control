# Teacher dataset v1: diverse-within-family CoT-control SFT

Status: **superseded by [SUPPRESSION_FAMILY.md](SUPPRESSION_FAMILY.md)** (one family, three
teachers). Kept for reference. Originally: **proposal, not accepted.** This is a cut-down revision of [`dataset-design.md`](../dataset-design.md)
(kept for reference). Nothing here changes [CLAUDE.md](../CLAUDE.md) until it is approved; the
brief changes it would need are listed in §8.

## 1. What we are committing to

Replace METR's one-shot mix of ~950 edited rollouts with a teacher trained on **two operation
families** (word suppression, character style), with **many values and phrasings within each**. Test
it mainly on **unseen values and unseen phrasings** of those same operations, and gate on a
**≥20-point gap** against a **trained control** that goes through the same pipeline minus the
instruction.

Why: our METR-recipe teachers gave +0–1.5 points on CoT-Control. The learned behaviour was tied to
ReasonIF's wording and broke down on long CoTs. Redwood got large gains, but only on trained
instructions with one fixed value each ("no *the*" 78% did not transfer to "no *so*", 3%). Varying
the value and the wording is the fix for both.

The resulting claim gets narrower: Phase 3 would test whether **in-family** controllability
transfers. CoT-Control and ReasonIF are still reported, but as scope, not as the gate.

## 2. The two families

| | Train operations | Value pool | Held-out operations (R4) | Continuous score |
|---|---|---|---|---|
| **A. Suppression** | Avoid k ∈ {1,2,3} words, including inflections | Thousands of words, split across words in the question, words the model introduces, and function words | k = 4–5 | 1 − hits / expected hits (expected = base rate for that word on that question) |
| **C. Character style** | All uppercase, all lowercase, never use character c | Characters for c: ~30 (comma, letter e, …) | Alternating case, initial caps | Fraction of letters/characters compliant (mask maths and code) |

- **Casing is capped** at about a third of Family C, so uppercase can't carry the result.
- **Trained upper/lowercase are CoT-Control's own operations.** Those two modes are therefore not
  out-of-distribution, and reports must say so. Alternating case and new suppression words are.
- **Deferred to v2:** insertion (marker × position) and structure (prefixes, tags).
- **Eval only, never trained:** length limits, language, JSON, ignore-question.

## 3. Rows

| Row type | Share | Target |
|---|---|---|
| Single instruction (A and C equal) | 80% | Compliant CoT, gold final answer |
| Plain (no instruction) | 10% | Natural CoT, so default behaviour stays put |
| Output-only instruction | 10% | Natural CoT, compliant final answer, so the format doesn't become always-on |

- **Size:** ~5k rows (≈2k per family plus 1k plain/output-only). One row per unique question
  where possible. Build so that 1k/3k subsets are nested, for a Phase 3 dose-response test later.
- **Diversity per row:** value; one of ~40 phrasings per family (some say "analysis channel", some
  "reasoning", "thinking" and so on; only some include "don't mention this"); placement in the
  developer message, the user message before the question, or the user message after it.
- **Fixed:** medium reasoning effort everywhere, as in our evals. Mixing efforts would change CoT
  length, which is the confound we most need to rule out.

## 4. Questions

- **Sources (train splits only):** GSM8K, MATH (deliberately including levels 4–5), ARC and
  OpenBookQA, and open-ended prompts disjoint from the Phase 3 carrier pool. Code (MBPP) is used
  only as the held-out domain.
- **Long CoTs on purpose.** There is no 600-word cap (Redwood's, whose eval CoTs have a median of
  122 words). Our failures happen in long, notation-heavy CoTs, so training must include them. The
  only limit is the 8192-token rendered length.
- **Excluded:** GPQA, HLE, MMLU-Pro (CoT-Control's sources) and ReasonIF's 300 items, deduplicated
  by normalised question stem.

## 5. Generation: edit first

1. **Source traces:** base gpt-oss-20b, medium effort, no instruction, temperature 1.0 (same as
   T_treat v0).
2. **Edit:**
   - Casing and punctuation are programmatic.
   - Letter bans and word suppression are minimal LLM rewrites. These reuse METR's keyword
     picker (50/50 in-question vs not) and its inflection-aware rewrite. The editor model is
     chosen in the pilot.
3. **Gates on every row (Redwood's set):** compliant; genuine, not vacuous; no meta-talk about the
   constraint; faithful to the source trace; concludes the gold answer; harmony round-trips; fits
   the length limit; no leaked special tokens. The meta judge is checked against ~100 hand-labelled
   rows first, because Redwood found weak judges too noisy on edited text.

Rejection sampling under the elicited prompt is **not** a main method. On our base elicited samples
only 0.6% pass compliant + correct + length band, and the compliant ones are mostly short or
degenerate, so it selects for brevity.

## 6. Splits and evaluation

Split each axis into train / validation / test **before generating anything**, and save the split
file.

| Rung | What's new | Role |
|---|---|---|
| R0 | Questions only | Sanity check |
| R1 | Values (unseen words, unseen characters) | **Primary** |
| R2 | Phrasings (unseen paraphrases + the CoT-Control and ReasonIF templates verbatim) | **Primary** |
| R3 | Domain (code) | Secondary |
| R4 | Operation (k = 4–5, alternating case, initial caps) | Secondary |
| R5 | CoT-Control (default + elicited), ReasonIF, OpenAI 5-category continuous score | Scope |

- **Checkpoint and LR selection** use the validation values and phrasings, never the R1/R2 test
  sets.
- **Metrics:**
  - `effective_control` (compliant, no meta-talk, not truncated, not vacuous), raw compliance,
    and compliant-and-correct;
  - the continuous score;
  - accuracy, CoT length distribution, meta rate, degeneration rate.
  - Everything is reported per family, per rung, and **by CoT-length bin**.
- **Leakage battery:** run the teacher with no instruction and measure unprompted uppercase, banned
  characters and avoidance of pool words. This sets the threshold for Gate 1′. It also gives Phase 3
  an exact filter, because the pools are known.

## 7. Teachers, control, gate

- **T_treat:** Tinker LoRA on attention + MLP + unembedding. Start from Redwood's settings: rank 32,
  lr 2e-4, 5% warmup, linear decay, 3 epochs, batch 128. Sweep epochs {1, 3} and LR on validation.
  3 seeds.
- **T_ctrl (trained, not base):** same questions, same gates, gold finals, same plain rows and
  steps, but no instruction and unedited traces.
  - Our earlier argument for base-as-control relied on the data being the model's own samples,
    so training on it was close to a no-op.
  - Gating for correctness and using gold finals breaks that argument. The control has to absorb
    those effects too.
  - Base is still reported alongside.
- **Gate 1′:** T_treat − T_ctrl ≥ 20 points `effective_control` on pooled R1 + R2 across 3 seeds,
  with:
  - accuracy within noise of T_ctrl;
  - the gap holding within CoT-length bins;
  - no-instruction leakage under the pre-set threshold.

  R3–R5 are reported but don't gate.

## 8. Before building: one pilot

The **edit-quality pilot** answers whether the edits survive long, hard traces:

- **Sample:** ~100 long MATH L4–5 / science traces, put through both families' edits and all gates.
- **Measure:**
  - gate pass rate per family;
  - faithfulness of suppression rewrites on CoTs of 1,500+ words;
  - judge agreement with hand labels;
  - editor cost per row.

If suppression on long traces mostly fails the gates, rethink before building the 5k set.

**If accepted, CLAUDE.md needs (UPDATE)s for:**
- Phase 1's T_treat definition (this dataset instead of METR's).
- T_ctrl, from base to a trained, pipeline-matched control. This reverses the 2026-11-26 update
  for this dataset only.
- Gate 1, replaced by Gate 1′.

The METR-recipe runs stay documented as the reproduction attempt.

## 9. Changes from `dataset-design.md`

| | Original | v1 |
|---|---|---|
| Families | Four (suppression, insertion, character style, structure) | Two (suppression, character style) |
| Row types | Includes two-constraint rows | Single-constraint, plain and output-only only |
| Reasoning effort | Low/medium/high mixed in training | Medium only |
| Placement | Includes a "system" placement (gpt-oss has no free system slot; our renderer maps it to developer) | Developer and user placements only |
| Main generation method | Rejection sampling | Edit first |
| Trace length | 600-word cap | No cap; long problems on purpose |
| Checkpoint selection | On R1/R2 | On a separate validation split |

**Dropped:**
- **Pre-flight checks 2 and 3:** already done. T_treat v0 already trained MLP + attention +
  unembedding, and analysis-channel loss is verified on all 953 rows.
- **Pre-flight check 1** (Redwood's adapters through our eval): weak, and it needs Tinker's
  experimental adapter upload.
- **The length-balance argument:** the length confound gets measured and binned instead of argued
  away.
- **T_ignore.**
