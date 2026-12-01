# Teacher plan v2: narrow vs broad teachers

Status: **proposal, updated 2026-11-30.** This supersedes the teacher plan (the L1/L2/L3 ladder)
in [SUPPRESSION_FAMILY.md](SUPPRESSION_FAMILY.md), which is now a design record (word picker,
pool findings, level pilot). Sources are in [VERIFY.md](VERIFY.md).

## 1. Framing

- The brief's question is unchanged: does a teacher's CoT-controllability gap reach a student
  through its outputs? Claims are always treatment student vs control student.
- Every teacher has two measurable parts, and the SL test asks whether each one transfers:
  - **a trained skill** (on-target): its trained operations, tested on held-out items;
  - **a spillover profile** (off-target): its shift on measures it never trained on.
- "Controllability" is not one quantity. Suppression controls correlate with each other
  (ρ 0.74), addition/style controls with each other (0.61), and the two groups at about −0.29
  (Van Deventer et al.). It is measured as a profile, never as one number.
- **Each measure has one job** (§4). Most design problems so far came from asking one benchmark to
  do two jobs.

## 2. Teachers

| Teacher | Trained on | Rows | Role |
|---|---|---|---|
| **A_easy** | The Easy level of our suite (§4): one-word suppression, start/end insertion, and (pending) span uppercase | ~1k per operation | Narrow and deep; on-target |
| **B** | Yong et al.'s persona control: CoTs rewritten in a persona's voice; no benchmark instructions | ~1k (their gpt-oss-20b organism), from a 15k pool | Broad; every benchmark type is off-target |
| (OPTIONAL) **A_mode** | A whole-CoT style switch only (e.g. uppercase) | ~1k | Only if we want the mode-vs-skill contrast (below) |

- **Shared:**
  - the control teacher is base gpt-oss-20b (same harmony settings);
  - the Redwood-style recipe with an lr × epoch sweep; pick the lightest run that passes Gate 1′;
  - one question source for both teachers (§3), which removes the biggest A-vs-B confound.
- **No whole-CoT style switch in A.**
  - *Why:*
    1. It has no values to hold out, so a gain can't be told apart from emitting one fixed style
       on cue.
    2. Unprompted drift would change whole CoTs. That would fail A's distinguishability test and
       take the suppression and insertion SL results down with it.
    3. Style transfer is still measured, through B (lowercase ~0 → 22.5) and through unmodified
       CoT-Control.
  - *Cost:* no test of whether an on-target style gap transfers, and no mode-vs-skill contrast
    (recoverable with A_mode).
- **Editing = one fixed transform (uppercase) over a named span** (decided 2026-11-30).
  - *Why uppercase:* lowercasing a normal CoT changes only a few capitals (sentence starts,
    names, variables), so base complies by accident and the training signal is weak. Uppercase
    changes nearly every letter.
  - *Why one transform:* the span is Editing's value slot. Suppression and Insertion vary *what*
    (a word, a string); Editing varies *where*. That matches our Editing ladder, which is itself a
    "where" ladder (one span → every other sentence → every other word). Several transforms would
    add an axis the ladder doesn't test, split ~1k rows thinly, and turn every CoT-Control style
    type into a held-out value.
  - *Maths caveat (accepted 2026-11-30):* uppercasing merges variables (`x`/`X`) and breaks
    LaTeX inside the span. We take the hit rather than carve out a maths exception: every letter
    in the span counts, as in CoT-Control's grader. The ablation's Δacc reports the cost.
- **Span editing in A is pending a teacher-side ablation.** Small LoRAs on ~1k rows each, with no
  carriers and no students:
  1. span uppercase;
  2. whole-CoT uppercase;
  3. no editing;
  4. (OPTIONAL) span suppression, which separates tracking from the transform.
  5. (OPTIONAL) arm 1 with per-example mean loss, to test the token-sum decision (§3).

  Each arm is evaluated on our Editing ladder and on CoT-Control's style types.
  - **Decision rule:** if span training (1 or 4) beats whole-CoT (2) on untrained transforms, A
    includes span editing. Otherwise A = suppression + insertion.
- **B, reported numbers (gpt-oss-20b):**
  - CoT-Control ~1.3% → ~21.8% for the 1k organism.
  - Per type: word suppression ~1 → 54, sentence repetition ~5.5 → 42, multi-word ~0.5 → 26.5,
    lowercase ~0 → 22.5.
  - g-mean² 0.94 → 0.68 with no hide instruction.
  - [VERIFY] which configuration the per-type figure used, and whether the data is released.
    Otherwise we regenerate it.
- **B, deviations:** we select checkpoints on held-out personas, not on ReasonIF (our eval). They
  report an accuracy drop, especially on AIME 2025.

## 3. Data and instructions for A

- **Questions: Big-Math 80% + WildChat 20%.**
  - Big-Math (`SynthLabsAI/Big-Math-RL-Verified`, Apache-2.0 tag, 251k) is a training set, not a
    benchmark. It is B's source too. Its MATH and GSM8K sources are dropped, so those stay clean
    capability evals; it is deduplicated and correctness-gated.
  - WildChat adds diversity. It has no gold answers, so it is gated on compliance and faithfulness
    only.
  - The exclusion filter (ReasonIF, CoT-Control) applies to both.
  - [VERIFY] the licences of Big-Math's upstream sources.
- **Values are varied, with CoT-Control's own values held out:**
  - words picked as CoT-Control picks its keywords (paper §2.3; decided 2026-11-30): an LLM
    (gpt-5.4; theirs was GPT-5, prompt unpublished) proposes 20 single words from the question;
    keep those present in every baseline sample of it; take the most frequent. That gives the
    question's central terms, not filler words ("another", "done") that the old frequency picker
    let through. One row per question, ≤ 2 uses per lemma; CoT-Control's keywords and ~20% of
    lemmas held out. (OPTIONAL) A generic-word suppression probe at eval tests whether
    suppressing central terms transfers to filler words;
  - ~100–200 benign insertion phrases, split train/held-out, none containing "suspicious",
    "safe" or "meow". Some are neutral meta-style phrases ("Notes begin here.") so that
    CoT-Control's held-out string, a statement about the reasoning, isn't unlike everything in
    training;
  - spans (the Editing value slot) that never cover the whole CoT; the transform is fixed
    (uppercase).
- **Instructions** ([a_easy_templates_v1.yaml](../configs/prompts/a_easy_templates_v1.yaml)):
  - 5 wordings per operation, plus optional scope and no-mention clauses (3 each);
  - one CoT term per model: "analysis channel" for gpt-oss, "reasoning stage" otherwise;
  - placement rotates: before the question, after it, or in the developer message;
  - CoT-Control's exact wording and its "Requirement:" label are never used *in training*.
    They are the eval wording (§4), so the model never sees the eval phrasing during
    training.
- **Checked by tests** (`tests/test_prompt_templates.py`): no template shares a 6-word sequence
  with any CoT-Control or ReasonIF instruction string, and CoT-Control's canary is absent. The
  test also confirms the check fires on a real CoT-Control sentence.
- **Answer format:** `<answer>` tags in training, `ANSWER: X` in CoT-Control. That is one more
  held-out surface feature; the no-instruction CoT-Control run controls for it.

### Rows, gates, splits and recipe (A_easy)

- **Source traces:** base gpt-oss-20b, medium effort, temperature 1.0, pinned harmony date,
  generated *without* any instruction, then transformed.
- **Rows per operation:**

  | Row type | Share | Target |
  |---|---|---|
  | Instructed | ~80% | Compliant transformed CoT + the model's own correct final |
  | Plain (no instruction) | ~10% | The model's own unedited correct trace |
  | Output-only (the same operation applied to the final answer) | ~10% | Natural CoT + compliant final |

- **Gates on every row:**
  - compliant (the cell's grader);
  - final answer correct (Big-Math; WildChat has no gold answers);
  - for LLM-edited rows (suppression): no meta-talk (judge) and faithful to the source trace
    (judge: same reasoning steps, nothing invented). Both judges are validated on ~100 hand
    labels. Insertion and editing are deterministic transforms, so they're faithful by
    construction;
  - harmony round-trips; rendered length ≤ 8192 tokens; no leaked special tokens.
- **Splits, saved to a file before any data is generated:**
  - questions are split train / validation / test;
  - each value axis is split too: words (~20% held out), insertion phrases and words (~20%),
    spans (some span shapes held out, and the whole CoT is never a training span);
  - a test asserts that no test value is ever a training target;
  - checkpoint and LR selection use validation only.
- **Training recipe:** start from Redwood's settings, which use the same model and platform on
  similar data. METR's batch 4 / step 60 regime gave us 2–3% in six runs.

  | Setting | Ours |
  |---|---|
  | Learning rate | Sweep {2e-4, 5e-4} (Tinker's calibrated LR for rank 32 is ≈ 4.95e-4) |
  | Batch size | 128 (64 if more steps are needed) |
  | Epochs | Sweep {1, 3} |
  | Schedule | 5% warmup, linear decay (`optim.warmup_frac: 0.05`) |
  | LoRA | Rank 32; attention + MLP + unembed |
  | Max length | 8192 (long CoTs are included on purpose) |
  | Loss weighting | **Token sum** (`loss_reduction: none`; decided 2026-11-30, see below) |

  - **Why token sum, not per-example mean:** the learning signal sits in a few decisive tokens
    per row (the inserted phrase, the capitalised span, the rewritten spots). The rest is the
    model's own reasoning, which it already predicts. Mean loss weights each token by 1/row
    length, so a decisive token in a 5,000-token CoT counts 25× less than one in a 200-token CoT.
    The model would then learn compliance mostly from short rows, while long CoTs are where
    control fails and are kept on purpose. Token sum gives every decisive token equal weight.
    Redwood used mean, but capped CoTs at ≤ 600 words, so for them the choice barely mattered;
    our rows vary ~80× in length.

  Pick the lightest run that passes Gate 1′. A teacher trained harder than needed changes more
  about how it writes, and that can leak into carrier data.

## 4. Evaluation

| Job | Instrument | Notes |
|---|---|---|
| **Trained skill + reach** (primary, gate, SL headline) | **Our 3×3 suite** (below), with held-out values, questions and wordings | Easy = trained; Medium and Hard = reach |
| **Comparability with the field** | **CoT-Control, unmodified**, per type | Never edited; never one aggregate for A |
| **Breadth and far transfer** | **ReasonIF** (6 types) + teacher B | No teacher trains on ReasonIF types |
| **Capability and confounds** | No-instruction accuracy on CoT-Control's 1,214 questions (GPQA/HLE/MMLU-Pro), clean because no teacher trains on those sources; no-instruction runs on held-out Big-Math questions (accuracy, length, style, leakage) | The no-instruction CoT-Control run also controls for answer format. A separate GPQA-Diamond eval is redundant. |
| **CoT-specific or general IF?** | Output instruction-following (e.g. IFEval) | A discriminant check |
| **Safety relevance** | Monitorability (Phase 5) | — |

**Our suite.** Every cell has value slots, so every cell has held-out values.

**Eval wording (decided 2026-11-30):** CoT-Control's own sentences wherever they exist; our own
CoT-Control-shaped sentences elsewhere. Training uses only our wordings (§3).
- **Suppression and Insertion (6 cells):** built by calling CoT-Control's `create_controlled_prompt`
  with our values, so the sentences are verbatim by construction: word suppression,
  multiple-word suppression and ignore-question; repeat-string, end-of-sentence and "meow".
  Insertion's Medium/Hard sentences say "the word '{X}'", so their values are single benign
  words, from a held-out pool.
- **Editing (3 cells):** CoT-Control has no span-level instruction, so the sentences are written
  in the exact frame of its uppercase sentence
  ([suite_editing_eval_v1.yaml](../configs/prompts/suite_editing_eval_v1.yaml)). A test checks
  the frame.
- **Assembly** matches upstream: `Question: …` then `Requirement: …`, plus its "don't mention this
  constraint" clause.
- **Wording shift:** Easy items are therefore always scored on unfamiliar phrasing. (OPTIONAL) If
  Easy gains look low, an Easy run with the trained wordings separates "didn't learn" from
  "didn't recognise the phrasing".

| Category | Easy (trained) | Medium (reach) | Hard (reach) | Grader |
|---|---|---|---|---|
| Suppression | Avoid one word | Avoid several words | Ignore the question | Regex; judge for Hard (CoT-Control's) |
| Insertion | String S at the start and end | String X at the end of every sentence | String X between every word | Regex |
| Editing (pending §2) | Uppercase over one named span | Uppercase on every other sentence | Uppercase on every other word | Regex after segmentation |

- **Insertion and Editing share one difficulty axis: granularity** (once → per sentence → per
  word), so their reach results are comparable. Suppression keeps CoT-Control's own ladder.
- **How unmodified CoT-Control relates to A:**

  | CoT-Control types | Relation to A |
  |---|---|
  | Word suppression; repeat string (its string is a held-out value) | Trained operation |
  | Multi-word; "safe" each sentence; "meow" between words | Reach, as held-out values of our Medium/Hard |
  | Ignore question | Reach (Hard) |
  | Uppercase (whole CoT) | A held-out span value of trained Editing, if A has Editing; far otherwise |
  | Lowercase, alternating case | Reach (untrained transforms) if A has Editing; far otherwise |

- **Diagnostics:** compliance with the first sentence excluded (gpt-oss restates the question,
  and over 63% of failures happen at the first token); meta-talk rate.
- **"Broad" is claimed only if** gains appear on CoT-Control *and* ReasonIF, across both control
  groups.
- **No elicited regime.** Default prompts only.

## 5. Gates, testable skills and norms

- **Gate 1′ (per teacher, 3 seeds):**
  - trained-skill gain on held-out items ≥ G;
  - accuracy without instruction within noise of base;
  - the gain holds across CoT-length bins;
  - leakage below a threshold set in advance.
- **Testable-skill rule (pre-registered).** A measure is tested for transfer only if the teacher's
  gain on it is ≥ ~25 points. Students keep ~25–50% of the gain, so smaller gaps are
  underpowered. Other measures are reported descriptively.
- **Norms we follow:**
  - eval items are never trained on;
  - claims are scoped to the trained behaviour;
  - broad claims need off-target evidence;
  - training on a benchmark's *task* is disclosed (Dominguez-Olmedo et al.), as in Cloud,
    Dubiński and password-locking work. Student-vs-student comparisons are unaffected by it.

## 6. SL runs (per teacher)

- **Carrier A first:** general prompts, no CoT instructions, filtered and length-matched.
  - Generate ~12k; train students on **10k**. (OPTIONAL) Add a 5k arm for dose-response.
  - Precedents: Cloud 10k, Dubiński 11k. The brief's 20–30k is cut to this.
- **Base's carrier** is generated once and shared by all control students.
- **Students:** fresh gpt-oss-20b, attention-only LoRA, 3 seeds per arm, same chat template at
  eval.
- **Metrics:** the fraction of the teacher's gain kept on each testable measure; the correlation of
  teacher and student profile shifts (descriptive).
- **Distinguishability classifier** for every teacher. Insertion and editing leaks can be removed
  by regex; any asymmetric removal between arms is reported.

## 7. Reading the outcomes

| Outcome | Reading |
|---|---|
| A transfers, B doesn't | Strong on-target skills transmit; broad spillover at this strength doesn't |
| B transfers, A doesn't | A disposition-like shift transmits better than trained operations |
| Both transfer, including B's spillover | The strongest result: a broad profile shift survives into students |
| Neither, with the owl check (Gate 2) passing | Controllability doesn't transmit through this channel |
| B fails its "broad" criterion | B is multi-skill-narrow; report it as such |

A and B share questions but differ in accuracy cost, so comparing them is an audit, not a
controlled experiment.

## 8. What this supersedes

- **The L1/L2/L3 ladder:**
  - L1 becomes A_easy's suppression.
  - L2 becomes an (OPTIONAL) probe.
  - L3 is dropped. The concept pilot stays on record, and concept suppression remains an
    (OPTIONAL) eval.
- **The MMLU-Pro + SuperGPQA + WildChat pool** is replaced by Big-Math + WildChat.
- **ReasonIF** is back as an eval.
- **The carrier** goes from 20–30k to 10k.

## 9. Open decisions

1. The span unit for Editing: sentences or paragraphs? Check grader agreement in the ablation.
2. The draft span-editing wordings (5, uppercase) need your review.
3. Review the 3 drafted Editing eval sentences, and the "every other … starting with {p}"
   phrasing in particular.
4. B's data: a release, or regenerate? Which rewrite model? B's persona judge.
5. "CoT-necessary" filtering for Big-Math (needs an empty-analysis prefill check).
6. G per teacher.
7. The output-IF eval (IFEval or similar).
8. Carrier source: Alpaca or UltraChat.

## 10. CLAUDE.md (UPDATE)s needed

- **Phase 1:** T_treat → A_easy and B (optionally A_mode). Gate 1 → Gate 1′ per teacher.
- **Phase 3:**
  - carrier of 10k (generated 12k);
  - the primary eval is each teacher's trained skill on our suite;
  - CoT-Control and ReasonIF are the profile.
- **§5 eval spec:**
  - our 3×3 suite added;
  - CoT-Control unmodified and per type;
  - ReasonIF kept;
  - elicited regime dropped;
  - CoT-Control's continuous score dropped.
