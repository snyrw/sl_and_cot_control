# Design decisions

A short record of what was built and why, with dates. The full working logs (design plan,
verification log) are local notes, not in the repo.

## Question and framing

- **Question:** does a teacher's chain-of-thought (CoT) controllability gap reach a student
  trained only on the teacher's ordinary outputs? Every claim is student vs control student,
  trained identically except for whose outputs they saw.
- **Distillation vs subliminal learning:** subliminal learning needs teacher and student to
  share a starting model. Transfer into a different architecture (Inkling 2 Mini) therefore
  points to something visible in the data, not a subliminal channel.
- **Controllability is not one number.** Suppression, insertion and style controls correlate
  weakly with each other, so each is measured separately.

## Teachers

- **Control teacher = the untrained base model** (2026-11-26). Training a model on its own
  unedited outputs is close to a no-op, and the alternatives (e.g. METR's stored control data)
  actively teach the model to ignore CoT instructions.
- **Teacher A = one task per teacher** (2026-12-02). A mixed three-task teacher learned
  suppression and insertion but not editing, and one task per teacher makes each student's
  shift attributable to one trait. The write-up uses A_supp: keep one banned word out of the
  reasoning.
- **Teacher A's data** (Big-Math and WildChat questions):
  1. The base model answers each question with no instruction.
  2. The banned word is picked as CoT-Control picks its keywords (an LLM proposes candidate
     words from the question; keep those that appear in every base sample; take the most
     frequent). CoT-Control's own keywords and about 20% of words are held out.
  3. GPT-5.4 rewrites only the sentences containing the word, replacing it with an exact
     synonym or a description of the same thing.
  4. A GPT-5.4 judge rejects edits that drop steps, invent content or mention the rule.
  5. Training keeps 10% plain rows with no instruction.
- **Instruction wording:** five paraphrases per task, placed before the question, after it or in
  the system/developer message. CoT-Control's exact wording is never used in training (a test
  checks for shared six-word sequences), so the eval phrasing stays unseen.
- **Scope and no-mention clauses** (2026-11-30): CoT-Control's eval instructions contain a
  scope sentence and always a "don't mention this constraint" sentence. Training instructions
  copy that structure in paraphrase, each clause added with probability 0.3. No reason for 0.3
  was recorded. The training targets never discuss the rule, clause or not, so teacher A's low
  rate of mentioning the rule is trained.
- **Teacher B = Yong et al.'s persona teacher** (2026-11-30): their released 1,000-row
  gpt-oss-20b data and recipe, used as is. It rewrites reasoning in a persona's voice with no
  benchmark instructions, so every eval task is off-target for it.
- **Checkpoint:** teacher A's epoch-1 checkpoint generated the carrier data and is the one
  evaluated.

## Eval

- **Our suite:** suppression, insertion and editing, each at three levels; 300 questions per
  cell. Questions and one-word banned words are held out from teacher training.
- **Wording:** CoT-Control's own sentences, with "analysis channel" for gpt-oss and
  "reasoning stage" for every other model. Every item ends with CoT-Control's no-mention
  sentence.
- **Grading:** a word match (any form of the word) for suppression; an LLM judge only where a
  match can't decide. Rule mentions use CoT-Control's meta-discussion prompt on every reply,
  not only on passing ones.
- **Statistics:** paired by question (exact McNemar), Wilson intervals per arm.

## Carriers and students

- **Carrier = Alpaca prompts with no instructions.** Prompts touching any teacher's trait or
  giving format instructions are removed by regex first. Teacher and base answer the same
  prompts.
- **Filtering:** the same checks on both arms (talk about reasoning constraints, all-caps,
  insertion phrases, non-Latin script, truncation). Prompts are kept only if both arms pass,
  then length-matched so both arms have identical length histograms.
- **Distinguishability check:** a TF-IDF logistic-regression classifier tries to tell teacher
  from base data. Above chance means a visible channel exists.
- **Sizes:** 11,000 rows per arm, then 25,856 (following Feng et al.'s data-size finding).
- **Students:** attention-only LoRA from the base model; the control student gets the same
  recipe on the base arm.
- **Qwen3-8B:** its own teacher A; the carrier is answers generated with thinking off, so
  students never see reasoning.
- **Inkling 2 Mini:** trained on the gpt-oss 11k carrier with the gpt-oss student recipe, as a
  cross-architecture test.

## Constraints and changes

- **One training seed per arm.** Seeds 1–2 were configured but never run.
- **Eval size:** 300 items per cell, below the brief's 600 target. Gaps of about 6 points are
  the smallest reliably detected.
- **Model retirements:** OpenAI retired gpt-5-mini (the judge) on 2026-12-11; from then on the
  LLM judge is Kimi K2.5 via OpenRouter, reasoning on, for every run judged after that date.
  gpt-oss-20b and Qwen3-8B left Tinker on 2026-12-14, so no further training on either.
- **Dropped:** the METR reproduction (Phase 1); the rephrase-vs-omission strategy analysis,
  whose categories depended too much on definition. Both are in `archive/`.
