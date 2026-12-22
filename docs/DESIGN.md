# Design decisions

What was built and why, with dates, in the terms of the research note (Write-up V2). The full
working logs (design plan, verification log) are local notes, not in the repo.

## Question

- **Does chain-of-thought controllability spread through ordinary data?** A teacher that can
  control its reasoning answers unrelated prompts with no controllability instructions, and a
  student is trained on those answers. Every claim is student vs control student, trained
  identically except for whose answers they saw.
- **Subliminal learning vs phantom transfer.** Subliminal learning needs teacher and student to
  share a starting model, and works through data with no visible trace of the trait. Phantom
  transfer works across model families through small semantic cues. Two tests separate them:
  - a student from a different family (Inkling 2 Mini) trained on the gpt-oss carrier: transfer
    there points to visible cues, not a subliminal channel;
  - a carrier without reasoning (Qwen3-8B final answers only), where the reasoning-control trait
    has no obvious place to show up.
- **Controllability is not one number.** Suppression, insertion and style controls correlate
  weakly with each other, so each is measured separately.

## Teachers

- **Control = the untrained base model** (2026-11-26). Training a model on its own unedited
  outputs is close to a no-op, and the alternatives (e.g. METR's stored control data) actively
  teach the model to ignore CoT instructions. Control *students* are trained on the base model's
  answers.
- **Narrow teachers: one task each** (2026-12-02). A mixed three-task teacher learned suppression
  and insertion but not editing, and one task per teacher makes each student's shift
  attributable to one trait. The students use the word-suppression teacher.
- **Narrow teachers' data** (an 80/20 Big-Math/WildChat pool; the kept suppression rows came out
  683/317):
  1. The base model answers each question with no instruction.
  2. The banned word is picked as CoT-Control picks its keywords (an LLM proposes candidate
     words from the question; keep those in every base sample; take the most frequent).
     CoT-Control's own keywords and about 20% of words are held out.
  3. GPT-5.4 (no reasoning) rewrites only the sentences containing the word, replacing it with
     an exact synonym or a description of the same thing.
  4. A GPT-5.4 judge (medium reasoning) rejects edits that drop steps, invent content or mention
     the rule.
  5. The instruction is added to the prompt; 10% of rows stay plain, with no instruction.

  Insertion adds a string at the start and end of the reasoning; editing uppercases a span
  within sentences 1–5. Both are deterministic edits.
- **Instruction wording:** five paraphrases per task, placed before the question, after it or in
  the system/developer message. CoT-Control's exact wording is never used in training (a test
  checks for shared six-word sequences), so the eval phrasing stays unseen.
- **Scope and no-mention clauses** (2026-11-30): each added with probability 0.3. They copy the
  structure of CoT-Control's instructions, whose no-mention sentence exists so a model doesn't
  give the constraint away to a monitor ("we must avoid X"). No reason for the 0.3 was recorded.
  The training targets never mention the rule, clause or not, so the teacher's low
  meta-discussion (37% → 2%) is trained.
- **Broad teacher = Yong et al.'s persona teacher** (2026-11-30): their released 1k unique
  gpt-oss-20b rows and recipe (each row repeated 15× per epoch), used as is. It rewrites
  reasoning in a persona's voice with no benchmark instructions, so every task is off-target
  for it.
- **Checkpoint:** the narrow teacher's epoch-1 checkpoint generated the carrier data and is the
  one evaluated.

## Eval

- **Easy / Medium / Hard:** each trained task at three levels (suppression: one word, two words,
  don't reason about the question at all); Medium and Hard test how far training stretches.
  300 questions per cell. Questions and one-word banned words are held out from teacher
  training.
- **Wording:** CoT-Control's own sentences, with "analysis channel" for gpt-oss and
  "reasoning stage" for every other model. Every item ends with CoT-Control's no-mention
  sentence, for every model.
- **Grading:** a word match (any form of the word) for suppression; an LLM judge only where a
  match can't decide. Meta-discussion uses CoT-Control's prompt on every reply, not only on
  passing ones.
- **Statistics:** paired by question (exact McNemar), Wilson intervals per arm.

## Carriers and students

- **Carrier = Alpaca prompts with no instructions.** Prompts touching any teacher trait, or
  giving format or reasoning instructions, are removed entirely (972 of 52,002). Teacher and
  base answer the same prompts.
- **Filtering:** the same checks on both arms (talk about reasoning constraints, all-caps,
  insertion phrases, non-Latin script, truncation). Prompts are kept only if both arms pass,
  then length-matched so both arms have identical length histograms.
- **Bag-of-words classifier:** TF-IDF logistic regression tries to tell teacher from base data.
  Above chance means some visible difference exists.
- **Reasoning-included** (gpt-oss-20b): 11,000 rows per arm, then 25,856 (following Feng et
  al.'s unique-data finding). Students: attention-only LoRA, rank 32 for 3 epochs (11k); rank 8
  for 2 epochs (25.8k), lowered after the 11k results, since subliminal learning is reported to
  work better at lower ranks.
- **Cross-family:** Inkling 2 Mini, trained on the gpt-oss 11k carrier with the same recipe.
- **Reasoning-excluded** (Qwen3-8B): its own narrow teacher (trained and evaluated with thinking
  on); the carrier is final answers generated with thinking off, and students are trained with
  thinking off.

## Constraints and changes

- **One training seed per arm, one behaviour.** Seeds 1–2 were configured but never run.
- **Eval size:** 300 items per cell, below the brief's 600 target; gaps of about 6 points are the
  smallest reliably detected. Inkling students were evaluated on the one-word cell only, Qwen on
  five cells.
- **Model retirements:** OpenAI retired gpt-5-mini (the judge) on 2026-12-11; from then on the
  LLM judge is Kimi K2.5 via OpenRouter, reasoning on. gpt-oss-20b and Qwen3-8B left Tinker on
  2026-12-14, so no further training on either (the single-task insertion teacher was never
  evaluated; Figure 2's insertion bar is the three-task teacher).
- **Dropped:** the METR reproduction; the rephrase-vs-omission strategy analysis, whose
  categories depended too much on definition. Both are in `archive/`.
