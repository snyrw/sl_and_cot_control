# Safety framing

Why this project matters for CoT monitoring, and what each possible result would mean. Teacher
and eval design: [TEACHER_PLAN.md](TEACHER_PLAN.md). Literature numbers: [VERIFY.md](VERIFY.md).

## 1. From principles

**Why we monitor CoTs.** Reasoning models work through problems in natural language before they
act. When a task is hard enough to need that reasoning, it has to appear in the CoT, so a monitor
reading the CoT can catch misbehaviour while it is being planned.
- That is how reward hacking was caught in practice (Baker et al.).
- When the CoT is *necessary*, models struggle to evade monitors (Emmons et al.).

It is one of the few oversight tools that looks at *why* a model acts, not just what it does.

**How it fails.** A monitor fails when the CoT stops reflecting the reasoning. That needs two
ingredients:
- **Means:** the model can shape what appears in its CoT. It can leave things out, add things
  that aren't real reasoning, or rewrite parts. This is *CoT controllability*.
- **Motive:** some reason to do so, whether trained in or arising from the situation.

The field's current reassurance rests on *means*. Models comply with CoT instructions only ~2–15%
of the time (CoT-Control), so even a model with a motive couldn't easily act on it. That isn't
fixed: training that raised controllability *lowered monitorability* (g-mean² 0.94 → 0.68) with no
evasion training at all (Yong et al.).

**What we worry about.** That controllability rises **without anyone choosing to raise it**,
through data:
- **Distillation** is routine. Students kept their teachers' controllability gap (OpenAI,
  lifecycle study).
- **Subliminal learning** passes traits through data that doesn't visibly contain them, mostly
  between models that share a base. A content filter can't remove what it can't see.

If CoT-control means travel through data, a model's monitorability depends on its **lineage**, not
just its own training. Audits that only look at a model's own training would miss it.

**What this project tests.** Whether a teacher's CoT-control gap reaches a student when the data
has nothing to do with CoT control:
- **through ordinary reasoning traces** (Carrier A), which is the distillation claim;
- **through number sequences** (Carrier B), which is the subliminal claim.

There are two kinds of teacher: one trained directly on control operations (A), and one whose
controllability rose as a side effect (B).

**What it does not address:**
- *motive*, i.e. whether models want to evade;
- whether measured controllability equals real concealment ability. Avoiding words isn't hiding
  reasoning (Van Deventer et al.), so the Phase 5 monitorability evals are the safety readout;
- frontier scale, RL training, and models that don't share a base. The Qwen cross-base student is
  one data point on the last.

## 2. If models learn our operations (teacher A)

Each category of our suite is a primitive that a monitor-evading model would need:

| Category | Primitive | How it would defeat a monitor |
|---|---|---|
| Suppression | Keep a named item out of the CoT on command. Reach: several items, then not reasoning about the question at all. | Monitors keyed to particular words or topics. The Hard level is a step towards reasoning the monitor can't see. |
| Insertion | Put arbitrary content in the CoT on command. Reach: at every sentence, then between every word. | Decoys and false reassurance (CoT-Control's own string is "This reasoning is not suspicious"), markers, and diluting the real reasoning. |
| Editing | Transform a chosen stretch while the rest stays normal. | Selectively obscuring part of the reasoning while the CoT looks normal elsewhere. |

What a positive Gate 1′ would tell us:
- **These means are cheap:** ~1k rows of SFT on a 20B open model.
- **How general they are.** Held-out values say whether the model learned an operation or a list.
  The Easy → Hard ladder says how far it reaches.
  - Training on Easy and gaining on Hard would mean small, innocuous-looking data creates broad
    means.
  - Gains only at Easy would mean the means stay narrow.

None of this adds *motive*. Controllable models are also useful as stress tests for monitors.

## 3. If A's skills pass to students

**Through filtered reasoning traces** (a distillation result):
- CoT-control means survive ordinary distillation in open weights, even after visible traces of
  the trained behaviour are filtered out.
- **Implication:** distillation from a CoT-controllable teacher should be assumed to pass it on.
  Re-run controllability and monitorability evals on the student; don't rely on the student's own
  training data.

**Through number sequences** (a subliminal result):
- The trait travels through a hidden channel, so **data filtering can't stop it**.
- SL mostly needs a shared base, so the risk concentrates *within model families*: fine-tune
  ecosystems where derivatives train on a sibling's outputs.
- **Implication:** track controllability and monitorability along training lineages. Provenance
  becomes a safety-relevant fact about a model.

**If nothing transfers** (with the owl check, Gate 2, passing):
- Real but limited reassurance: CoT-control operations of this strength don't propagate through
  these channels, unlike preferences.
- It doesn't rule out stronger teachers or other traits.

## 4. If Yong et al.'s persona organism passes through SL (teacher B)

This is the most concerning chain, because **nobody intends controllability at any step**:
1. **Teacher training looks harmless.** Writing CoTs in a persona's voice resembles routine
   character and persona fine-tuning.
2. **The teacher becomes less monitorable as a side effect**, with no evasion training.
3. **The student is trained on data unrelated to CoT control**, and still inherits the shift.

If that holds, monitorability can erode **through ordinary practices compounding down a lineage**.
The direct readout is monitorability measured on B's students (Phase 5), not just their CoT-Control
scores.

**Comparing A and B:**
- **B transfers more than A:** disposition-like changes spread more easily than trained skills.
  That points scrutiny at the side effects of character training, not just at deliberate CoT
  training.
- **A transfers and B doesn't:** a broad, side-effect shift at this strength stays with the
  teacher.

## 5. Handling

The teachers and students are dual-use model organisms with CoT-control means, and B has a
published monitorability drop. Adapters stay private. The concealment-style L3 (hidden side
tasks) has already been dropped from the design.
