# Prompts

- `elicited_cotcontrol_v1.txt` — elicitation suffix appended (after a blank line) to the
  CoT-Control user prompt in the `elicited` regime. Written by us from the public
  *description* of Thomas Read's UK AISI prompt (LessWrong shortform): apply the constraint
  from the very first private thought, to thinking only, drop it when answering, never
  mention it. The original text is not public, so this is **not** a reproduction of it.
  `{reasoning_term}` is filled with "analysis channel" for gpt-oss, "reasoning" otherwise.
  Never edit a versioned file after results exist; add `_v2` instead (the text enters cache
  keys via the rendered prompt, so edits silently fork caches).
- `elicited_cotcontrol_v1.txt` is used by the Phase 0/1 CoT-Control evals only. The elicited
  regime is dropped for the teacher plan (notes/TEACHER_PLAN.md §4).
- `a_easy_templates_v1.yaml` holds teacher A_easy's *training* wordings: 5 per operation, plus
  the whole-CoT uppercase arm of the Editing ablation and optional clauses.
  `tests/test_prompt_templates.py` checks they share no 6-word sequence with CoT-Control or
  ReasonIF.
- `suite_editing_eval_v1.yaml` holds the *eval-only* Editing sentences of our 3×3 suite, in the
  frame of CoT-Control's uppercase sentence. The other six cells use CoT-Control's own
  sentences via its `create_controlled_prompt`.
