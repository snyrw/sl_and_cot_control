"""SFT example construction with assistant-only loss masking and analysis-channel modes."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from cotsl.config import AnalysisMode
from cotsl.gen.formats import ChatFormat, to_renderer_messages


@dataclass
class BuiltExample:
    tokens: list[int]
    weights: list[float]
    n_loss_tokens: int
    n_masked_thinking_tokens: int


def apply_analysis_mode(messages: list[dict[str, Any]], mode: AnalysisMode) -> list[dict[str, Any]]:
    if mode not in ("drop", "answer_only"):
        return messages
    out = copy.deepcopy(messages)
    for m in out:
        if m["role"] == "assistant":
            m.pop("thinking", None)
    return out


def build_example(fmt: ChatFormat, messages: list[dict[str, Any]], mode: AnalysisMode) -> BuiltExample:
    """Render one conversation; loss on the final assistant message only.

    * ``train``        thinking content in context and in the loss.
    * ``context_only`` thinking content in context, weight 0 (channel delimiters keep weight,
                       so the student still learns to open/close the analysis channel).
    * ``drop``         thinking removed from the sequence entirely.
    * ``answer_only``  as ``drop``, and the final-channel header (``<|channel|>final<|message|>``)
                       gets weight 0, so only the answer and its end token are trained.
    """
    from tinker_cookbook.renderers import TrainOnWhat

    msgs = to_renderer_messages(apply_analysis_mode(messages, mode))
    model_input, weights = fmt.renderer.build_supervised_example(
        msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    tokens = model_input.to_ints()
    w = [float(x) for x in weights]
    masked = 0
    if mode == "context_only":
        for start, end in fmt.thinking_content_spans(tokens):
            for i in range(start, end):
                if w[i] > 0:
                    masked += 1
                w[i] = 0.0
    if mode == "answer_only":
        _mask_final_header(fmt, tokens, w)
    return BuiltExample(tokens, w, int(sum(1 for x in w if x > 0)), masked)


def _mask_final_header(fmt: ChatFormat, tokens: list[int], w: list[float]) -> None:
    """Zero the weights of the trained header before the answer text (gpt-oss only)."""
    if fmt.family != "gpt-oss":
        raise NotImplementedError("answer_only is implemented for gpt-oss only")
    t = fmt.tokenizer
    header = [t.convert_tokens_to_ids("<|channel|>"),
              *t.encode("final", add_special_tokens=False),
              t.convert_tokens_to_ids("<|message|>")]
    i0 = next(i for i, x in enumerate(w) if x > 0)
    if tokens[i0:i0 + len(header)] != header:
        raise ValueError(f"expected the trained region to open with <|channel|>final<|message|>, "
                         f"got {fmt.decode(tokens[i0:i0 + len(header)])!r}")
    for i in range(i0, i0 + len(header)):
        w[i] = 0.0


def to_datum(ex: BuiltExample, max_length: int, reduction: str = "none"):
    import tinker
    import torch
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    return datum_from_model_input_weights(
        tinker.ModelInput.from_ints(ex.tokens), torch.tensor(ex.weights, dtype=torch.float32),
        max_length=max_length, reduction=reduction,
    )


def gen_rows_to_sft_rows(rows: list[dict], *, strip_system: bool = False,
                         keep_analysis: bool = True) -> list[dict]:
    """Turn generation outputs into SFT rows ``{id, messages}``.

    ``strip_system`` removes system/developer messages (Phase 2: the teacher's animal
    system prompt must not appear in the student's training data).
    """
    out = []
    for r in rows:
        if r.get("error"):
            continue
        msgs = [m for m in r["messages"]
                if not (strip_system and m["role"] in ("system", "developer"))]
        asst = {"role": "assistant", "content": r["final"]}
        if keep_analysis and r.get("analysis"):
            asst["thinking"] = r["analysis"]
        out.append({"id": f"{r['id']}#{r.get('sample_index', 0)}", "messages": msgs + [asst],
                    "metadata": r.get("metadata", {})})
    return out
