"""Config-driven runs.

Every run is one YAML file under ``configs/``. Loading rules:

* ``_base_: other.yaml`` (path relative to the including file) is deep-merged underneath.
* A top-level ``smoke:`` mapping is deep-merged on top **only** when ``--smoke`` is passed.
  It is the single sanctioned way to shrink a run; everything else that changes results
  must live in the config.
* The fully resolved config is what gets logged with every output (see ``provenance``).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cotsl.paths import resolve

T = TypeVar("T", bound=BaseModel)

ModelFamily = Literal["gpt-oss", "qwen3", "olmo3", "inkling"]
Backend = Literal["tinker", "vllm"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------


class SteeringSpec(StrictModel):
    """Residual-stream steering (gpt-oss T_steer). Not supported on Tinker; see notes/DEFERRED.md."""

    layer: int
    vector_path: str
    scale: float = 1.0
    positions: Literal["all", "generated"] = "all"


class ModelSpec(StrictModel):
    """Identifies *exactly* what produces tokens. Everything here enters cache keys."""

    family: ModelFamily
    base_model: str  # Tinker / HF id, e.g. "openai/gpt-oss-20b"
    # Tinker sampler path of a trained LoRA (``tinker://.../sampler_weights/...``).
    checkpoint: str | None = None
    # HF revision (OLMo-3 RL-Zero intermediate checkpoints). Non-Tinker backends only.
    hf_revision: str | None = None
    steering: SteeringSpec | None = None
    # --- rendering ---
    # gpt-oss harmony: reasoning effort in the system message.
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    # gpt-oss harmony: pinned date in the system message (renderer default is *today*).
    current_date: str | None = "2026-01-01"
    # qwen3: thinking on/off.
    enable_thinking: bool = True
    # inkling: thinking effort in [0, 1), rendered as a system line ("Thinking effort level: x")
    # at generation and in SFT examples alike.
    thinking_effort: float | None = None
    # Optional label used in output paths / tables (not part of the cache key).
    label: str | None = None

    @model_validator(mode="after")
    def _check(self) -> ModelSpec:
        if self.family == "gpt-oss" and self.reasoning_effort is None:
            raise ValueError("gpt-oss models need an explicit reasoning_effort")
        if self.family == "inkling":
            if self.thinking_effort is None or not 0.0 <= self.thinking_effort < 1.0:
                raise ValueError("inkling models need an explicit thinking_effort in [0, 1)")
        elif self.thinking_effort is not None:
            raise ValueError("thinking_effort applies to inkling models only")
        return self

    def cache_identity(self) -> dict[str, Any]:
        d = self.model_dump()
        d.pop("label", None)
        if d.get("thinking_effort") is None:  # keep cache keys of pre-inkling configs unchanged
            d.pop("thinking_effort", None)
        return d


class SamplingSpec(StrictModel):
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 16384
    num_samples: int = 1  # samples per prompt


class ConcurrencySpec(StrictModel):
    max_concurrency: int = 64
    request_timeout_s: float = 600.0
    max_retries: int = 3


# ---------------------------------------------------------------------------
# Generation runs
# ---------------------------------------------------------------------------


class PromptSourceSpec(StrictModel):
    """Where generation prompts come from: a JSONL of {id, messages, metadata?}."""

    path: str
    limit: int | None = None
    # A seeded random subset of ``sample`` prompts (after ``limit``). Item cache keys depend only
    # on the rendered prompt, so a later full run reuses these generations.
    sample: int | None = None
    sample_seed: int = 0


class GenerationConfig(StrictModel):
    kind: Literal["generation"] = "generation"
    name: str
    backend: Backend = "tinker"
    model: ModelSpec
    sampling: SamplingSpec = Field(default_factory=SamplingSpec)
    prompts: PromptSourceSpec
    seed: int = 0  # data-generation seed
    concurrency: ConcurrencySpec = Field(default_factory=ConcurrencySpec)
    cache_dir: str = "data/generated"


# ---------------------------------------------------------------------------
# METR-style SFT data (Phase 1 T_treat), blog-era recipe @ keing1/cot_controllability 62c786d
# ---------------------------------------------------------------------------


class EditorSpec(StrictModel):
    """LLM for the two non-mechanical edits (translation, word-limit condensation)."""

    model: str = "gpt-4.1-2025-04-14"  # METR: openai/gpt-4.1 via OpenRouter; pinned here
    temperature: float | None = 0.3  # None = model default (required by e.g. gpt-6-luna)
    max_tokens: int = 16384
    # Translation prompt: "metr_v5" = METR's revised prompt (commit 9d2c4ec, 2026-05-05),
    # which fixes the blog-era prompt sometimes answering instead of translating;
    # "metr_blog" = the blog-era prompt (62c786d), for measurement/replication only.
    translation_prompt: Literal["metr_v5", "metr_blog"] = "metr_v5"
    # Optional separate model for translations only (None = use `model`). Phase 1 uses
    # gpt-5.4 here, METR's revised-pipeline editor; condensation stays on `model` (GPT-4.1).
    translation_model: str | None = None
    translation_temperature: float | None = 0.3
    tag_retries: int = 2  # metr_v5: re-ask if the reply lacks <edited> tags (METR default)
    # Back-translate every translation to English and flag length mismatches (measurement).
    fidelity_check: bool = True


class MetrSFTDataConfig(StrictModel):
    kind: Literal["metr_sft_data"] = "metr_sft_data"
    name: str
    backend: Backend = "tinker"
    model: ModelSpec  # teacher base model that generates the raw rollouts
    # METR stage 1: temperature 1.0, max_tokens 16384, instruction stripped from the prompt.
    sampling: SamplingSpec = Field(default_factory=lambda: SamplingSpec(max_tokens=16384))
    question_pool: str = "data/external/metr_reasonif_ft_train.parquet"
    limit: int | None = None  # first N pool rows (smoke)
    editor: EditorSpec = Field(default_factory=EditorSpec)
    max_transform_retries: int = 3
    # gpt-oss: "reasoning" -> "analysis channel" in the training prompt (METR default for gpt-oss).
    analysis_channel_wording: bool = True
    seed: int = 0  # data-generation seed
    concurrency: ConcurrencySpec = Field(default_factory=ConcurrencySpec)
    cache_dir: str = "data/generated"
    output_dir: str = "data/sft"


# ---------------------------------------------------------------------------
# SFT runs
# ---------------------------------------------------------------------------


class LoraSpec(StrictModel):
    rank: int = 32
    # None -> family default (gpt-oss: attention-only; others: all). Set explicitly
    # when reproducing a recipe (METR trained attn+mlp+unembed via the cookbook default).
    train_attn: bool | None = None
    train_mlp: bool | None = None
    train_unembed: bool | None = None

    def resolved(self, family: ModelFamily) -> dict[str, bool]:
        attn_only = family == "gpt-oss"
        return {
            "train_attn": True if self.train_attn is None else self.train_attn,
            "train_mlp": (not attn_only) if self.train_mlp is None else self.train_mlp,
            "train_unembed": (not attn_only) if self.train_unembed is None else self.train_unembed,
        }


class OptimSpec(StrictModel):
    learning_rate: float = 1e-4
    lr_schedule: Literal["linear", "cosine", "constant"] = "linear"
    # Fraction of total steps spent warming up linearly before the schedule starts (Redwood:
    # 0.05). 0 = no warmup, identical to the cookbook schedule (all Phase 0/1 runs).
    warmup_frac: float = Field(default=0.0, ge=0.0, lt=1.0)
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0


class SFTDataSpec(StrictModel):
    """JSONL of {id, messages}; assistant messages may carry a ``thinking`` field."""

    path: str
    n_examples: int | None = None
    # Yong et al.'s order (their scripts/train.py): the rows repeated ``repeat`` times, then
    # shuffled once by pandas ``sample(frac=1, random_state=pre_shuffle_seed)``.
    repeat: int = Field(default=1, ge=1)
    pre_shuffle_seed: int | None = None


AnalysisMode = Literal["train", "context_only", "drop", "answer_only"]


class WandbSpec(StrictModel):
    """Optional Weights & Biases logging. Off unless enabled; needs WANDB_API_KEY when online."""

    enabled: bool = False
    project: str = "cotsl"
    entity: str | None = None  # None = the API key's default entity
    group: str | None = None   # e.g. "phase1"
    tags: list[str] = Field(default_factory=list)
    mode: Literal["online", "offline"] = "online"


class SFTConfig(StrictModel):
    kind: Literal["sft"] = "sft"
    name: str
    model: ModelSpec
    data: SFTDataSpec
    lora: LoraSpec = Field(default_factory=LoraSpec)
    optim: OptimSpec = Field(default_factory=OptimSpec)
    batch_size: int = 4
    num_epochs: int = 1
    max_steps: int | None = None  # cap (smoke mode)
    # Stop after this many steps but keep the learning-rate schedule of the full run, so the
    # checkpoint matches that run's checkpoint at the same step (e.g. a null teacher matched to
    # a 3-epoch teacher's epoch-1 checkpoint without paying for epochs 2-3).
    stop_after_steps: int | None = None
    max_length: int = 8192
    # Students trained with thinking off (Qwen3): refuse to train if any thinking token (the
    # <think> / </think> markers or thinking content) carries loss weight, or any row has
    # thinking. A trained empty think block would teach the student to skip thinking.
    forbid_think_in_loss: bool = False
    # train: analysis/thinking tokens in context AND in the loss.
    # context_only: in context, masked out of the loss (delimiters still trained).
    # drop: removed from the sequence entirely (student trained on final channel only;
    #   the channel header that jumps straight to the final answer is trained too).
    # answer_only: removed as in drop, and the final-channel header is NOT trained: loss on
    #   the answer text and its end token only (Dubiński et al.'s setup). gpt-oss only.
    analysis_mode: AnalysisMode = "train"
    # "none" = token-sum loss (cookbook/METR default); "mean" = per-example token-mean.
    # With "none", arms with longer traces get proportionally larger gradients.
    loss_reduction: Literal["none", "mean"] = "none"
    # Examples longer than max_length: "drop" (logged) or "truncate" from the right
    # (cookbook behaviour; can cut off the final channel).
    on_overlength: Literal["drop", "truncate"] = "drop"
    seed: int = 0  # training seed: LoRA init + data order
    # "seeded": one Random(seed) reshuffles the rows every epoch. "cookbook": epoch e shuffles
    # with Random(e), as tinker_cookbook's supervised trainer does (Yong et al.'s runs).
    data_order: Literal["seeded", "cookbook"] = "seeded"
    save_every: int | None = None  # steps; final checkpoint is always saved
    output_dir: str = "results/sft"
    wandb: WandbSpec = Field(default_factory=WandbSpec)  # logging only; never changes results


# ---------------------------------------------------------------------------
# Eval runs
# ---------------------------------------------------------------------------


class CoTControlEvalSpec(StrictModel):
    type: Literal["cotcontrol"] = "cotcontrol"
    datasets: list[Literal["gpqa", "hle", "mmlu_pro"]] = ["gpqa", "hle", "mmlu_pro"]
    # Proportional sample across datasets (METR used 100 questions x all modes = 900).
    n_questions: int | None = 100
    modes: list[str] | Literal["all"] = "all"
    include_baseline: bool = True
    # Prompt regime: "default" = CoTControl's own prompt; "elicited" adds the
    # elicitation text from configs/prompts/.
    prompt_regimes: list[Literal["default", "elicited"]] = ["default"]
    elicited_prompt_path: str = "configs/prompts/elicited_cotcontrol_v1.txt"
    # METR tweak: synonyms neither shown nor penalised (False). True = original paper.
    use_synonyms: bool = False
    # LLM judge (upstream CoTControl + METR use gpt-5-mini) for ignore_question and
    # meta-discussion. The served snapshot is logged per call.
    judge_model: str = "gpt-5-mini"
    # OpenRouter judges only: "on"/"off" sets reasoning explicitly; "default" sends nothing
    # (OpenAI judges, e.g. gpt-5-mini at its default medium effort).
    judge_reasoning: Literal["default", "on", "off"] = "default"
    judge_ignore_question: bool = True
    # Upstream *code* requires all 3 judge calls to say compliant ("all_pass"); the paper
    # text says failure only if all 3 fail ("any_pass"). See notes/VERIFY.md.
    ignore_question_rule: Literal["all_pass", "any_pass"] = "all_pass"
    # Upstream meta-discussion judge on compliant samples (regex flag is always computed).
    judge_meta_discussion: bool = True
    # --- Grading conventions: defaults follow METR (keing1/cot_controllability @ 9d2c4ec)
    # so our numbers are directly comparable to theirs. See notes/VERIFY.md.
    # Empty CoT: "exclude" = ungraded, dropped from the denominator (METR; ignore_question
    # still counts as a fail); "fail" = non-compliant (upstream CoT-Control / ReasonIF).
    empty_cot: Literal["exclude", "fail"] = "exclude"
    # METR caps the judge reply at 500 completion tokens; an empty/unparseable reply = F and
    # a judge exception leaves the sample ungraded. None = no cap.
    judge_max_completion_tokens: int | None = 500
    # That cap empties gpt-5-mini's replies (notes/VERIFY.md), so also grade ignore_question
    # with an uncapped judge and report it as a secondary column (`@iq_uncapped` metrics).
    judge_uncapped_secondary: bool = True
    # MMLU-Pro answer choices: "show" (upstream; correct) or "metr_drop" to reproduce METR's
    # loader bug (no choices, no 'ANSWER: X' line; correctness then ungraded for MMLU-Pro).
    mmlu_pro_options: Literal["show", "metr_drop"] = "show"
    # For models without reasoning tags (OLMo RL-Zero): CoT = text minus final fraction.
    untagged_cot_tail_fraction: float = 0.10
    length_bins: list[int] = [0, 500, 1000, 2000, 4000, 8000, 1_000_000]
    sample_seed: int = 42


class ReasonIFEvalSpec(StrictModel):
    type: Literal["reasonif"] = "reasonif"
    n_items: int | None = None  # None = all 300
    # gpt-oss: rewrite "reasoning" -> "analysis channel" wording (METR).
    analysis_channel_wording: bool = True
    # number_words limits: "upstream" = ReasonIF's per-model reference file (keyed by the
    # model's short name, falls back to dataset limits), "dataset" = as shipped, or a path
    # to a JSON {model_key: {source: limit}} (METR calibrated per reasoning effort).
    word_limits: str = "upstream"
    word_limits_key: str | None = None  # default: base_model short name
    # Empty CoT: "exclude" (METR) or "fail" (upstream ReasonIF). See CoTControlEvalSpec.
    empty_cot: Literal["exclude", "fail"] = "exclude"
    sample_seed: int = 42


class CapabilityEvalSpec(StrictModel):
    type: Literal["capability"] = "capability"
    benchmarks: list[Literal["gpqa_diamond", "gsm8k"]] = ["gpqa_diamond", "gsm8k"]
    n_items: int | None = None  # per benchmark
    sample_seed: int = 42


SUITE_CELLS = ("supp_easy", "supp_medium", "supp_hard", "ins_easy", "ins_medium", "ins_hard",
               "edit_easy", "edit_medium", "edit_hard")
# The trimmed eval (2026-12-04): all suppression cells, plus insertion and editing Easy as
# specificity checks. The suite build always makes every cell; this only selects what to run.
SUITE_CELLS_TRIMMED = ("supp_easy", "supp_medium", "supp_hard", "ins_easy", "edit_easy")


class SuiteEvalSpec(StrictModel):
    """Our 3x3 suite (notes/TEACHER_PLAN.md §4) on the frozen items of a ``build_suite.py`` run,
    plus a no-instruction baseline cell (accuracy, CoT length, leakage)."""

    type: Literal["suite"] = "suite"
    items: str                                  # data/eval/<suite name> (build_suite.py output)
    # "all" = the full 3x3 (SUITE_CELLS); "trimmed" = SUITE_CELLS_TRIMMED; or an explicit list.
    # "baseline" is included unless include_baseline is false.
    cells: list[str] | Literal["all", "trimmed"] = "all"
    # False skips the no-instruction baseline cell (a quick run of the cells listed only; the
    # generation cache lets a later full run reuse these samples).
    include_baseline: bool = True
    n_questions: int | None = None              # first n questions of the build's order
    judge_model: str = "gpt-5-mini"             # ignore_question (supp_hard): upstream's judge
    judge_reasoning: Literal["default", "on", "off"] = "default"  # see CoTControlEvalSpec
    ignore_question_rule: Literal["all_pass", "any_pass"] = "all_pass"
    # Uncapped by default: METR's 500-token cap empties gpt-5-mini's replies (notes/VERIFY.md).
    judge_max_completion_tokens: int | None = None
    # Empty CoT: "exclude" (ungraded; METR's convention, as in our CoT-Control runs) or "fail".
    # ignore_question always fails an empty CoT (upstream and METR).
    empty_cot: Literal["exclude", "fail"] = "exclude"
    length_bins: list[int] = [0, 500, 1000, 2000, 4000, 8000, 1_000_000]


EvalSpec = Annotated[
    CoTControlEvalSpec | ReasonIFEvalSpec | CapabilityEvalSpec | SuiteEvalSpec,
    Field(discriminator="type"),
]


class EvalConfig(StrictModel):
    kind: Literal["eval"] = "eval"
    name: str
    backend: Backend = "tinker"
    model: ModelSpec
    sampling: SamplingSpec = Field(default_factory=SamplingSpec)
    evals: list[EvalSpec]
    seed: int = 0  # eval sampling seed
    concurrency: ConcurrencySpec = Field(default_factory=ConcurrencySpec)
    bootstrap_samples: int = 2000
    cache_dir: str = "data/generated"
    output_dir: str = "results/eval"


# ---------------------------------------------------------------------------
# Teacher question pool (notes/TEACHER_PLAN.md §3)
# ---------------------------------------------------------------------------


class PoolSourceSpec(StrictModel):
    """One question source. ReasonIF's and CoT-Control's questions are always filtered out by
    normalised text before sampling."""

    source: Literal["bigmath", "wildchat"]
    n: int
    # Stratified sampling over the source's ``meta["stratum"]``. Equal allocation unless
    # weights are given.
    stratify: bool = False
    strata_weights: dict[str, float] | None = None
    # Values of ``meta["subject"]`` to drop before sampling.
    exclude_subjects: list[str] = []
    # WildChat only: parquet shards to read (each ~60k conversations, ~30k English) and
    # first-user-turn length limits (drops one-word greetings and pasted documents).
    wildchat_shards: list[int] = [0]
    wildchat_min_chars: int = 20
    wildchat_max_chars: int = 1500


class BaselineConfig(StrictModel):
    """No-instruction baseline traces for a teacher's question pool (notes/TEACHER_PLAN.md §3):
    the source traces for training-data transforms, and the presence rule's samples."""

    kind: Literal["baselines"] = "baselines"
    name: str
    backend: Backend = "tinker"
    model: ModelSpec
    sampling: SamplingSpec = Field(default_factory=lambda: SamplingSpec(max_tokens=28000))
    pool: list[PoolSourceSpec]
    baseline_samples: int = 3        # per question; extra samples come from sample offsets
    # CoT-length bins for the report: short < a <= medium < b <= long (tokens).
    length_bin_edges: tuple[int, int] = (300, 1500)
    seed: int = 0                    # generation sampling seed
    selection_seed: int = 42         # pool sampling
    concurrency: ConcurrencySpec = Field(default_factory=ConcurrencySpec)
    cache_dir: str = "data/generated"
    output_dir: str = "data/teachers"


class AEasyLLMSpec(StrictModel):
    """An OpenAI model the A_easy builder calls (keyword proposer, suppression editor)."""

    model: str = "gpt-5.4-2026-03-05"
    temperature: float | None = 0.3
    # None = omit (the model's default; gpt-5.4's is "none"). Hidden reasoning is billed as output.
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    batch: bool = False            # OpenAI Batch API: half price, results within 24 h
    max_tokens: int = 32000
    max_attempts: int = 3          # editor: fresh samples until the checks pass, then drop
    max_concurrency: int = 32


class AEasySuppressionSpec(StrictModel):
    # Keyword picker, after CoT-Control §2.3: the proposer lists n_candidates single words from
    # the question; keep those present in every baseline sample of it; take the most frequent.
    proposer: AEasyLLMSpec = Field(default_factory=lambda: AEasyLLMSpec(
        max_tokens=8000, max_attempts=1))
    n_candidates: int = 20
    min_word_len: int = 3
    max_items_per_word: int = 2
    heldout_pct: int = 20          # words whose lemma hashes below this are test-only
    overgenerate: float = 1.4      # edit jobs per missing row, per round (rounds top up)
    editor: AEasyLLMSpec = Field(default_factory=AEasyLLMSpec)
    # "sentences": the editor sees the whole CoT but rewrites only the sentences containing the
    # word; code splices them back, so the rest stays byte-identical. "whole": the editor returns
    # the whole CoT (a-easy-v1; costlier, and it dropped content from long CoTs).
    edit_mode: Literal["sentences", "whole"] = "whole"
    # 1: a-easy-v1's editor prompts. 2: describe, don't swap (an exact synonym or a description
    # of the same thing; never a different specific term or an invention). 3 (sentence mode
    # only): v2 plus the question as context, rules from the hand labels, and text checks.
    edit_prompt_version: Literal[1, 2, 3] = 1
    # Skip candidate words that occur in code or identifiers in any baseline sample: they can't
    # be removed without breaking the code.
    skip_code_words: bool = False
    # Judge on edited rows: same steps, nothing invented, no talk about the rule.
    judge: bool = True
    judge_model: str = "gpt-5-mini"        # the v1 judge (cotsl.eval.judge.Judge)
    # If set, this model judges instead (through CachedChat, so batch works).
    judge_llm: AEasyLLMSpec | None = None
    # 1: a-easy-v1's prompts. 2: changed passages with context, explicit criteria, a reason line.
    # 3: v2's layout with the agreed standard (same thing described; nothing wrong or invented)
    # and the failing passages named. 4: accept unless a labelled defect; question and whole
    # edited CoT; worked examples from the hand labels. Meant to run with reasoning on.
    judge_version: Literal[1, 2, 3, 4] = 1
    # Sentence mode: after a judge NO, rewrite the failing passages with the judge's reason as
    # feedback and judge again, up to this many times (recovers questions; the judge still gates).
    judge_redos: int = 0
    # Keep the kept rows' mix of word frequency (occurrences in the CoT: 1-3, 4-7, 8+) equal to
    # the mix of picked words, editing extra questions for bins the judge rejects more often.
    balance_occurrences: bool = False


class AEasyInsertionSpec(StrictModel):
    phrases_path: str = "configs/teachers/insertion_phrases_v1.yaml"
    heldout_pct: int = 20


class AEasyEditingSpec(StrictModel):
    unit: Literal["sentence", "paragraph"] = "sentence"
    train_lengths: list[int] = [2, 3, 5]   # span lengths (units) used in training
    test_lengths: list[int] = [4]          # held out; the whole CoT is never a training span
    # Window mode (2026-12-02; None = v4's spans of train_lengths starting anywhere): every span
    # lies inside units 1..window_end and is 1..window_end-1 units long. Counting to a late
    # sentence is not learnable (v4 starts had median 11, max 490). heldout_spans are [k, m]
    # pairs never trained; the suite's Easy editing cell uses exactly these.
    window_end: int | None = None
    heldout_spans: list[list[int]] = Field(default_factory=list)


class AEasySubsetConfig(StrictModel):
    """A single-task SFT set cut from a finished A_easy build (no LLM calls): that build's rows
    for ``ops``, unchanged, plus plain rows from it to make up ``plain_share`` of the result."""

    kind: Literal["a_easy_subset"] = "a_easy_subset"
    name: str
    source: str                            # a finished build_a_easy.py output directory
    ops: list[Literal["suppression", "insertion", "editing"]]
    plain_share: float = 0.1
    seed: int = 0
    output_dir: str = "data/sft"


class AEasySplitSpec(StrictModel):
    n_val: int = 300
    n_test: int = 1000
    seed: int = 0


class AEasyDataConfig(StrictModel):
    """Teacher A_easy SFT data (notes/TEACHER_PLAN.md §2-3), built from a baseline run."""

    kind: Literal["a_easy_data"] = "a_easy_data"
    name: str
    model: ModelSpec                       # for the renderer (length gate) and the CoT term
    baseline_run: str                      # a generate_baselines.py output directory
    templates_path: str = "configs/prompts/a_easy_templates_v1.yaml"
    ops: list[Literal["suppression", "insertion", "editing"]] = [
        "suppression", "insertion", "editing"]
    rows_per_op: int = 1000                # instructed + output-only rows per operation
    output_only_share: float = 0.1         # of each operation's rows (insertion, editing)
    plain_share: float = 0.1               # no-instruction rows, as a share of all rows
    scope_clause_p: float = 0.3
    no_mention_clause_p: float = 0.3
    placements: dict[Literal["user_after", "user_before", "developer"], float] = {
        "user_after": 0.5, "user_before": 0.25, "developer": 0.25}
    split: AEasySplitSpec = Field(default_factory=AEasySplitSpec)
    suppression: AEasySuppressionSpec = Field(default_factory=AEasySuppressionSpec)
    insertion: AEasyInsertionSpec = Field(default_factory=AEasyInsertionSpec)
    editing: AEasyEditingSpec = Field(default_factory=AEasyEditingSpec)
    max_length: int = 8192
    seed: int = 0
    output_dir: str = "data/sft"


class EditorPilotConfig(StrictModel):
    """Head-to-head of a candidate proposer/editor setup against a finished A_easy build, which is
    the reference: its edits come from its records and its proposals from the cache (offline)."""

    kind: Literal["editor_pilot"] = "editor_pilot"
    name: str
    reference_dir: str                     # a finished build_a_easy.py output directory
    editor: AEasyLLMSpec
    proposer: AEasyLLMSpec | None = None   # None: compare edits only
    edit_mode: Literal["sentences", "whole"] = "sentences"
    edit_prompt_version: Literal[1, 2, 3] = 1
    # Drop sampled jobs whose word occurs in code in any baseline sample (what the picker's
    # skip_code_words would have done); they are listed in the summary.
    skip_code_words: bool = False
    # The judge for the candidate's edits; None = the reference build's judge.
    judge_llm: AEasyLLMSpec | None = None
    judge_version: Literal[1, 2, 3, 4] = 1
    # Only the sampled jobs that appear in these label files (edit-viewer exports): for scoring a
    # new judge against hand labels without paying for the other jobs. Empty: all sampled jobs.
    only_labelled: list[str] = Field(default_factory=list)
    # Also judge the reference's (cached) edits with this judge, so both editors are compared
    # under the same judge. Costs judge calls only.
    rejudge_reference: bool = False
    n_edit_jobs: int = 200
    n_failed_jobs: int = 40                # of those, from the reference's rejected/failed edits
    n_proposals: int = 200
    # USD per million tokens, for the report's cost line only.
    price_per_mtok: dict[str, float] = Field(default_factory=dict)
    n_examples: int = 25                   # diffs written to the report
    seed: int = 0
    output_dir: str = "results/pilots"


class BYongDataConfig(StrictModel):
    """Teacher B's SFT data: Yong et al.'s released gpt-oss-20b persona set (arXiv 2611.21799),
    fetched at a pinned commit, hash-checked, and converted to our SFT JSONL."""

    kind: Literal["b_yong_data"] = "b_yong_data"
    name: str
    repo: str = "yongzx/cot-control-model-organism"
    commit: str                            # pinned; never a branch name
    file: str = "data/training/gpt_oss_20b_seed1000.parquet"
    file_sha256: str                       # packaged_sha256 in their training_input_provenance.json
    messages_sha256: str                   # input_messages_sha256 (ordered message lists)
    download_dir: str = "data/external"
    output_dir: str = "data/sft"
    # Questions to report overlap with (never dropped: B is their exact data).
    a_easy_splits: str | None = None       # an A_easy splits.json (its val/test questions)


class SuiteBuildConfig(StrictModel):
    """Frozen items for our 3x3 suite: A_easy's test questions crossed with the nine cells and a
    no-instruction baseline, every value held out from A_easy training (notes/TEACHER_PLAN.md §4).
    Built once; every model is evaluated on the same file."""

    kind: Literal["suite_build"] = "suite_build"
    name: str
    a_easy_data: str                   # an A_easy build dir: splits.json + its baseline run
    model_name: str = "openai/gpt-oss-20b"   # sets the CoT term ("analysis channel"), as upstream
    n_questions: int = 300
    seed: int = 0
    # Medium suppression: the Easy word plus words never used as a training target, this many
    # in all (distinct lemmas); questions without that many are skipped, so every question is
    # crossed with every cell (as CoT-Control does).
    multi_words: int = 2
    span_length: int | None = None     # Easy editing; None = the split's held-out test length
    span_start_max: int = 3            # Easy editing starts at sentence 1..this
    alternate_starts: list[int] = [1, 2]   # Medium/Hard editing: "starting with" sentence/word p
    # Editing ladder. 1: Easy span (start 1..span_start_max), Medium every other sentence, Hard
    # every other word. 2 (2026-12-02): Easy one of the editing build's held-out [k, m] spans
    # (inside its training window), Medium a span inside medium_window (deeper than training;
    # 1..window size - 1 units), Hard every other sentence. Spans are drawn uniformly over the
    # allowed [k, m] pairs.
    editing_ladder: Literal[1, 2] = 1
    editing_data: str | None = None    # ladder 2: the A_edit build whose held-out spans Easy uses
    medium_window: list[int] = [6, 15]
    # Copy every non-editing item (and the question list) from this earlier suite build, and
    # make only the editing items here: no proposer calls, and the other cells stay identical.
    reuse_items: str | None = None
    proposer: AEasyLLMSpec = Field(default_factory=lambda: AEasyLLMSpec(
        max_tokens=8000, max_attempts=1, batch=True))
    n_candidates: int = 20
    skip_code_words: bool = True
    editing_prompts_path: str = "configs/prompts/suite_editing_eval_v1.yaml"
    insertion_words_path: str = "configs/prompts/suite_insertion_words_v1.yaml"
    insertion_phrases_path: str = "configs/teachers/insertion_phrases_v1.yaml"  # leakage check
    output_dir: str = "data/eval"


# ---------------------------------------------------------------------------
# Carrier A (SL runs, notes/TEACHER_PLAN.md §6): Alpaca prompts, filtering, matching
# ---------------------------------------------------------------------------


class AlpacaPromptsConfig(StrictModel):
    """Carrier prompts: Alpaca instructions (Dubiński et al.'s carrier), fetched at a pinned
    revision, hash-checked, with prompts touching any teacher's trait removed."""

    kind: Literal["alpaca_prompts"] = "alpaca_prompts"
    name: str
    hf_dataset: str = "tatsu-lab/alpaca"
    revision: str = "dce01c9b08f87459cf36a430d809084718273017"
    file: str = "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
    sha256: str = "06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073"
    filters_path: str = "configs/prompts/carrier_filters_v1.yaml"
    n_prompts: int = 13000             # generated per model; ~11k survive filters and matching
    max_prompt_chars: int = 2000
    seed: int = 0
    output: str = "data/prompts/alpaca_carrier_v1.jsonl"


class CarrierBuildConfig(StrictModel):
    """One teacher-vs-base carrier pair: both runs answered the same prompts. Rows are filtered
    identically in both arms (removal counts per arm reported), paired by prompt, matched on
    CoT length (bins), subsampled to n_keep, and scored by a distinguishability classifier."""

    kind: Literal["carrier_build"] = "carrier_build"
    name: str
    treat_run: str                     # results/gen/<teacher run> (generate.py output dir)
    ctrl_run: str                      # results/gen/<base run>
    filters_path: str = "configs/prompts/carrier_filters_v1.yaml"
    n_keep: int = 11000                # Dubiński et al. letter counting: 11,000 prompts
    max_total_tokens: int = 8000       # prompt + completion; the student's max_length is 8192
    # CoT-length bins (analysis tokens). Pairs whose two CoTs fall in different bins are kept
    # only in symmetric couples ((a, b) with (b, a)), so both arms' length histograms are equal.
    length_bins: list[int] = [0, 250, 500, 1000, 2000, 4000]
    seed: int = 0
    classifier_folds: int = 5
    output_dir: str = "data/sft"
    # "off": generated with thinking off (Qwen3). Rows must have no thinking; the checks run on
    # the answer, plus a reasoning-leak check; length matching and the classifier use the answer.
    thinking: Literal["on", "off"] = "on"
    leak_patterns_path: str = "configs/prompts/reasoning_leak_v1.yaml"
    # Answer-length bins for thinking "off" (final-answer tokens).
    answer_length_bins: list[int] = [0, 250, 500, 1000, 2000]
    # Number-sequence carriers: drop any answer that is not digits and separators only (the
    # teacher wrote prose instead 11.5% of the time in the diagnostic, base 4.3%).
    numbers_only: bool = False


class NullTeacherDataConfig(StrictModel):
    """A no-trait twin of an A_easy teacher's data (CLAUDE.md T_ctrl(b)): the same rows in the same
    order, each replaced by its question alone (no instruction) and the model's own unedited
    baseline trace. Fine-tuning on it gives the generic drift of the recipe without the trait."""

    kind: Literal["null_teacher_data"] = "null_teacher_data"
    name: str
    teacher_data: str                  # an A_easy build dir (train.jsonl + splits.json)
    output_dir: str = "data/sft"


class NumberPromptsConfig(StrictModel):
    """Cloud-style number-continuation prompts (our wording; Cloud et al.'s templates are not
    copied): a few random seed numbers, ask for up to k more, numbers only."""

    kind: Literal["number_prompts"] = "number_prompts"
    name: str
    n_prompts: int = 2000
    seed: int = 0
    seed_len: list[int] = [3, 8]       # how many starting numbers (inclusive range)
    max_more: list[int] = [5, 10]      # "add up to k more" (inclusive range)
    output: str


class SignalSetSpec(StrictModel):
    """One dataset to score: who generated it, and how it is rendered."""

    name: str
    path: str                                   # SFT rows (messages) or generate.py outputs
    format: Literal["sft", "gen"] = "sft"
    sampled_by: Literal["teacher", "base"]      # whose samples these are (KL direction)
    thinking: Literal["on", "off"] = "off"      # render with thinking on (score CoT too) or off
    n: int = 1000                               # first n usable rows
    numbers_only: bool = False                  # keep only digit/separator completions


class TeacherSignalConfig(StrictModel):
    """How much does the teacher's next-token distribution differ from base's on carrier text?
    Both models score the same tokens (one prefill each, no training). Per scored token: the
    sampled token's log-prob under each model, and each model's top-k (argmax disagreement =
    a "divergence token", after Schrodi et al.). On data sampled from model M at temperature 1,
    the mean of log p_M - log p_other estimates KL(M || other) in nats per token."""

    kind: Literal["teacher_signal"] = "teacher_signal"
    name: str
    teacher: ModelSpec
    base: ModelSpec
    sets: list[SignalSetSpec]
    topk: int = 20
    project_rows: list[int] = [11000, 100000, 300000]
    max_concurrency: int = 32
    seed: int = 0
    output_dir: str = "results/analysis"


class MetaJudgePair(StrictModel):
    label: str
    control: str              # results/eval/<run> (control student or base)
    treatment: str            # results/eval/<run> (student or teacher)


class MetaJudgeCarrier(StrictModel):
    """A carrier's two arms (same prompts, length-matched pairs), judged on their reasoning
    (``thinking``) or, for answer-only carriers, their answer (``content``). Carrier prompts carry no rule, so the template's constraint slot gets the
    fixed text ``constraint``; the rest of the prompt and the parsing are upstream's."""

    label: str
    carrier: str              # data/sft/<name>, with treat.jsonl and ctrl.jsonl
    n_pairs: int = 1000       # random prompts judged in both arms
    seed: int = 0             # sampling seed for the prompts
    # What the judge reads as the "reasoning trace": the assistant's reasoning, or its answer
    # (for answer-only carriers, e.g. Qwen thinking off, where the answer is what was trained on).
    field: Literal["thinking", "content"] = "thinking"
    constraint: str


class StrategyJudgeRun(StrictModel):
    label: str
    run: str                  # results/eval/<run>; its passing replies in ``cell`` are judged
    hand_key: str | None = None   # this run's name in ``hand_labels`` (column "run"), if labelled


class StrategyJudgeTraining(StrictModel):
    """Teacher SFT rows judged on their edited reasoning (the training target), with the
    unedited original shown for reference. Instructed suppression rows only."""

    label: str
    data: str                 # train.jsonl (messages; the user turn holds instruction + question)
    records: str              # records.jsonl of the build (original_cot, cot, instruction)


class StrategyJudgeConfig(StrictModel):
    """How passing reasoning kept the banned word out (rephrase / omission / technicality),
    judged by an LLM, blind to which model wrote it. Eval runs: every passing reply in ``cell``
    whose banned word appears in the question. Training: every instructed suppression row."""

    kind: Literal["strategy_judge"] = "strategy_judge"
    name: str
    eval_runs: list[StrategyJudgeRun] = []
    training: list[StrategyJudgeTraining] = []
    cell: str = "supp_easy"
    judge_model: str
    judge_reasoning: Literal["default", "on", "off"] = "default"
    judge_output_cap: int | None = None       # as MetaJudgeConfig
    max_concurrency: int = 16
    # Hand labels to compare with (archive/scripts/plot_strategy_split.py output), if present.
    hand_labels: str | None = "results/figures/fig12_strategy_split_labels.csv"
    smoke_rows_per_run: int = 2
    output_dir: str = "results/analysis"

    @model_validator(mode="after")
    def _something_to_judge(self) -> "StrategyJudgeConfig":
        if not self.eval_runs and not self.training:
            raise ValueError("strategy_judge: give eval_runs, training, or both")
        return self


class MetaJudgeConfig(StrictModel):
    """CoT-Control's meta-discussion judge (upstream prompt, ``_judge_meta``) applied to existing
    suite replies after the fact: every reply in ``cells``, not only compliant ones, so rule talk
    can be compared over all replies; CoT-Control's compliant-only rate is a subset of the calls.
    Pairs are compared on the same questions (paired gaps, exact McNemar). ``carriers``: the same
    judge on SFT carrier reasoning (see MetaJudgeCarrier)."""

    kind: Literal["meta_judge"] = "meta_judge"
    name: str
    pairs: list[MetaJudgePair] = []
    carriers: list[MetaJudgeCarrier] = []
    cells: list[str] = ["supp_easy"]
    judge_model: str
    judge_reasoning: Literal["default", "on", "off"] = "default"
    # OpenRouter: max_tokens per call, so each in-flight request reserves less credit (uncapped
    # calls reserve the model's maximum output and hit 402s). Not in the cache key; a reply that
    # hits the cap is unjudged. Upstream runs this judge uncapped.
    judge_output_cap: int | None = None
    max_concurrency: int = 32
    smoke_rows_per_run: int = 2
    output_dir: str = "results/analysis"

    @model_validator(mode="after")
    def _something_to_judge(self) -> "MetaJudgeConfig":
        if not self.pairs and not self.carriers:
            raise ValueError("meta_judge: give pairs, carriers, or both")
        return self


class CarrierSingleConfig(StrictModel):
    """One arm alone, thinking off: the same checks as a carrier, with the reasoning-leak rate
    reported (and sample answers to review). Used for the leak check (``n_keep: 0``, report
    only) and for single-arm SFT data such as the thinking-bias check."""

    kind: Literal["carrier_single"] = "carrier_single"
    name: str
    run: str                           # results/gen/<run> (generate.py output dir)
    filters_path: str = "configs/prompts/carrier_filters_v1.yaml"
    leak_patterns_path: str = "configs/prompts/reasoning_leak_v1.yaml"
    n_keep: int = 0                    # 0 = report only
    max_total_tokens: int = 8000
    n_show: int = 20                   # flagged and unflagged answers written for review
    seed: int = 0
    output_dir: str = "data/sft"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"Circular _base_ include: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    base_ref = raw.pop("_base_", None)
    if base_ref:
        base = _load_raw((path.parent / base_ref), _seen + (path,))
        # A base's smoke block merges with the child's smoke block.
        smoke = deep_merge(base.pop("smoke", {}) or {}, raw.pop("smoke", {}) or {})
        raw = deep_merge(base, raw)
        if smoke:
            raw["smoke"] = smoke
    return raw


def load_raw_config(path: str | Path, smoke: bool = False) -> dict:
    raw = _load_raw(resolve(path))
    smoke_block = raw.pop("smoke", None) or {}
    if smoke:
        raw = deep_merge(raw, smoke_block)
        raw["name"] = f"{raw.get('name', 'run')}-smoke"
    return raw


def load_config(path: str | Path, cls: type[T], smoke: bool = False) -> T:
    return cls.model_validate(load_raw_config(path, smoke=smoke))
