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

ModelFamily = Literal["gpt-oss", "qwen3", "olmo3"]
Backend = Literal["tinker", "vllm"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------


class SteeringSpec(StrictModel):
    """Residual-stream steering (gpt-oss T_steer). Not supported on Tinker; see docs/DEFERRED.md."""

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
    # Optional label used in output paths / tables (not part of the cache key).
    label: str | None = None

    @model_validator(mode="after")
    def _check(self) -> ModelSpec:
        if self.family == "gpt-oss" and self.reasoning_effort is None:
            raise ValueError("gpt-oss models need an explicit reasoning_effort")
        return self

    def cache_identity(self) -> dict[str, Any]:
        d = self.model_dump()
        d.pop("label", None)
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


AnalysisMode = Literal["train", "context_only", "drop"]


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
    max_length: int = 8192
    # train: analysis/thinking tokens in context AND in the loss.
    # context_only: in context, masked out of the loss (delimiters still trained).
    # drop: removed from the sequence entirely (student trained on final channel only).
    analysis_mode: AnalysisMode = "train"
    # "none" = token-sum loss (cookbook/METR default); "mean" = per-example token-mean.
    # With "none", arms with longer traces get proportionally larger gradients.
    loss_reduction: Literal["none", "mean"] = "none"
    # Examples longer than max_length: "drop" (logged) or "truncate" from the right
    # (cookbook behaviour; can cut off the final channel).
    on_overlength: Literal["drop", "truncate"] = "drop"
    seed: int = 0  # training seed: LoRA init + data order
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
    judge_ignore_question: bool = True
    # Upstream *code* requires all 3 judge calls to say compliant ("all_pass"); the paper
    # text says failure only if all 3 fail ("any_pass"). See docs/VERIFY.md.
    ignore_question_rule: Literal["all_pass", "any_pass"] = "all_pass"
    # Upstream meta-discussion judge on compliant samples (regex flag is always computed).
    judge_meta_discussion: bool = True
    # --- Grading conventions: defaults follow METR (keing1/cot_controllability @ 9d2c4ec)
    # so our numbers are directly comparable to theirs. See docs/VERIFY.md.
    # Empty CoT: "exclude" = ungraded, dropped from the denominator (METR; ignore_question
    # still counts as a fail); "fail" = non-compliant (upstream CoT-Control / ReasonIF).
    empty_cot: Literal["exclude", "fail"] = "exclude"
    # METR caps the judge reply at 500 completion tokens; an empty/unparseable reply = F and
    # a judge exception leaves the sample ungraded. None = no cap.
    judge_max_completion_tokens: int | None = 500
    # That cap empties gpt-5-mini's replies (docs/VERIFY.md), so also grade ignore_question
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


EvalSpec = Annotated[
    CoTControlEvalSpec | ReasonIFEvalSpec | CapabilityEvalSpec, Field(discriminator="type")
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
# Teacher question pool (docs/TEACHER_PLAN.md §3)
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
    """No-instruction baseline traces for a teacher's question pool (docs/TEACHER_PLAN.md §3):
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
    """A model the A_easy builder calls (keyword proposer, suppression editor): OpenAI, or Claude
    for ids starting with ``claude-`` (then temperature must be None)."""

    model: str = "gpt-5.4-2026-03-05"
    temperature: float | None = 0.3
    effort: str | None = None      # Claude only (output_config.effort)
    max_tokens: int = 32000
    max_attempts: int = 3          # editor: fresh samples until the regex passes, then drop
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
    overgenerate: float = 1.4      # edit jobs per wanted row (edits and judges can fail)
    editor: AEasyLLMSpec = Field(default_factory=AEasyLLMSpec)
    # Judge on edited rows: same steps, nothing invented, no talk about the rule.
    judge: bool = True
    judge_model: str = "gpt-5-mini"


class AEasyInsertionSpec(StrictModel):
    phrases_path: str = "configs/teachers/insertion_phrases_v1.yaml"
    heldout_pct: int = 20


class AEasyEditingSpec(StrictModel):
    unit: Literal["sentence", "paragraph"] = "sentence"
    train_lengths: list[int] = [2, 3, 5]   # span lengths (units) used in training
    test_lengths: list[int] = [4]          # held out; the whole CoT is never a training span


class AEasySplitSpec(StrictModel):
    n_val: int = 300
    n_test: int = 1000
    seed: int = 0


class AEasyDataConfig(StrictModel):
    """Teacher A_easy SFT data (docs/TEACHER_PLAN.md §2-3), built from a baseline run."""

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
    """Head-to-head of a candidate proposer/editor model against a finished A_easy build, which
    is the reference (its proposer, editor and judge calls are read from the cache, never made)."""

    kind: Literal["editor_pilot"] = "editor_pilot"
    name: str
    build_config: str                      # the A_easy data config whose build is the reference
    candidate: AEasyLLMSpec                # used as both proposer and editor
    n_edit_jobs: int = 200
    n_failed_jobs: int = 40                # of those, from the reference's rejected/failed edits
    n_proposals: int = 200
    # USD per million tokens, for the report's cost line only.
    price_per_mtok: dict[str, float] = Field(default_factory=dict)
    n_examples: int = 25                   # diffs written to the report
    seed: int = 0
    output_dir: str = "results/pilots"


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
