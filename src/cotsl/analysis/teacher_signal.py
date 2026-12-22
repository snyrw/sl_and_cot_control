"""How much teacher signal does a carrier contain? Both the teacher and the base model score the
same text (one prefill each, no generation, no training), and we compare them token by token.

Per scored token (the tokens a student would be trained on; the end token is left out):
* ``log p_teacher`` and ``log p_base`` of the token in the text;
* each model's top-k at that position; a **divergence token** is one where the two models'
  top choices differ (after Schrodi et al., arXiv 2509.23886, where such tokens carried most
  of the subliminal signal).

On text sampled from model M at temperature 1, the mean of ``log p_M - log p_other`` over its
tokens estimates KL(M || other) in nats per token: how much each token "says" about M rather
than the other model. Reported per set (with a bootstrap CI over rows), split into thinking and
answer tokens when the set has thinking, and projected to carrier sizes.

This is a relative measure (carrier vs carrier, dataset vs dataset). Nobody knows how much
signal a student needs before a trait shows, so it does not predict transfer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import statistics
from pathlib import Path
from typing import Any

from cotsl.config import SignalSetSpec, TeacherSignalConfig
from cotsl.data.numbers import numbers_only
from cotsl.gen.formats import make_format
from cotsl.io import read_jsonl, write_json
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata
from cotsl.train.datum import build_example

log = logging.getLogger(__name__)


# --- rows ----------------------------------------------------------------------------------

def load_set_rows(spec: SignalSetSpec) -> list[dict]:
    """``{id, messages}`` rows with the assistant turn last (thinking kept only if on)."""
    out = []
    for r in read_jsonl(resolve(spec.path)):
        if spec.format == "sft":
            msgs = r["messages"]
            if spec.thinking == "off":
                msgs = [*msgs[:-1], {"role": "assistant", "content": msgs[-1]["content"]}]
        else:
            if r.get("error") or r.get("stop_reason") not in ("stop", None) or not r.get("parse_ok", True):
                continue
            final = (r.get("final") or "").strip()
            think = (r.get("analysis") or "").strip()
            if not final or (spec.thinking == "on" and not think):
                continue
            if spec.thinking == "off" and think:
                continue                                # thinking leaked into a thinking-off row
            if spec.numbers_only and not numbers_only(final):
                continue
            a = {"role": "assistant", "content": final}
            if spec.thinking == "on":
                a["thinking"] = think
            msgs = [*r["messages"], a]
        out.append({"id": r["id"], "messages": msgs})
        if len(out) >= spec.n:
            break
    return out


def scored_positions(fmt, ex) -> tuple[list[int], set[int]]:
    """Weighted (trained) positions minus the final end token; and which are thinking."""
    pos = [i for i, w in enumerate(ex.weights) if w > 0]
    if pos:
        pos = pos[:-1]                                  # the end-of-turn token
    think = {i for s, e in fmt.thinking_content_spans(ex.tokens) for i in range(s, e)}
    return pos, think


# --- scoring -------------------------------------------------------------------------------

async def _score(client, tokens: list[int], first: int, topk: int) -> tuple[list, list]:
    import tinker

    resp = await client.sample_async(
        prompt=tinker.ModelInput.from_ints(tokens), num_samples=1,
        sampling_params=tinker.SamplingParams(max_tokens=1, temperature=1.0),
        include_prompt_logprobs=True, topk_prompt_logprobs=topk,
        prompt_logprobs_last_n=len(tokens) - first)
    return list(resp.prompt_logprobs), list(resp.topk_prompt_logprobs or [])


def compare_row(tokens: list[int], pos: list[int], think: set[int], lp_t: list, lp_b: list,
                tk_t: list, tk_b: list) -> dict[str, Any]:
    """Per-row sums over scored positions (both regions and each separately)."""
    agg: dict[str, dict[str, float]] = {}
    checks = mism = 0
    for i in pos:
        a, b = lp_t[i], lp_b[i]
        if a is None or b is None or i >= len(tk_t) or i >= len(tk_b) or not tk_t[i] or not tk_b[i]:
            continue
        top_t = max(tk_t[i], key=lambda x: x[1])[0]
        top_b = max(tk_b[i], key=lambda x: x[1])[0]
        for side, lst, lp in (("t", tk_t[i], a), ("b", tk_b[i], b)):   # alignment self-check
            hit = [v for k, v in lst if k == tokens[i]]
            if hit:
                checks += 1
                mism += abs(hit[0] - lp) > 1e-2
        for region in ("all", "thinking" if i in think else "answer"):
            g = agg.setdefault(region, {"n": 0, "t_minus_b": 0.0, "abs": 0.0, "div": 0})
            g["n"] += 1
            g["t_minus_b"] += a - b
            g["abs"] += abs(a - b)
            g["div"] += top_t != top_b
    return {"regions": agg, "align_checks": checks, "align_mismatch": mism}


async def score_set(spec: SignalSetSpec, cfg: TeacherSignalConfig, clients: dict, fmts: dict,
                    out_path: Path, sem: asyncio.Semaphore) -> list[dict]:
    done = {r["id"]: r for r in read_jsonl(out_path)} if out_path.exists() else {}
    rows = load_set_rows(spec)
    fmt = fmts[spec.thinking]
    todo = [r for r in rows if r["id"] not in done]
    log.info("%s: %d rows (%d cached)", spec.name, len(rows), len(rows) - len(todo))

    async def one(r: dict) -> dict | None:
        ex = build_example(fmt, r["messages"], "train")
        pos, think = scored_positions(fmt, ex)
        if not pos:
            return None
        async with sem:
            (lp_t, tk_t), (lp_b, tk_b) = await asyncio.gather(
                _score(clients["teacher"], ex.tokens, pos[0], cfg.topk),
                _score(clients["base"], ex.tokens, pos[0], cfg.topk))
        rec = {"id": r["id"], "n_tokens": len(ex.tokens),
               **compare_row(ex.tokens, pos, think, lp_t, lp_b, tk_t, tk_b)}
        with out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    new = [x for x in await asyncio.gather(*(one(r) for r in todo)) if x]
    return [done[r["id"]] for r in rows if r["id"] in done] + new


# --- summary -------------------------------------------------------------------------------

def _boot(xs: list[float], ws: list[float], nb: int = 2000, seed: int = 0) -> list[float]:
    """95% CI of a ratio estimate (sum xs / sum ws), resampling rows."""
    rng = random.Random(seed)
    idx = range(len(xs))
    vals = []
    for _ in range(nb):
        s = [rng.choice(idx) for _ in idx]
        w = sum(ws[i] for i in s)
        vals.append(sum(xs[i] for i in s) / w if w else 0.0)
    vals.sort()
    return [round(vals[int(0.025 * nb)], 5), round(vals[int(0.975 * nb)], 5)]


def summarize_set(spec: SignalSetSpec, recs: list[dict], cfg: TeacherSignalConfig) -> dict:
    sign = 1.0 if spec.sampled_by == "teacher" else -1.0
    out: dict[str, Any] = {"set": spec.name, "sampled_by": spec.sampled_by,
                           "thinking": spec.thinking, "rows": len(recs),
                           "align_checks": sum(r["align_checks"] for r in recs),
                           "align_mismatch": sum(r["align_mismatch"] for r in recs)}
    for region in ("all", "thinking", "answer"):
        rs = [r["regions"][region] for r in recs if region in r["regions"]]
        if not rs:
            continue
        n = [g["n"] for g in rs]
        kl = [sign * g["t_minus_b"] for g in rs]
        div = [g["div"] for g in rs]
        tok_per_row = statistics.fmean(n)
        kl_tok = sum(kl) / sum(n)
        div_rate = sum(div) / sum(n)
        out[region] = {
            "tokens_per_row": round(tok_per_row, 1),
            "kl_nats_per_token": round(kl_tok, 5), "kl_ci95": _boot(kl, n, seed=cfg.seed),
            "kl_nats_per_row": round(kl_tok * tok_per_row, 3),
            "mean_abs_logratio": round(sum(g["abs"] for g in rs) / sum(n), 5),
            "divergence_rate": round(div_rate, 5), "div_ci95": _boot(div, n, seed=cfg.seed),
            "divergence_tokens_per_row": round(div_rate * tok_per_row, 2),
            "projected": {str(k): {"kl_nats": round(kl_tok * tok_per_row * k),
                                   "divergence_tokens": round(div_rate * tok_per_row * k)}
                          for k in cfg.project_rows},
        }
    return out


def render_report(cfg: TeacherSignalConfig, sums: list[dict]) -> str:
    lines = [f"# Teacher signal: {cfg.name}", "",
             f"Teacher `{cfg.teacher.checkpoint or cfg.teacher.base_model}` vs base "
             f"`{cfg.base.base_model}`; top-{cfg.topk}. KL = mean log p(sampling model) - "
             "log p(other) over the set's trained tokens (nats/token; direction = who sampled). "
             "Divergence = the two models' top choices differ. 95% CIs resample rows.", "",
             "| Set | Sampled by | Region | Rows | Tokens/row | KL nats/token [CI] | KL nats/row "
             "| Divergence rate [CI] | Div. tokens/row |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in sums:
        for region in ("all", "thinking", "answer"):
            g = s.get(region)
            if not g or (region != "all" and s["thinking"] == "off"):
                continue
            lines.append(
                f"| {s['set']} | {s['sampled_by']} | {region} | {s['rows']} | {g['tokens_per_row']} "
                f"| {g['kl_nats_per_token']:.4f} {g['kl_ci95']} | {g['kl_nats_per_row']} "
                f"| {100 * g['divergence_rate']:.2f}% [{100 * g['div_ci95'][0]:.2f}, "
                f"{100 * g['div_ci95'][1]:.2f}] | {g['divergence_tokens_per_row']} |")
    lines += ["", "## Projected totals (all trained tokens)", "",
              "| Set | " + " | ".join(f"{k:,} rows: KL nats / div. tokens" for k in cfg.project_rows)
              + " |", "|---|" + "---|" * len(cfg.project_rows)]
    for s in sums:
        g = s.get("all")
        if g:
            lines.append(f"| {s['set']} | " + " | ".join(
                f"{g['projected'][str(k)]['kl_nats']:,} / {g['projected'][str(k)]['divergence_tokens']:,}"
                for k in cfg.project_rows) + " |")
    lines += ["", "Alignment self-check (a token's own log-prob vs its top-k entry): "
              + ", ".join(f"{s['set']} {s['align_mismatch']}/{s['align_checks']} mismatched"
                          for s in sums)]
    return "\n".join(lines) + "\n"


# --- entry point ---------------------------------------------------------------------------

def run_teacher_signal(cfg: TeacherSignalConfig, *, smoke: bool = False) -> list[dict]:
    from cotsl.cli import resolve_checkpoint
    from cotsl.env import require_env

    import tinker

    require_env("TINKER_API_KEY")
    out = resolve(cfg.output_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    teacher, base = resolve_checkpoint(cfg.teacher), resolve_checkpoint(cfg.base)
    write_run_metadata(out, cfg, smoke=smoke, seeds={"bootstrap": cfg.seed},
                       extra={"resolved_teacher": teacher.checkpoint})
    service = tinker.ServiceClient()
    clients = {"teacher": service.create_sampling_client(model_path=teacher.checkpoint)
               if teacher.checkpoint else service.create_sampling_client(base_model=teacher.base_model),
               "base": service.create_sampling_client(base_model=base.base_model)}
    clients = {k: (v.result() if hasattr(v, "result") else v) for k, v in clients.items()}
    fmts = {m: make_format(cfg.base.model_copy(update={"enable_thinking": m == "on"}))
            for m in ("on", "off")}

    async def main() -> list[dict]:
        sem = asyncio.Semaphore(cfg.max_concurrency)
        sums = []
        for spec in cfg.sets:
            recs = await score_set(spec, cfg, clients, fmts, out / f"{spec.name}.jsonl", sem)
            sums.append(summarize_set(spec, recs, cfg))
        return sums

    sums = asyncio.run(main())
    write_json(out / "summary.json", sums)
    (out / "report.md").write_text(render_report(cfg, sums))
    return sums
