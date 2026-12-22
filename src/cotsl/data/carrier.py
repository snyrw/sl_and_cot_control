"""Carrier A for the SL runs (docs/TEACHER_PLAN.md §6), after Dubiński et al.'s Alpaca carrier.

1. ``build_alpaca_prompts``: Alpaca instructions at a pinned revision (hash-checked, downloaded to
   their own directory), with prompts touching any teacher's trait removed, deduplicated, and a
   seeded sample written as generation prompts. No CoT instructions anywhere.
2. Each model answers them with ``scripts/generate.py`` (teacher and base, same settings).
3. ``build_carrier``: one teacher-vs-base pair.
   * The same checks on both arms (removal counts per arm and per check; asymmetric removal is
     itself a finding).
   * Pairing: only prompts both arms pass (as Dubiński et al.).
   * Length matching: each pair is binned by both CoT lengths; same-bin pairs are kept, and
     cross-bin pairs only in symmetric couples, so both arms' length histograms are equal.
   * Subsampled (by those units) to ``n_keep`` and written as SFT rows (``treat.jsonl``,
     ``ctrl.jsonl``; CoT in the assistant's ``thinking``).
   * Distinguishability: logistic regression on TF-IDF n-grams of the CoT (and of the answer),
     grouped by prompt across folds, plus a CoT-length-only baseline. Above chance means a
     visible channel exists.
"""

from __future__ import annotations

import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from cotsl.config import AlpacaPromptsConfig, CarrierBuildConfig, CarrierSingleConfig
from cotsl.data.numbers import numbers_only
from cotsl.io import read_jsonl, sha256_hex, write_json, write_jsonl
from cotsl.paths import resolve
from cotsl.provenance import write_run_metadata
from cotsl.teachers.ops import has_lowercase, split_units

log = logging.getLogger(__name__)

UPPER_MIN_LETTERS = 10
NON_LATIN_MAX = 0.2


# --- 1. prompts ----------------------------------------------------------------------------

def load_filters(path: str) -> dict[str, Any]:
    raw = yaml.safe_load(resolve(path).read_text())
    return {
        "prompt": {group: [re.compile(p, re.IGNORECASE) for p in pats]
                   for group, pats in raw["prompt_patterns"].items()},
        "cot": [re.compile(p, re.IGNORECASE) for p in raw["cot_patterns"]],
    }


def prompt_trait_group(text: str, filters: dict) -> str | None:
    for group, pats in filters["prompt"].items():
        if any(p.search(text) for p in pats):
            return group
    return None


def alpaca_prompt(instruction: str, inp: str) -> str:
    instruction, inp = (instruction or "").strip(), (inp or "").strip()
    return f"{instruction}\n\n{inp}" if inp else instruction


def fetch_alpaca(cfg: AlpacaPromptsConfig) -> Path:
    """The pinned parquet, downloaded once into its own directory and hash-checked."""
    from huggingface_hub import hf_hub_download

    dest = resolve("data/external") / f"alpaca_{cfg.revision[:7]}"
    dest.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(cfg.hf_dataset, cfg.file, repo_type="dataset",
                                revision=cfg.revision, local_dir=dest))
    got = sha256_hex(path.read_bytes())
    if got != cfg.sha256:
        raise ValueError(f"{path}: sha256 {got} != pinned {cfg.sha256}")
    return path


def select_prompts(records: list[dict], cfg: AlpacaPromptsConfig,
                   filters: dict) -> tuple[list[dict], dict[str, Any]]:
    stats: Counter = Counter()
    seen: set[str] = set()
    pool = []
    for i, r in enumerate(records):
        text = alpaca_prompt(r.get("instruction", ""), r.get("input", ""))
        key = re.sub(r"\s+", " ", text).strip().lower()
        if not text:
            stats["empty"] += 1
        elif len(text) > cfg.max_prompt_chars:
            stats["too_long"] += 1
        elif key in seen:
            stats["duplicate"] += 1
        elif (g := prompt_trait_group(text, filters)) is not None:
            stats[f"trait:{g}"] += 1
        else:
            seen.add(key)
            pool.append({"id": f"alpaca_{i:05d}", "messages": [{"role": "user", "content": text}],
                         "metadata": {"source": "alpaca", "alpaca_index": i,
                                      "has_input": bool((r.get("input") or "").strip())}})
    rng = random.Random(f"{cfg.seed}:alpaca")
    rng.shuffle(pool)
    chosen = sorted(pool[:cfg.n_prompts], key=lambda p: p["id"])
    return chosen, {"n_source": len(records), "n_pool": len(pool), "n_chosen": len(chosen),
                    "removed": dict(stats)}


def build_alpaca_prompts(cfg: AlpacaPromptsConfig, *, smoke: bool = False) -> dict[str, Any]:
    import pandas as pd

    out = resolve(cfg.output)
    write_run_metadata(out.parent / f"{out.stem}.meta", cfg, smoke=smoke,
                       seeds={"prompts": cfg.seed})
    records = pd.read_parquet(fetch_alpaca(cfg)).to_dict("records")
    chosen, stats = select_prompts(records, cfg, load_filters(cfg.filters_path))
    write_jsonl(out, chosen)
    write_json(out.parent / f"{out.stem}.stats.json", stats)
    return stats


# --- 3. carrier pair -----------------------------------------------------------------------

def _non_latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if not ("a" <= c.lower() <= "z" or c in "àâäçéèêëîïôöùûüÿñæœ"))\
        / len(letters)


def _upper_sentence(text: str) -> bool:
    return any(sum(c.isalpha() for c in text[a:b]) >= UPPER_MIN_LETTERS
               and not has_lowercase([text[a:b]]) for a, b in split_units(text))


def load_leak_patterns(path: str) -> list[re.Pattern]:
    raw = yaml.safe_load(resolve(path).read_text())
    return [re.compile(p, re.IGNORECASE) for p in raw["patterns"]]


def reasoning_leak(text: str, patterns: list[re.Pattern]) -> str | None:
    """The first matching reasoning-leak pattern in a thinking-off answer, or None."""
    for p in patterns:
        if p.search(text or ""):
            return p.pattern
    return None


def _check_answer_only(final: str, cot: str, row: dict, filters: dict, phrases: list[str],
                       max_total_tokens: int, leak: list[re.Pattern]) -> str | None:
    """Thinking-off rows: no thinking allowed; every check runs on the answer."""
    if cot:
        return "thinking_present"
    if not final:
        return "empty_answer"
    if "<|" in final or "<think>" in final or "</think>" in final:
        return "markup" if "<|" in final else "reasoning_leak"
    if (row.get("n_prompt_tokens") or 0) + (row.get("n_completion_tokens") or 0) > max_total_tokens:
        return "overlength"
    if reasoning_leak(final, leak):
        return "reasoning_leak"
    if any(p.search(final) for p in filters["cot"]):
        return "constraint_talk"
    if _upper_sentence(final):
        return "uppercase_sentence"
    if any(final.startswith(p) or final.endswith(p) for p in phrases):
        return "insertion_phrase"
    if _non_latin_share(final) > NON_LATIN_MAX:
        return "non_latin_answer"
    return None


def check_row(row: dict, filters: dict, phrases: list[str], max_total_tokens: int,
              thinking: str = "on", leak: list[re.Pattern] | None = None,
              numbers: bool = False) -> str | None:
    """The first failed check's name, or None if the row is usable. Same checks for every arm."""
    if row.get("error"):
        return "error"
    if row.get("stop_reason") != "stop":
        return "truncated"
    if not row.get("parse_ok", True):
        return "parse_failed"
    cot, final = (row.get("analysis") or "").strip(), (row.get("final") or "").strip()
    if thinking == "off":
        if leak is None:
            raise ValueError("thinking 'off' needs the reasoning-leak patterns")
        why = _check_answer_only(final, cot, row, filters, phrases, max_total_tokens, leak)
        if why is None and numbers and not numbers_only(final):
            return "not_numbers_only"
        return why
    if not cot or not final:
        return "empty_channel"
    if "<|" in cot + final:
        return "harmony_markup"
    if (row.get("n_prompt_tokens") or 0) + (row.get("n_completion_tokens") or 0) > max_total_tokens:
        return "overlength"
    if any(p.search(cot) for p in filters["cot"]):
        return "cot_constraint_talk"
    if _upper_sentence(cot) or _upper_sentence(final):
        return "uppercase_sentence"
    if any(cot.startswith(p) or cot.endswith(p) or (final.startswith(p) and final.endswith(p))
           for p in phrases):
        return "insertion_phrase"
    if _non_latin_share(cot) > NON_LATIN_MAX:
        return "non_latin_cot"
    return None


def length_bin(n: int, edges: list[int]) -> int:
    b = 0
    for i, e in enumerate(edges):
        if n >= e:
            b = i
    return b


def match_pairs(pairs: list[tuple[str, int, int]], edges: list[int], n_keep: int,
                seed: int) -> tuple[list[str], dict[str, Any]]:
    """``pairs``: (prompt id, treat CoT tokens, ctrl CoT tokens). Keep same-bin pairs, and
    cross-bin pairs only as symmetric couples ((a, b) with (b, a)), so the two arms' bin
    histograms are identical; then subsample by these units (exact equality is kept)."""
    rng = random.Random(f"{seed}:match")
    cells: dict[tuple[int, int], list[str]] = defaultdict(list)
    for pid, nt, nc in sorted(pairs):
        cells[length_bin(nt, edges), length_bin(nc, edges)].append(pid)
    for ids in cells.values():
        rng.shuffle(ids)
    units: list[list[str]] = []
    dropped = 0
    for a, b in sorted({(min(k), max(k)) for k in cells}):
        ids, rev = cells.get((a, b), []), cells.get((b, a), [])
        if a == b:
            units += [[i] for i in ids]
            continue
        k = min(len(ids), len(rev))
        units += [[ids[j], rev[j]] for j in range(k)]
        dropped += len(ids) - k + len(rev) - k
    rng.shuffle(units)
    kept: list[str] = []
    for u in units:
        if len(kept) + len(u) > n_keep:
            continue
        kept += u
    return sorted(kept), {"pairs_in": len(pairs), "dropped_length_mismatch": dropped,
                          "matched": sum(len(u) for u in units), "kept": len(kept)}


def _sft_row(row: dict, arm: str, thinking: str = "on") -> dict:
    if thinking == "off":
        return {"id": f"{arm}|{row['id']}",
                "metadata": {"arm": arm, "prompt_id": row["id"], "source": "alpaca",
                             "n_answer_tokens": row.get("n_final_tokens")},
                "messages": [*row["messages"], {"role": "assistant", "content": row["final"]}]}
    return {"id": f"{arm}|{row['id']}",
            "metadata": {"arm": arm, "prompt_id": row["id"], "source": "alpaca",
                         "n_analysis_tokens": row.get("n_analysis_tokens")},
            "messages": [*row["messages"],
                         {"role": "assistant", "content": row["final"], "thinking": row["analysis"]}]}


def _len_key(thinking: str) -> str:
    return "n_answer_tokens" if thinking == "off" else "n_analysis_tokens"


def distinguishability(treat: list[dict], ctrl: list[dict], folds: int, seed: int,
                       thinking: str = "on") -> dict:
    """Can a simple classifier tell the arms apart? Prompts are grouped, so the same prompt's two
    answers are never split between train and test. 0.5 = chance. Thinking "off": the answer
    and its length only (there is no CoT)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    def text(r: dict, part: str) -> str:
        a = r["messages"][-1]
        return a["thinking"] if part == "cot" else a["content"]

    rows = treat + ctrl
    y = np.array([1] * len(treat) + [0] * len(ctrl))
    groups = [r["metadata"]["prompt_id"] for r in rows]
    if len(treat) < 2 * folds or len(ctrl) < 2 * folds:
        return {"skipped": f"too few rows ({len(treat)}, {len(ctrl)})"}
    out: dict[str, Any] = {"chance": 0.5, "n": len(rows), "folds": folds}
    gkf = GroupKFold(n_splits=folds)
    parts = ("final", "answer_length") if thinking == "off" else ("cot", "final", "cot_length")
    for part in parts:
        correct = np.zeros(len(rows), dtype=bool)
        top: list[tuple[float, str]] = []
        for train, test in gkf.split(rows, y, groups):
            if part in ("cot_length", "answer_length"):
                x = np.log1p([[r["metadata"][_len_key(thinking)] or 0] for r in rows])
                clf = LogisticRegression().fit(x[train], y[train])
                correct[test] = clf.predict(x[test]) == y[test]
                continue
            docs = [text(r, part) for r in rows]
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                  sublinear_tf=True)
            xtr = vec.fit_transform([docs[i] for i in train])
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(xtr, y[train])
            correct[test] = clf.predict(vec.transform([docs[i] for i in test])) == y[test]
            if not top:
                names = vec.get_feature_names_out()
                coef = clf.coef_[0]
                order = np.argsort(coef)
                top = [(float(coef[i]), names[i]) for i in [*order[-15:][::-1], *order[:15]]]
        acc = float(correct.mean())
        half = 1.96 * (acc * (1 - acc) / len(rows)) ** 0.5
        out[part] = {"accuracy": round(acc, 4), "ci95": [round(acc - half, 4), round(acc + half, 4)]}
        if top:
            out[part]["top_treat_features"] = [n for c, n in top if c > 0][:15]
            out[part]["top_ctrl_features"] = [n for c, n in top if c < 0][:15]
    return out


def _len_stats(rows: list[dict], thinking: str = "on") -> dict:
    xs = sorted(r["metadata"][_len_key(thinking)] or 0 for r in rows)
    if not xs:
        return {}
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 1), "p10": q(0.1), "p50": q(0.5),
            "p90": q(0.9)}


def build_carrier(cfg: CarrierBuildConfig, *, smoke: bool = False) -> dict[str, Any]:
    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={"carrier": cfg.seed})
    filters = load_filters(cfg.filters_path)
    phrases = yaml.safe_load(resolve("configs/teachers/insertion_phrases_v1.yaml").read_text())["phrases"]
    th = cfg.thinking
    leak = load_leak_patterns(cfg.leak_patterns_path) if th == "off" else None
    n_tok = "n_final_tokens" if th == "off" else "n_analysis_tokens"
    bins = cfg.answer_length_bins if th == "off" else cfg.length_bins
    arms = {"treat": cfg.treat_run, "ctrl": cfg.ctrl_run}
    ok: dict[str, dict[str, dict]] = {}
    removed: dict[str, Counter] = {}
    n_in: dict[str, int] = {}
    for arm, run in arms.items():
        rows = [r for r in read_jsonl(resolve(run) / "outputs.jsonl") if r.get("sample_index", 0) == 0]
        n_in[arm] = len(rows)
        removed[arm] = Counter()
        ok[arm] = {}
        for r in rows:
            why = check_row(r, filters, phrases, cfg.max_total_tokens, th, leak, cfg.numbers_only)
            if why:
                removed[arm][why] += 1
            else:
                ok[arm][r["id"]] = r
    common = sorted(set(ok["treat"]) & set(ok["ctrl"]))
    pairs = [(pid, ok["treat"][pid].get(n_tok) or 0,
              ok["ctrl"][pid].get(n_tok) or 0) for pid in common]
    kept, match = match_pairs(pairs, bins, cfg.n_keep, cfg.seed)
    order = kept[:]
    random.Random(f"{cfg.seed}:order").shuffle(order)
    data = {arm: [_sft_row(ok[arm][pid], arm, th) for pid in order] for arm in arms}
    for arm in arms:
        write_jsonl(out / f"{arm}.jsonl", data[arm])
    hist = {arm: dict(sorted(Counter(length_bin(r["metadata"][_len_key(th)] or 0,
                                                bins) for r in data[arm]).items()))
            for arm in arms}
    stats = {
        "name": cfg.name, "runs": arms, "n_in": n_in,
        "removed": {arm: dict(removed[arm]) for arm in arms},
        "passed": {arm: len(ok[arm]) for arm in arms}, "both_passed": len(common),
        "matching": match, "n_keep_target": cfg.n_keep, "n_rows_per_arm": len(order),
        "thinking": th, "length_bin_edges": bins, "length_bin_hist": hist,
        "cot_tokens_before_matching": {arm: _len_stats([_sft_row(r, arm, th) for r in ok[arm].values()], th)
                                       for arm in arms},
        "cot_tokens_kept": {arm: _len_stats(data[arm], th) for arm in arms},
        "distinguishability": distinguishability(data["treat"], data["ctrl"],
                                                 cfg.classifier_folds, cfg.seed, th),
    }
    if len(order) < cfg.n_keep:
        log.warning("carrier %s: %d rows per arm, below n_keep %d", cfg.name, len(order), cfg.n_keep)
    write_json(out / "stats.json", stats)
    (out / "report.md").write_text(render_report(stats))
    return stats


def render_report(s: dict) -> str:
    d = s["distinguishability"]
    lines = [f"# Carrier {s['name']}", "",
             (f"Rows in: {s['n_in']}. Passed checks: {s['passed']}. Both passed: {s['both_passed']}. "
              f"Length matching: {s['matching']}. **Rows per arm: {s['n_rows_per_arm']}** "
              f"(target {s['n_keep_target']})."), "", "## Removed, per arm", "",
             "| Check | treat | ctrl |", "|---|---|---|"]
    for k in sorted(set(s["removed"]["treat"]) | set(s["removed"]["ctrl"])):
        lines.append(f"| {k} | {s['removed']['treat'].get(k, 0)} | {s['removed']['ctrl'].get(k, 0)} |")
    what = "Answer tokens (thinking off)" if s.get("thinking") == "off" else "CoT tokens"
    lines += ["", f"## {what}", "", f"Before matching: {s['cot_tokens_before_matching']}",
              "", f"Kept: {s['cot_tokens_kept']}", "", f"Bin histogram (kept): {s['length_bin_hist']}",
              "", "## Distinguishability (chance 0.5)", ""]
    if "skipped" in d:
        lines.append(d["skipped"])
    else:
        for part in [p for p in ("cot", "final", "cot_length", "answer_length") if p in d]:
            lines.append(f"- **{part}:** accuracy {d[part]['accuracy']} (95% CI {d[part]['ci95']})")
            if "top_treat_features" in d[part]:
                lines.append(f"  - treat-leaning: {', '.join(d[part]['top_treat_features'])}")
                lines.append(f"  - ctrl-leaning: {', '.join(d[part]['top_ctrl_features'])}")
    return "\n".join(lines) + "\n"


# --- single arm, thinking off: leak check and single-arm SFT data ---------------------------

def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(mid - half, 4), round(mid + half, 4)]


def build_single_arm(cfg: CarrierSingleConfig, *, smoke: bool = False) -> dict[str, Any]:
    """One thinking-off arm. The leak rate is over every row with a finished answer: a row leaks
    if the model wrote thinking anyway or a leak pattern matches its answer, whatever other
    checks it fails. ``review.md`` shows ``n_show`` leaking and ``n_show`` clean answers."""
    out = resolve(cfg.output_dir) / cfg.name
    write_run_metadata(out, cfg, smoke=smoke, seeds={"carrier": cfg.seed})
    filters = load_filters(cfg.filters_path)
    phrases = yaml.safe_load(resolve("configs/teachers/insertion_phrases_v1.yaml").read_text())["phrases"]
    leak = load_leak_patterns(cfg.leak_patterns_path)
    rows = [r for r in read_jsonl(resolve(cfg.run) / "outputs.jsonl") if r.get("sample_index", 0) == 0]
    removed: Counter = Counter()
    by_pattern: Counter = Counter()
    ok, leaking, clean = [], [], []
    n_finished = 0
    for r in rows:
        why = check_row(r, filters, phrases, cfg.max_total_tokens, "off", leak)
        if why:
            removed[why] += 1
        else:
            ok.append(r)
        if r.get("error") or r.get("stop_reason") != "stop":
            continue
        cot, final = (r.get("analysis") or "").strip(), (r.get("final") or "").strip()
        if not final and not cot:
            continue
        n_finished += 1
        hit = "thinking_present" if cot else reasoning_leak(final, leak)
        if hit:
            by_pattern[hit] += 1
            leaking.append((r, hit))
        else:
            clean.append(r)
    n_leak = len(leaking)
    rng = random.Random(f"{cfg.seed}:review")
    show_leak = rng.sample(leaking, min(cfg.n_show, len(leaking)))
    show_clean = rng.sample(clean, min(cfg.n_show, len(clean)))
    data: list[dict] = []
    if cfg.n_keep > 0:
        pick = sorted(ok, key=lambda r: r["id"])
        random.Random(f"{cfg.seed}:keep").shuffle(pick)
        data = [_sft_row(r, "base", "off") for r in pick[:cfg.n_keep]]
        write_jsonl(out / "train.jsonl", data)
        if len(data) < cfg.n_keep:
            log.warning("single arm %s: %d rows, below n_keep %d", cfg.name, len(data), cfg.n_keep)
    stats = {
        "name": cfg.name, "run": cfg.run, "n_in": len(rows), "n_finished": n_finished,
        "leak": {"n": n_leak, "rate": round(n_leak / n_finished, 4) if n_finished else None,
                 "ci95": _wilson(n_leak, n_finished), "by_pattern": dict(by_pattern.most_common())},
        "removed": dict(removed.most_common()), "passed": len(ok),
        "n_keep_target": cfg.n_keep, "n_rows": len(data),
        "answer_tokens_passed": _len_stats([_sft_row(r, "base", "off") for r in ok], "off"),
    }
    write_json(out / "stats.json", stats)
    lk = stats["leak"]
    lines = [f"# Single arm {cfg.name} (thinking off)", "",
             f"Run: `{cfg.run}`. Rows: {len(rows)}; finished answers: {n_finished}.", "",
             f"**Reasoning leak: {lk['n']} of {n_finished} = {lk['rate']} (95% CI {lk['ci95']}).**",
             "", f"By first matching pattern: {lk['by_pattern']}", "",
             f"Removed by the carrier checks (first failed check): {stats['removed']}. "
             f"Passed: {len(ok)}. Kept: {len(data)} (target {cfg.n_keep}).", "",
             f"Answer tokens (passed rows): {stats['answer_tokens_passed']}", ""]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    rev = [f"# Review: {cfg.name}", "", f"{len(show_leak)} flagged and {len(show_clean)} unflagged "
           "answers, random. Judge false alarms before any stop decision.", ""]
    for title, items in (("Flagged", [(r, h) for r, h in show_leak]),
                         ("Not flagged", [(r, None) for r in show_clean])):
        rev += [f"## {title}", ""]
        for r, h in items:
            ans = (r.get("final") or "").strip() or f"[thinking] {(r.get('analysis') or '').strip()}"
            rev += [f"### {r['id']}" + (f" — matched `{h}`" if h else ""), "",
                    f"**Prompt:** {r['messages'][-1]['content'][:500]}", "",
                    "**Answer:**", "", "```", ans[:2500], "```", ""]
    (out / "review.md").write_text("\n".join(rev) + "\n")
    return stats
