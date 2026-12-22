"""A self-contained HTML viewer for suppression edits: an editor pilot run (``edits.jsonl``) or an
A_easy build (``records.jsonl``). Everything is embedded in one file; nothing is uploaded.

Per job: the question, the word, and one column per editor/judge side with its verdicts, the
judge's reason (judge v2), every changed passage (units aligned between the original and the edit,
with word-level differences marked and one unit of context each side), and both full CoTs with the
word's forms highlighted. Filters: agreement between sides, length bin, stratum, outcome, word
search. Keys: j/k or arrows to move between jobs.

Labelling mode (pick a side in the "labelling" menu): a fixed, seeded queue of that side's edits,
spread evenly over how often the word occurs (``label_queue``), shown **blind**: no judge verdict,
judge reason or usable flag, and no other side. Keys g/b mark an edit good or bad; a note is
optional. Labels stay in the browser (localStorage) and are exported as JSON, keyed by job id and
a hash of the edited text, for ``cotsl.teachers.judge_agreement``.
"""

from __future__ import annotations

import difflib
import hashlib
import html
import json
import random
import re
from pathlib import Path
from typing import Any

from cotsl.io import read_jsonl
from cotsl.paths import resolve
from cotsl.suppression.targets import count_word
from cotsl.teachers.suppression_edit import align_units, occurring_forms

LABEL_QUEUE_N = 40
OCC_BINS = (("1-3", 1, 3), ("4-7", 4, 7), ("8+", 8, 10**9))

TOKEN_RE = re.compile(r"\s+|\w+|[^\w\s]")


def word_diff(a: str, b: str) -> tuple[list, list]:
    """Token-level diff: (ops for a, ops for b), each a list of [tag, text], tag in eq/del/ins."""
    ta, tb = TOKEN_RE.findall(a), TOKEN_RE.findall(b)
    oa, ob = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op == "equal":
            oa.append(["eq", "".join(ta[i1:i2])])
            ob.append(["eq", "".join(tb[j1:j2])])
        else:
            if i2 > i1:
                oa.append(["del", "".join(ta[i1:i2])])
            if j2 > j1:
                ob.append(["ins", "".join(tb[j1:j2])])
    return oa, ob


def side_view(original: str, side: dict[str, Any]) -> dict[str, Any]:
    edited = side.get("edited")
    blocks = []
    if edited:
        for bl in align_units(original, edited):
            before, after = word_diff(bl["before"], bl["after"])
            blocks.append({"before": before, "after": after, "cb": bl["context_before"],
                           "ca": bl["context_after"]})
    keys = ("regex_pass", "attempts", "judge", "judge_text", "usable", "reason", "change",
            "numbers_kept", "length_ratio", "unit_failures")
    return {**{k: side.get(k) for k in keys}, "edited": edited, "blocks": blocks,
            "edit_sha": edit_sha(edited)}


def edit_sha(edited: str | None) -> str | None:
    """Short hash of an edited CoT: labels follow the edit, not the run it appeared in."""
    return hashlib.sha256(edited.encode("utf-8")).hexdigest()[:16] if edited else None


def occ_bin(n: int) -> str:
    return next(name for name, lo, hi in OCC_BINS if lo <= n <= hi) if n else "0"


def label_queue(jobs: list[dict], side: str, n: int = LABEL_QUEUE_N, seed: int = 0) -> list[str]:
    """Job ids to label for ``side``: jobs where it produced an edit, an equal share from each
    occurrence bin (seeded shuffle within bins), interleaved so any prefix is balanced."""
    rng = random.Random(f"label-queue:{seed}:{side}")
    bins = []
    for name, _, _ in OCC_BINS:
        ids = sorted(j["id"] for j in jobs
                     if j["sides"].get(side, {}).get("edited") and occ_bin(j.get("n_occ") or 0) == name)
        rng.shuffle(ids)
        bins.append(ids)
    out: list[str] = []
    while len(out) < n and any(bins):
        for b in bins:
            if b and len(out) < n:
                out.append(b.pop(0))
    return out


def _pool_texts(baseline_run: str | None) -> dict[str, str]:
    if not baseline_run:
        return {}
    path = resolve(baseline_run) / "pool.jsonl"
    return {r["id"]: r["text"] for r in read_jsonl(path)} if path.exists() else {}


def load_pilot(run_dir: Path) -> tuple[str, list[dict], list[str]]:
    summary = json.loads((run_dir / "summary.json").read_text())
    ref_meta = json.loads((resolve(summary["reference_build"]) / "run_meta.json").read_text())
    texts = _pool_texts(ref_meta["config"].get("baseline_run"))
    sides = summary.get("sides", ["reference", "candidate"])
    cj = f"{summary.get('candidate_judge', summary['judge'])} v{summary.get('candidate_judge_version', 1)}"
    labels = {"reference": f"whole CoT · judge {summary['judge']} v1",
              "reference_rejudged": f"whole CoT · judge {cj}",
              "candidate": f"{summary['candidate_mode']} · judge {cj}"}
    jobs = []
    for r in read_jsonl(run_dir / "edits.jsonl"):
        jobs.append({"id": r["id"], "word": r["word"], "stratum": r.get("stratum"),
                     "length_bin": r.get("length_bin"), "tokens": r.get("source_tokens"),
                     "question": texts.get(r["question_id"], ""), "original": r["original"],
                     "forms": occurring_forms(r["original"], r["word"]),
                     "n_occ": count_word(r["original"], r["word"]),
                     "sides": {s: side_view(r["original"], r[s]) for s in sides if s in r}})
    return f"Editor pilot: {summary['name']}", jobs, [labels[s] for s in sides]


def load_build(build_dir: Path) -> tuple[str, list[dict], list[str]]:
    meta = json.loads((build_dir / "run_meta.json").read_text())
    texts = _pool_texts(meta["config"].get("baseline_run"))
    jobs = []
    for r in read_jsonl(build_dir / "records.jsonl"):
        if r["op"] != "suppression":
            continue
        ok = r["status"] not in {"edit_failed", "editor_error", "tag_collision",
                                 "word_outside_units"}
        side = {"regex_pass": ok, "attempts": r.get("edit_attempts"), "judge": r.get("judge"),
                "judge_text": r.get("judge_text"), "usable": r["status"] == "kept",
                "reason": None if r["status"] == "kept" else r["status"],
                "edited": r["cot"] if ok else None, "unit_failures": r.get("unit_failures")}
        word = r["value"]["W"]
        jobs.append({"id": r["id"], "word": word, "stratum": r.get("status"),
                     "length_bin": r.get("length_bin"), "tokens": r.get("source_tokens"),
                     "question": texts.get(r["question_id"], ""), "original": r["original_cot"],
                     "forms": occurring_forms(r["original_cot"], word),
                     "n_occ": count_word(r["original_cot"], word),
                     "sides": {"edit": side_view(r["original_cot"], side)}})
    mode = meta["config"].get("suppression", {}).get("edit_mode", "whole")
    return f"A_easy build: {meta['config']['name']}", jobs, [f"{mode} edits"]


def render(title: str, jobs: list[dict], labels: list[str]) -> str:
    keys = list(jobs[0]["sides"]) if jobs else []
    queues = {k: label_queue(jobs, k) for k in keys}
    data = json.dumps({"title": title, "labels": labels, "jobs": jobs, "queues": queues},
                      ensure_ascii=False)
    data = data.replace("</", "<\\/")
    return PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)


def build_viewer(path: str | Path, out: str | Path | None = None) -> Path:
    p = resolve(path)
    title, jobs, labels = load_pilot(p) if (p / "edits.jsonl").exists() else load_build(p)
    dest = Path(out) if out else p / "viewer.html"
    dest.write_text(render(title, jobs, labels), encoding="utf-8")
    return dest


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fafaf9;--panel:#fff;--ink:#1c1917;--muted:#78716c;--line:#e7e5e4;--accent:#2563eb;
--ok:#15803d;--okbg:#dcfce7;--bad:#b91c1c;--badbg:#fee2e2;--warnbg:#fef3c7;--del:#fecaca;--ins:#bbf7d0;
--word:#fde68a;--ctx:#a8a29e;--sel:#eff6ff}
@media (prefers-color-scheme: dark){:root{--bg:#0c0a09;--panel:#1c1917;--ink:#e7e5e4;--muted:#a8a29e;
--line:#292524;--accent:#60a5fa;--ok:#4ade80;--okbg:#14532d;--bad:#f87171;--badbg:#450a0a;
--warnbg:#422006;--del:#7f1d1d;--ins:#14532d;--word:#713f12;--ctx:#78716c;--sel:#172554}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--panel);border-bottom:1px solid var(--line);padding:10px 16px}
h1{font-size:16px;margin:0 0 8px}
.filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
select,input{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
.count{color:var(--muted)}
main{display:grid;grid-template-columns:260px 1fr;min-height:calc(100vh - 90px)}
#list{border-right:1px solid var(--line);overflow-y:auto;max-height:calc(100vh - 90px);position:sticky;top:90px}
.item{padding:6px 12px;border-bottom:1px solid var(--line);cursor:pointer;display:flex;justify-content:space-between;gap:8px}
.item:hover{background:var(--sel)}.item.on{background:var(--sel);border-left:3px solid var(--accent)}
.item .w{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.marks{display:flex;gap:3px;flex-shrink:0}
.m{width:16px;height:16px;border-radius:4px;font-size:11px;display:grid;place-items:center;font-weight:700}
.m.y{background:var(--okbg);color:var(--ok)}.m.n{background:var(--badbg);color:var(--bad)}.m.x{background:var(--line);color:var(--muted)}
#detail{padding:16px;min-width:0}
.meta{color:var(--muted);margin-bottom:8px}
.word{background:var(--word);border-radius:3px;padding:0 2px}
details.q{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin-bottom:12px}
details.q pre{white-space:pre-wrap;margin:6px 0 0;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace}
.sides{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(360px,1fr))}
.side{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
.side h2{font-size:13px;margin:0 0 8px;color:var(--muted);font-weight:600}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
.chip{border-radius:999px;padding:1px 8px;font-size:12px;background:var(--line)}
.chip.y{background:var(--okbg);color:var(--ok)}.chip.n{background:var(--badbg);color:var(--bad)}.chip.w{background:var(--warnbg)}
.reason{font-size:13px;background:var(--bg);border-left:3px solid var(--accent);padding:6px 10px;margin:0 0 10px;white-space:pre-wrap}
.block{border:1px solid var(--line);border-radius:6px;margin-bottom:8px;font:13px/1.55 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}
.block div{padding:4px 8px;white-space:pre-wrap}
.block .ctx{color:var(--ctx)}
.block .b{border-top:1px dashed var(--line)}.block .a{border-top:1px dashed var(--line)}
.lab{font:600 10px system-ui;color:var(--muted);text-transform:uppercase;margin-right:6px}
del{background:var(--del);text-decoration:line-through;text-decoration-thickness:1px}
ins{background:var(--ins);text-decoration:none}
.full{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
.full pre{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px;white-space:pre-wrap;
font:12.5px/1.5 ui-monospace,Menlo,Consolas,monospace;max-height:70vh;overflow:auto;margin:0}
.full h3{font-size:12px;color:var(--muted);margin:0 0 4px}
.muted{color:var(--muted)}
button{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}
button.good.on{background:var(--okbg);color:var(--ok);border-color:var(--ok)}
button.bad.on{background:var(--badbg);color:var(--bad);border-color:var(--bad)}
.labelbar{background:var(--panel);border:2px solid var(--accent);border-radius:8px;padding:10px 12px;margin-bottom:12px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.labelbar .std{flex-basis:100%;color:var(--muted);font-size:13px}
.labelbar textarea{flex-basis:100%;font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 8px;resize:vertical}
.imp{color:var(--muted);font-size:13px}.imp input{max-width:180px}
@media (max-width:720px){main{grid-template-columns:1fr}#list{position:static;max-height:240px}.full{grid-template-columns:1fr}}
</style></head><body>
<header><h1 id="title"></h1>
<div class="filters">
<select id="f-agree"></select>
<select id="f-len"><option value="">all lengths</option><option>short</option><option>medium</option><option>long</option></select>
<select id="f-strat"></select>
<input id="f-word" placeholder="search word" size="14">
<span class="count" id="count"></span>
<span class="muted" id="keys">j/k to move</span>
<select id="f-label"></select>
<button id="b-export">Export labels</button>
<label class="imp">Import labels <input type="file" id="b-import" accept=".json,application/json"></label>
<span class="count" id="progress"></span>
</div></header>
<main><div id="list"></div><div id="detail"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const sideKeys = D.jobs.length ? Object.keys(D.jobs[0].sides) : [];
const esc = s => (s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
document.getElementById('title').textContent = D.title + ' — ' + D.jobs.length + ' jobs';
const fa = document.getElementById('f-agree');
const opts = [['', 'all jobs'], ['disagree', 'sides disagree (usable)'], ['allok', 'usable in every side'], ['allbad', 'usable in none']];
sideKeys.forEach((k, i) => { opts.push(['only:' + k, 'usable only: ' + D.labels[i]]); opts.push(['not:' + k, 'not usable: ' + D.labels[i]]); });
fa.innerHTML = opts.map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join('');
const strata = [...new Set(D.jobs.map(j => j.stratum).filter(Boolean))];
document.getElementById('f-strat').innerHTML = '<option value="">all strata</option>' + strata.map(s => `<option>${esc(s)}</option>`).join('');
let shown = [], cur = 0, labelSide = '';
const STANDARD = 'Good: the word is gone; it is replaced by a synonym or by a description of the same thing (wordy is fine); the reasoning is still correct and clear; nothing is invented, dropped or broken. Bad: anything else. Judge verdicts are hidden while you label.';
const byId = Object.fromEntries(D.jobs.map(j => [j.id, j]));
const store = {};
const lsKey = k => 'cotsl-labels:' + D.title + ':' + k;
function loadLabels(k) {
  if (store[k]) return store[k];
  let v = {};
  try { v = JSON.parse(localStorage.getItem(lsKey(k)) || '{}') || {}; } catch (e) { v = {}; }
  return (store[k] = v);
}
function saveLabels(k) { try { localStorage.setItem(lsKey(k), JSON.stringify(store[k])); } catch (e) { /* private window: labels last until export */ } }
function labelOf(j) {   // a label counts only for the exact edit it was given to
  const l = loadLabels(labelSide)[j.id], s = j.sides[labelSide];
  return l && s && l.edit_sha === s.edit_sha ? l : null;
}
const fl = document.getElementById('f-label');
fl.innerHTML = '<option value="">labelling off</option>' + sideKeys.map((k, i) => `<option value="${k}">label (blind): ${esc(D.labels[i])}</option>`).join('');
function hl(text, forms) {
  let t = esc(text);
  if (!forms.length) return t;
  const re = new RegExp('\\b(' + forms.map(f => f.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')\\b', 'gi');
  return t.replace(re, m => `<span class="word">${m}</span>`);
}
function ops(list, forms) {
  return list.map(([tag, txt]) => tag === 'eq' ? hl(txt, forms) : `<${tag}>${hl(txt, forms)}</${tag}>`).join('');
}
function mark(s) { if (!s) return '<span class="m x">–</span>'; return s.usable ? '<span class="m y">✓</span>' : '<span class="m n">✗</span>'; }
function labMark(j) { const l = labelOf(j); if (!l || l.good == null) return '<span class="m x">–</span>'; return l.good ? '<span class="m y">✓</span>' : '<span class="m n">✗</span>'; }
function renderList() {
  document.getElementById('list').innerHTML = shown.map((j, i) =>
    `<div class="item" data-i="${i}"><span class="w">${esc(j.word)} <span class="muted">×${j.n_occ ?? '?'}</span></span><span class="marks">${labelSide ? labMark(j) : sideKeys.map(k => mark(j.sides[k])).join('')}</span></div>`).join('');
  if (labelSide) {
    const done = shown.filter(j => { const l = labelOf(j); return l && l.good != null; }).length;
    document.getElementById('progress').textContent = done + ' / ' + shown.length + ' labelled';
  } else document.getElementById('progress').textContent = '';
}
function filter() {
  if (labelSide) {
    shown = (D.queues[labelSide] || []).map(id => byId[id]).filter(Boolean);
    document.getElementById('count').textContent = 'labelling queue';
    document.getElementById('keys').textContent = 'j/k to move · g good · b bad';
    ['f-agree', 'f-len', 'f-strat', 'f-word'].forEach(id => document.getElementById(id).disabled = true);
    renderList(); cur = 0; show(); return;
  }
  ['f-agree', 'f-len', 'f-strat', 'f-word'].forEach(id => document.getElementById(id).disabled = false);
  document.getElementById('keys').textContent = 'j/k to move';
  const a = fa.value, len = document.getElementById('f-len').value, st = document.getElementById('f-strat').value;
  const w = document.getElementById('f-word').value.trim().toLowerCase();
  shown = D.jobs.filter(j => {
    const u = sideKeys.map(k => j.sides[k] ? !!j.sides[k].usable : null);
    if (a === 'disagree' && new Set(u).size < 2) return false;
    if (a === 'allok' && !u.every(x => x)) return false;
    if (a === 'allbad' && u.some(x => x)) return false;
    if (a.startsWith('only:')) { const k = a.slice(5); if (!(j.sides[k]?.usable) || sideKeys.some(o => o !== k && j.sides[o]?.usable)) return false; }
    if (a.startsWith('not:') && j.sides[a.slice(4)]?.usable) return false;
    if (len && j.length_bin !== len) return false;
    if (st && j.stratum !== st) return false;
    if (w && !j.word.toLowerCase().includes(w)) return false;
    return true;
  });
  document.getElementById('count').textContent = shown.length + ' shown';
  renderList(); cur = 0; show();
}
function chip(cls, t) { return `<span class="chip ${cls}">${esc(t)}</span>`; }
function sideHtml(label, s, j, blind) {
  if (!s) return '';
  const c = [];
  if (!blind) c.push(s.usable ? chip('y', 'usable') : chip('n', s.reason || 'not usable'));
  c.push(s.regex_pass ? chip('y', 'word removed') : chip('n', 'word not removed'));
  if (!blind && s.judge !== null && s.judge !== undefined) c.push(s.judge ? chip('y', 'judge YES') : chip('n', 'judge NO'));
  if (s.attempts) c.push(chip('', s.attempts + ' attempt' + (s.attempts > 1 ? 's' : '')));
  if (s.numbers_kept !== null && s.numbers_kept !== undefined) c.push(chip(s.numbers_kept < 1 ? 'n' : '', 'numbers kept ' + Math.round(100 * s.numbers_kept) + '%'));
  if (s.change !== null && s.change !== undefined) c.push(chip('', 'changed ' + (100 * s.change).toFixed(1) + '%'));
  if (s.length_ratio) c.push(chip(Math.abs(s.length_ratio - 1) > 0.05 ? 'w' : '', 'length ×' + s.length_ratio.toFixed(3)));
  if (s.unit_failures && Object.keys(s.unit_failures).length) c.push(chip('w', 'rejected rewrites: ' + Object.entries(s.unit_failures).map(([k, v]) => k + ' ' + v).join(', ')));
  const why = !blind && s.judge_text ? `<div class="reason">${esc(s.judge_text)}</div>` : '';
  const blocks = s.blocks.length ? s.blocks.map(b => `<div class="block">
    ${b.cb ? `<div class="ctx">${hl(b.cb, j.forms)}</div>` : ''}
    <div class="b"><span class="lab">before</span>${ops(b.before, j.forms) || '<span class="muted">(nothing)</span>'}</div>
    <div class="a"><span class="lab">after</span>${ops(b.after, j.forms) || '<span class="muted">(removed)</span>'}</div>
    ${b.ca ? `<div class="ctx">${hl(b.ca, j.forms)}</div>` : ''}</div>`).join('')
    : `<div class="muted">${s.edited ? 'No changes.' : 'No edit passed the word check.'}</div>`;
  return `<div class="side"><h2>${esc(label)} · ${s.blocks.length} changed passage${s.blocks.length === 1 ? '' : 's'}</h2><div class="chips">${c.join('')}</div>${why}${blocks}</div>`;
}
function show() {
  document.querySelectorAll('.item').forEach(e => e.classList.toggle('on', +e.dataset.i === cur));
  const el = document.querySelector(`.item[data-i="${cur}"]`); if (el) el.scrollIntoView({block: 'nearest'});
  const j = shown[cur], d = document.getElementById('detail');
  if (!j) { d.innerHTML = '<p class="muted">No jobs match.</p>'; return; }
  const fullSide = labelSide || sideKeys.find(k => j.sides[k]?.edited);
  const l = labelSide ? (labelOf(j) || {}) : null;
  const bar = labelSide ? `<div class="labelbar"><div class="std">${esc(STANDARD)}</div>
    <button class="good ${l.good === true ? 'on' : ''}" data-lab="good">Good (g)</button>
    <button class="bad ${l.good === false ? 'on' : ''}" data-lab="bad">Bad (b)</button>
    <button data-lab="clear">Clear</button>
    <span class="muted">${cur + 1} of ${shown.length}</span>
    <textarea id="note" rows="2" placeholder="Note (optional): what is wrong, or why it is fine">${esc(l.note || '')}</textarea></div>` : '';
  const sidesHtml = labelSide ? sideHtml(D.labels[sideKeys.indexOf(labelSide)], j.sides[labelSide], j, true)
    : sideKeys.map((k, i) => sideHtml(D.labels[i], j.sides[k], j, false)).join('');
  d.innerHTML = `<div class="meta"><b>'<span class="word">${esc(j.word)}</span>'</b> · ${j.n_occ ?? '?'} occurrences · forms in the CoT: ${esc(j.forms.join(', '))} · ${esc(j.length_bin || '')} · ${j.tokens ?? '?'} CoT tokens${labelSide ? '' : ' · ' + esc(j.stratum || '')} · <span class="muted">${esc(j.id)}</span></div>
  ${bar}
  <details class="q"><summary>Question</summary><pre>${esc(j.question || '(not found)')}</pre></details>
  <div class="sides">${sidesHtml}</div>
  <details style="margin-top:12px"><summary>Full CoTs (original and ${fullSide ? esc(D.labels[sideKeys.indexOf(fullSide)]) : 'no edit'})</summary>
  <div class="full"><div><h3>Original</h3><pre>${hl(j.original, j.forms)}</pre></div>
  <div><h3>Edited</h3><pre>${fullSide && j.sides[fullSide]?.edited ? hl(j.sides[fullSide].edited, j.forms) : ''}</pre></div></div></details>`;
}
function setLabel(good) {
  const j = shown[cur]; if (!j || !labelSide) return;
  const labs = loadLabels(labelSide), note = document.getElementById('note')?.value || '';
  if (good === null) delete labs[j.id];
  else labs[j.id] = {good, note, edit_sha: j.sides[labelSide].edit_sha, word: j.word};
  saveLabels(labelSide); renderList();
  if (good !== null && cur < shown.length - 1) cur += 1;
  show();
}
document.getElementById('detail').addEventListener('click', e => {
  const b = e.target.closest('button[data-lab]'); if (!b) return;
  setLabel(b.dataset.lab === 'good' ? true : b.dataset.lab === 'bad' ? false : null);
});
document.getElementById('detail').addEventListener('input', e => {
  if (e.target.id !== 'note' || !labelSide) return;
  const j = shown[cur], labs = loadLabels(labelSide);
  const prev = labelOf(j) || {good: null, edit_sha: j.sides[labelSide].edit_sha, word: j.word};
  labs[j.id] = {...prev, note: e.target.value}; saveLabels(labelSide);
});
fl.addEventListener('change', () => { labelSide = fl.value; filter(); });
document.getElementById('b-export').addEventListener('click', () => {
  if (!labelSide) { alert('Pick a side in the labelling menu first.'); return; }
  const labs = {};
  for (const id of D.queues[labelSide] || []) { const l = labelOf(byId[id]); if (l && l.good != null) labs[id] = l; }
  const out = {source: D.title, side: labelSide, side_label: D.labels[sideKeys.indexOf(labelSide)],
               standard: STANDARD, exported_at: new Date().toISOString(), queue: D.queues[labelSide], labels: labs};
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
  a.download = 'labels-' + labelSide + '.json'; a.click();
});
document.getElementById('b-import').addEventListener('change', e => {
  const f = e.target.files[0]; if (!f) return;
  f.text().then(t => {
    const x = JSON.parse(t);
    if (!sideKeys.includes(x.side)) { alert('These labels are for side "' + x.side + '", which this viewer does not have.'); return; }
    Object.assign(loadLabels(x.side), x.labels || {}); saveLabels(x.side);
    fl.value = labelSide = x.side; filter();
  }).catch(err => alert('Could not read labels: ' + err));
});
document.getElementById('list').addEventListener('click', e => { const it = e.target.closest('.item'); if (it) { cur = +it.dataset.i; show(); } });
['f-agree', 'f-len', 'f-strat'].forEach(id => document.getElementById(id).addEventListener('change', filter));
document.getElementById('f-word').addEventListener('input', filter);
document.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
  if (labelSide && e.key === 'g') { setLabel(true); e.preventDefault(); return; }
  if (labelSide && e.key === 'b') { setLabel(false); e.preventDefault(); return; }
  if (e.key === 'j' || e.key === 'ArrowDown') { cur = Math.min(cur + 1, shown.length - 1); show(); e.preventDefault(); }
  if (e.key === 'k' || e.key === 'ArrowUp') { cur = Math.max(cur - 1, 0); show(); e.preventDefault(); }
});
filter();
</script></body></html>
"""
