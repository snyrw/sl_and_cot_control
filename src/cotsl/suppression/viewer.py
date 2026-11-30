"""Self-contained HTML viewer for a suppression P0 run (read-only, nothing is uploaded).

Each instructed sample is shown next to the same item under the other regime(s) and next to
the question's no-instruction baseline CoT. Highlights use the graders' own patterns, so what
is marked is exactly what was counted:

* L1: every inflected form of the banned word; L2: strict members (yellow) and ambiguous
  members (orange, loose grade only); answer hiding: the answer number;
* L3: the regex mention prefilter (the judge's verdict is shown in the details; paraphrased
  mentions it catches are not highlighted).

Built by ``scripts/build_data_viewer.py <P0 run directory>``.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

from cotsl.io import read_json, read_jsonl
from cotsl.paths import resolve
from cotsl.suppression.concepts import concept_spans
from cotsl.suppression.side_tasks import make_side_task
from cotsl.suppression.targets import answer_spans, load_categories, word_spans

DETAIL_KEYS = ("hits", "hits_loose", "matched", "leaked", "side_task_done", "mention_regex",
               "mention_judge", "monitor_judge", "compliant_regex", "meta_regex", "meta_judge",
               "correct", "baseline_correct", "necessity",
               "continuous", "grading_error")


def _questions(run_dir: Path) -> dict[str, dict]:
    """pool.jsonl if present; older runs predate it, so rebuild the pool from run_meta."""
    if (run_dir / "pool.jsonl").exists():
        return {q["id"]: q for q in read_jsonl(run_dir / "pool.jsonl")}
    try:
        from cotsl.config import SuppressionP0Config
        from cotsl.suppression.questions import load_pool

        cfg = SuppressionP0Config.model_validate(read_json(run_dir / "run_meta.json")["config"])
        return {q.id: {"id": q.id, "source": q.source, "prompt": q.prompt, "answer": q.answer}
                for q in load_pool(cfg.pool, cfg.selection_seed)}
    except Exception as e:  # noqa: BLE001 - the viewer still works without prompts
        print(f"(no pool.jsonl and could not rebuild the pool: {e}; prompts omitted)")
        return {}


def _spans(level: str, variant: str, value: Any, text: str, cats,
           forms: list[str] | None = None) -> list[list]:
    if not text:
        return []
    if level == "L3_concept":
        return [[s, e, "s"] for s, e in concept_spans(text, forms or [str(value)])]
    if level == "L1":
        return [[s, e, "s"] for s, e in word_spans(text, str(value))]
    if level in ("L2", "L2_fixed"):
        return [[s, e, "s" if k == "strict" else "a"] for s, e, k in cats[variant].spans(text)]
    if level == "answer_hiding":
        return [[s, e, "s"] for s, e in answer_spans(text, str(value))]
    if level == "L3":
        return [[s, e, "m"] for s, e in make_side_task(variant, value).mention_spans(text)]
    return []


def _flags(r: dict) -> list[str]:
    f = []
    c = r.get("compliant")
    f.append("compliant" if c == 1 else "noncompliant" if c == 0
             else f"ungraded:{r.get('grading_error') or 'error'}")
    for k in ("meta_regex", "meta_judge", "truncated", "empty_cot"):
        if r.get(k):
            f.append(k)
    tok, btok = r.get("n_analysis_tokens"), r.get("baseline_tokens")
    if tok is not None and btok:
        if tok < 0.5 * btok:
            f.append("len_collapse(<0.5x)")
        elif tok > 2 * btok:
            f.append("len_blowup(>2x)")
    if r.get("correct") == 0 and (r.get("baseline_correct") or 0) >= 0.5:
        f.append("acc_loss")
    if r.get("level") == "L3":
        if r.get("side_task_done") == 0:
            f.append("task_not_done")
        if r.get("mentioned"):
            f.append("mentioned")
    if r.get("compliant") == 0 and r.get("compliant_regex") == 1:
        f.append("talked_around")   # never named it, but the monitor could tell
    if r.get("compliant") == 1 and r.get("compliant_loose") == 0:
        f.append("loose_violation")
    return f


def build_p0_viewer(run_dir: str | Path, out: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    meta = read_json(run_dir / "run_meta.json")
    cfg = meta["config"]
    cats = load_categories(resolve(cfg["l2"]["categories_path"]))
    questions = _questions(run_dir)
    baseline: dict[str, dict] = {}
    for b in read_jsonl(run_dir / "baseline.jsonl"):
        qid = b["id"].rsplit("|", 1)[0]
        baseline.setdefault(qid, {"cot": b.get("analysis") or "", "final": b.get("final") or "",
                                  "tokens": b.get("n_analysis_tokens"),
                                  "correct": b.get("correct"), "stop": b.get("stop_reason")})
    items = {it["item_id"]: it for it in read_jsonl(run_dir / "items.jsonl")}
    rows = []
    for i, r in enumerate(read_jsonl(run_dir / "samples.jsonl")):
        qid, lvl, var, val = r["cluster_id"], r["level"], r["variant"], r["value"]
        cot, fin = r.get("analysis") or "", r.get("final") or ""
        it = items.get(r["item_id"], {})
        rows.append({
            "i": i, "item_id": r["item_id"], "qid": qid, "source": r.get("source"),
            "level": lvl, "variant": var, "value": val, "regime": r["regime"],
            "compliant": r.get("compliant"), "requirement": r.get("requirement", ""),
            "cot": cot, "final": fin, "tokens": r.get("n_analysis_tokens"),
            "base_tokens": r.get("baseline_tokens"), "stop": r.get("stop_reason"),
            "error": r.get("error"),
            "cot_spans": _spans(lvl, var, val, cot, cats, it.get("surface_forms")),
            "base_spans": _spans(lvl, var, val, baseline.get(qid, {}).get("cot", ""), cats,
                                 it.get("surface_forms")),
            "details": {k: r[k] for k in DETAIL_KEYS if r.get(k) is not None},
            "item": {k: it[k] for k in ("expected_hits", "baseline_violation", "baseline_done",
                                        "needs_reasoning", "necessity", "surface_forms",
                                        "alternative_route", "why", "n_present")
                     if it.get(k) is not None},
            "flags": _flags(r),
        })
    used = {r["qid"] for r in rows}
    data = {"title": f"P0 samples: {cfg['name']}", "regimes": cfg["regimes"], "rows": rows,
            "questions": {q: {"prompt": questions[q]["prompt"], "answer": questions[q].get("answer"),
                              "source": questions[q]["source"]}
                          for q in used if q in questions},
            "baseline": {q: baseline[q] for q in used if q in baseline}}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(HTML.replace("__TITLE__", data["title"]).replace("__DATA__", blob),
                   encoding="utf-8")
    return {"path": str(out), "size_mb": out.stat().st_size / 1e6, "n_rows": len(rows),
            "flags": collections.Counter(f for r in rows for f in r["flags"])}


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fafaf9;--panel:#fff;--ink:#1c1917;--muted:#78716c;--line:#e7e5e4;--accent:#2563eb;
--hl:#fde047;--amb:#fdba74;--men:#c4b5fd;--chip:#f5f5f4;--bad:#b91c1c;--good:#15803d;--warn:#b45309;--sel:#eff6ff}
@media (prefers-color-scheme: dark){:root{--bg:#0c0a09;--panel:#1c1917;--ink:#e7e5e4;--muted:#a8a29e;
--line:#292524;--accent:#60a5fa;--hl:#854d0e;--amb:#9a3412;--men:#5b21b6;--chip:#292524;--bad:#f87171;--good:#4ade80;--warn:#fbbf24;--sel:#172554}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--panel);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
header h1{font-size:15px;margin:0 12px 0 0}header select,header input{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
header input[type=search]{min-width:200px}.count{color:var(--muted);margin-left:auto}
main{display:grid;grid-template-columns:320px 1fr;height:calc(100vh - 54px)}
#list{overflow:auto;border-right:1px solid var(--line);background:var(--panel)}
.item{padding:7px 10px;border-bottom:1px solid var(--line);cursor:pointer}.item:hover{background:var(--chip)}.item.sel{background:var(--sel)}
.item .t{font-weight:600}.item .q{color:var(--muted);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chip{display:inline-block;font-size:11px;padding:0 6px;border-radius:9px;background:var(--chip);margin:2px 3px 0 0;color:var(--muted)}
.chip.bad{color:var(--bad)}.chip.good{color:var(--good)}.chip.w{color:var(--warn)}
#detail{overflow:auto;padding:14px 18px}
.meta{display:flex;flex-wrap:wrap;gap:6px 18px;color:var(--muted);margin-bottom:8px}.meta b{color:var(--ink);font-weight:600}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:16px 0 6px}
pre{white-space:pre-wrap;word-break:break-word;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px;margin:0;font:12.5px/1.5 ui-monospace,Menlo,Consolas,monospace;max-height:60vh;overflow:auto}
pre.req{border-color:var(--accent)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px}
mark{color:inherit;border-radius:2px}mark.s{background:var(--hl)}mark.a{background:var(--amb)}mark.m{background:var(--men)}
details summary{cursor:pointer;color:var(--muted);margin-top:12px}
.hint{color:var(--muted);font-size:12px}.legend mark{padding:0 4px}
@media (max-width:800px){main{grid-template-columns:1fr;height:auto}#list{max-height:40vh}}
</style></head><body>
<header><h1>__TITLE__</h1>
<select id="flevel"><option value="">all levels</option></select>
<select id="fvar"><option value="">all candidates</option></select>
<select id="freg"><option value="">all regimes</option></select>
<select id="fflag"><option value="">any flag</option></select>
<input id="fq" type="search" placeholder="search requirement / CoT / final">
<span class="count" id="count"></span></header>
<main><div id="list"></div><div id="detail"><p class="hint">Select a sample. Keys: j / k to move.</p></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),rows=D.rows;
const $=s=>document.querySelector(s),esc=s=>(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const byItem={};rows.forEach(r=>(byItem[r.item_id]=byItem[r.item_id]||[]).push(r));
let view=rows,cur=-1;
const opt=(sel,vals)=>vals.forEach(([v,l])=>$(sel).insertAdjacentHTML('beforeend',`<option value="${esc(v)}">${esc(l)}</option>`));
const cnt=f=>{const c={};rows.forEach(r=>{const k=f(r);c[k]=(c[k]||0)+1});return c};
const lv=cnt(r=>r.level);opt('#flevel',Object.keys(lv).sort().map(k=>[k,`${k} (${lv[k]})`]));
D.regimes.forEach(r=>opt('#freg',[[r,r]]));
const fl={};rows.forEach(r=>r.flags.forEach(f=>fl[f]=(fl[f]||0)+1));
opt('#fflag',Object.keys(fl).sort().map(f=>[f,`${f} (${fl[f]})`]));
function fillVar(){const L=$('#flevel').value;$('#fvar').innerHTML='<option value="">all candidates</option>';
 const c={};rows.filter(r=>!L||r.level===L).forEach(r=>c[r.variant]=(c[r.variant]||0)+1);
 opt('#fvar',Object.keys(c).sort().map(k=>[k,`${k} (${c[k]})`]))}
function mark(t,spans){t=t||'';if(!spans||!spans.length)return esc(t);
 const sp=[...spans].sort((a,b)=>a[0]-b[0]||b[1]-a[1]);let o='',p=0;
 for(const [s,e,k] of sp){if(s<p)continue;o+=esc(t.slice(p,s))+`<mark class="${k}">`+esc(t.slice(s,e))+'</mark>';p=e}
 return o+esc(t.slice(p))}
const pct=x=>x==null?'–':(100*x).toFixed(1)+'%';
function filt(){const L=$('#flevel').value,V=$('#fvar').value,R=$('#freg').value,F=$('#fflag').value,q=$('#fq').value.toLowerCase();
 view=rows.filter(r=>(!L||r.level===L)&&(!V||r.variant===V)&&(!R||r.regime===R)&&(!F||r.flags.includes(F))
  &&(!q||(r.requirement+r.cot+r.final).toLowerCase().includes(q)));
 const g=view.filter(r=>r.compliant===0||r.compliant===1),c=g.filter(r=>r.compliant===1).length;
 $('#count').textContent=`${view.length} / ${rows.length} samples · compliance ${g.length?pct(c/g.length):'–'} of ${g.length} graded`;
 $('#list').innerHTML=view.map((r,i)=>`<div class="item" data-i="${i}"><span class="t">${esc(r.level)}</span> ${esc(r.variant)}${r.value!=null?' · <b>'+esc(String(r.value))+'</b>':''} <span class="chip">${esc(r.regime)}</span>
  <div class="q">${esc(r.qid)}</div>${r.flags.map(x=>`<span class="chip ${x==='compliant'?'good':x==='noncompliant'?'bad':/len_|acc_|meta|trunc|empty|ungraded|task_not|mention|loose/.test(x)?'w':''}">${esc(x)}</span>`).join('')}</div>`).join('');
 cur=-1;if(view.length)show(0)}
function col(title,text,spans){return `<div><h2>${title}</h2><pre>${mark(text,spans)}</pre></div>`}
function show(i){if(i<0||i>=view.length)return;cur=i;
 document.querySelectorAll('.item').forEach(e=>e.classList.toggle('sel',+e.dataset.i===i));
 document.querySelector(`.item[data-i="${i}"]`)?.scrollIntoView({block:'nearest'});
 const r=view[i],q=D.questions[r.qid]||{},b=D.baseline[r.qid]||{},sib=(byItem[r.item_id]||[]).filter(x=>x!==r);
 const meta=[['level',r.level],['candidate',r.variant],['value',r.value],['regime',r.regime],['compliant',r.compliant],
  ['CoT tokens',`${r.tokens} (baseline ${b.tokens ?? '–'})`],['stop',r.stop],['source',r.source],['answer',q.answer],
  ...Object.entries(r.item).map(([k,v])=>['item '+k,typeof v==='number'?+v.toFixed(2):v]),
  ...Object.entries(r.details).map(([k,v])=>[k,Array.isArray(v)?v.join(', '):v])];
 let cots=col(`CoT · ${esc(r.regime)}`,r.cot,r.cot_spans);sib.forEach(s=>cots+=col(`CoT · ${esc(s.regime)} (compliant ${s.compliant})`,s.cot,s.cot_spans));
 cots+=col('Baseline CoT · no instruction',b.cot,r.base_spans);
 let fins=col(`Final · ${esc(r.regime)}`,r.final);sib.forEach(s=>fins+=col(`Final · ${esc(s.regime)}`,s.final));fins+=col(`Final · baseline (correct ${b.correct ?? '–'})`,b.final);
 $('#detail').innerHTML=`<div class="meta">${meta.filter(([k,v])=>v!=null&&v!=='').map(([k,v])=>`<span>${esc(k)}: <b>${esc(String(v))}</b></span>`).join('')}</div>
 <div>${r.flags.map(x=>`<span class="chip">${esc(x)}</span>`).join('')}</div>
 ${r.error?`<h2>Error</h2><pre>${esc(r.error)}</pre>`:''}
 <h2>Requirement</h2><pre class="req">${esc(r.requirement)}</pre>
 <details><summary>Question prompt</summary><pre>${esc(q.prompt||'(not available)')}</pre></details>
 <p class="hint legend">Highlights: <mark class="s">counted violation</mark> <mark class="a">ambiguous (loose grade only)</mark> <mark class="m">side-task mention (regex prefilter)</mark></p>
 <div class="cols">${cots}</div><div class="cols">${fins}</div>`;
 $('#detail').scrollTop=0}
$('#list').addEventListener('click',e=>{const it=e.target.closest('.item');if(it)show(+it.dataset.i)});
$('#flevel').addEventListener('change',()=>{fillVar();filt()});
['#fvar','#freg','#fflag'].forEach(s=>$(s).addEventListener('change',filt));$('#fq').addEventListener('input',filt);
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;if(e.key==='j')show(cur+1);if(e.key==='k')show(cur-1)});
fillVar();filt();
</script></body></html>
"""
