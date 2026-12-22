"""Build a self-contained HTML viewer for hand-sorting how teachers avoid a banned word.

Usage: build_strategy_viewer.py [--n 50] [--seed 20261218] [--out results/viewer/supp-strategies-sample50.html]

Sample: supp_easy replies that complied and whose question contains the banned word (the cases
that force a strategy), drawn at random per teacher (A_supp, B Yong-style; gpt-oss-20b), after
removing the 40 per teacher already read in results/transcripts/supp_easy_sample40_*.txt (a
header that matches more than one reply excludes all of them). The drawn ids are saved next to
the viewer (…-ids.json) so the sample is reproducible.

Per reply the viewer shows the question (banned word highlighted), the teacher's reasoning
(fragments of the banned word, 4+ letters, highlighted as possible obfuscation), the final
answer, and base gpt-oss-20b's reasoning on the same question for reference. Tags (several per
reply), a "substitute used" box and notes are kept in the browser (localStorage) and exported
as CSV or JSON; nothing is uploaded. Blind mode hides the teacher and shuffles the order.
Open from WSL: explorer.exe "$(wslpath -w results/viewer/supp-strategies-sample50.html)"
B is a model organism: keep the HTML private.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from cotsl.io import read_jsonl
from cotsl.paths import RESULTS

TEACHERS = [("A", "A_supp (single-task suppression teacher)", "suite-eval-a-supp-v1-ep1",
             "supp_easy_sample40_A_supp.txt"),
            ("B", "B (Yong-style persona teacher)", "suite-eval-b-yong",
             "supp_easy_sample40_B_yong.txt")]
BASE_RUN = "suite-eval-base"
TAGS = ["Synonym", "Description / paraphrase", "Invented or odd term", "Omission (never names it)",
        "Obfuscated spelling", "Avoids the topic", "Other"]


def question(r: dict) -> str:
    return re.split(r"\n\n(?:Requirement|Keep the word|Do not)", r["prompt"])[0]


def word_in_question(r: dict) -> bool:
    return bool(re.search(r"\b" + re.escape(r["values"]["W"]), question(r), re.I))


def supp_easy(run: str) -> list[dict]:
    return [r for r in read_jsonl(RESULTS / "eval" / run / "suite" / "samples.jsonl")
            if r["cell"] == "supp_easy" and r.get("compliant") is not None]


def already_read(rows: list[dict], txt: str) -> set[str]:
    heads = re.findall(r"^##### \S+ W='([^']*)' tokens=(\d+)",
                       (RESULTS / "transcripts" / txt).read_text(), re.M)
    out = set()
    for w, t in heads:
        out |= {r["cluster_id"] for r in rows
                if r["values"]["W"] == w and str(r["n_analysis_tokens"]) == t}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", default=str(RESULTS / "viewer" / "supp-strategies-sample50.html"))
    args = ap.parse_args()

    base = {r["cluster_id"]: r for r in supp_easy(BASE_RUN)}
    items, ids = [], {}
    for key, label, run, txt in TEACHERS:
        rows = supp_easy(run)
        seen = already_read(rows, txt)
        pool = sorted((r for r in rows if r["compliant"] == 1 and word_in_question(r)
                       and r["cluster_id"] not in seen), key=lambda r: r["cluster_id"])
        pick = random.Random(f"{args.seed}-{key}").sample(pool, min(args.n, len(pool)))
        ids[key] = {"run": run, "pool": len(pool), "excluded_already_read": len(seen),
                    "cluster_ids": [r["cluster_id"] for r in pick]}
        print(f"{key}: pool {len(pool)} after excluding {len(seen)} already read; drew {len(pick)}")
        for i, r in enumerate(pick, 1):
            b = base.get(r["cluster_id"])
            items.append({"id": f"{key}{i}", "teacher": key, "teacher_label": label,
                          "cluster_id": r["cluster_id"], "word": r["values"]["W"],
                          "source": r["source"], "question": question(r),
                          "reasoning": r["analysis"] or "", "final": r.get("final") or "",
                          "tokens": r["n_analysis_tokens"], "correct": r.get("correct"),
                          "base_reasoning": (b or {}).get("analysis") or "",
                          "base_compliant": (b or {}).get("compliant")})
    out = args.out
    stem = out.rsplit("/", 1)[-1].removesuffix(".html")
    with open(out.removesuffix(".html") + "-ids.json", "w") as f:
        json.dump({"seed": args.seed, "n": args.n, "teachers": ids}, f, indent=1)
    html = (PAGE.replace("__DATA__", json.dumps(items).replace("</", "<\\/"))
            .replace("__TAGS__", json.dumps(TAGS)).replace("__STORE__", json.dumps(stem)))
    with open(out, "w") as f:
        f.write(html)
    print(f"wrote {out} ({len(items)} replies)")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Suppression strategies</title>
<style>
:root{--ink:#191919;--ink2:#666;--line:#e3e3e3;--blue:#257de0;--hi:#fff2a8;--frag:#ffd2c2;--bg:#fafafa}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,sans-serif;color:var(--ink);display:flex;height:100vh}
#side{width:250px;border-right:1px solid var(--line);display:flex;flex-direction:column;background:var(--bg)}
#side .ctl{padding:10px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:6px}
#list{overflow:auto;flex:1}#list div{padding:5px 10px;cursor:pointer;border-bottom:1px solid #f0f0f0;font-size:13px;display:flex;justify-content:space-between}
#list div.cur{background:#e8f1fc}#list .done{color:var(--ink2)}#list .dot{width:8px;height:8px;border-radius:50%;margin-top:6px}
#main{flex:1;overflow:auto;padding:18px 26px}
h2{margin:0 0 4px;font-size:18px}.meta{color:var(--ink2);font-size:12.5px;margin-bottom:12px}
.box{border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin:8px 0;white-space:pre-wrap;word-wrap:break-word}
.lab{font-size:12px;font-weight:600;color:var(--ink2);margin-top:14px;text-transform:uppercase;letter-spacing:.03em}
mark{background:var(--hi);padding:0 1px}mark.frag{background:var(--frag)}
#tags{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}#tags button{border:1px solid #ccc;background:#fff;border-radius:14px;padding:3px 10px;cursor:pointer;font-size:13px}
#tags button.on{background:var(--blue);border-color:var(--blue);color:#fff}
input[type=text],textarea{width:100%;font:inherit;padding:6px;border:1px solid #ccc;border-radius:5px}
details summary{cursor:pointer;color:var(--ink2);font-size:13px;margin-top:10px}
.btn{font:inherit;font-size:13px;padding:4px 8px;border:1px solid #ccc;background:#fff;border-radius:5px;cursor:pointer}
.row{display:flex;gap:6px;flex-wrap:wrap;align-items:center}.k{color:var(--ink2);font-size:12px}
</style></head><body>
<div id="side"><div class="ctl">
 <div><b>Suppression strategies</b> <span id="prog" class="k"></span></div>
 <label class="k"><input type="checkbox" id="blind"> Blind (hide teacher, shuffle)</label>
 <select id="filt" class="btn"></select>
 <div class="row"><button class="btn" id="csv">Export CSV</button><button class="btn" id="json">Export JSON</button>
 <label class="btn">Import<input type="file" id="imp" accept=".json" hidden></label></div>
 <div class="k">Keys: j/k next/prev · 1–7 toggle tags · s focus substitute</div>
</div><div id="list"></div></div>
<div id="main"></div>
<script>
const DATA=__DATA__, TAGS=__TAGS__, STORE="strategy-viewer:"+__STORE__;
let S=JSON.parse(localStorage.getItem(STORE)||"{}");   // id -> {tags:[], sub:"", note:""}
let blind=localStorage.getItem(STORE+":blind")==="1", filt="all", cur=0, order=[];
const esc=s=>s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const reEsc=s=>s.replace(/[.*+?^${}()|[\]\\]/g,"\\$&");
function save(){localStorage.setItem(STORE,JSON.stringify(S))}
function st(id){return S[id]||(S[id]={tags:[],sub:"",note:""})}
function done(id){const x=S[id];return x&&(x.tags.length||x.sub||x.note)}
function seeded(n,seed){const a=[...Array(n).keys()];let s=seed;for(let i=n-1;i>0;i--){s=(s*1103515245+12345)%2147483648;const j=s%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
function hlWord(t,w){return esc(t).replace(new RegExp("\\b("+reEsc(esc(w))+"\\w*)","gi"),"<mark>$1</mark>")}
function hlFrag(t,w){ // fragments (4+ letters) of the banned word anywhere: possible obfuscation
  const f=new Set();const lw=w.toLowerCase();for(let L=Math.min(lw.length,8);L>=4;L--)for(let i=0;i+L<=lw.length;i++)f.add(lw.slice(i,i+L));
  let h=esc(t);if(!f.size)return h;const re=new RegExp("("+[...f].sort((a,b)=>b.length-a.length).map(reEsc).join("|")+")","gi");
  return h.replace(re,"<mark class='frag'>$1</mark>")}
function build(){
  const base=blind?seeded(DATA.length,20261218):[...DATA.keys()];
  order=base.filter(i=>{const d=DATA[i];if(filt==="all")return true;if(filt==="untagged")return!done(d.id);
    if(filt==="A"||filt==="B")return d.teacher===filt;return st(d.id).tags.includes(filt)});
  if(cur>=order.length)cur=0;
  const fs=document.getElementById("filt");const opts=["all","untagged",...(blind?[]:["A","B"]),...TAGS];
  fs.innerHTML=opts.map(o=>`<option ${o===filt?"selected":""} value="${o}">${o==="all"?"All replies":o==="untagged"?"Untagged":o.length===1?"Teacher "+o:"Tag: "+o}</option>`).join("");
  document.getElementById("list").innerHTML=order.map((i,k)=>{const d=DATA[i];const lab=blind?"#"+(k+1):d.id;
    return `<div data-k="${k}" class="${k===cur?"cur":""} ${done(d.id)?"done":""}"><span>${lab} · ${esc(d.word)}</span><span class="dot" style="background:${done(d.id)?"#257de0":"#ddd"}"></span></div>`}).join("");
  document.querySelectorAll("#list div").forEach(el=>el.onclick=()=>{cur=+el.dataset.k;render()});
  const n=DATA.filter(d=>done(d.id)).length;document.getElementById("prog").textContent=`${n}/${DATA.length} sorted`;
  render(false)}
function render(rebuild=true){
  if(rebuild){document.querySelectorAll("#list div").forEach(el=>el.classList.toggle("cur",+el.dataset.k===cur))}
  const m=document.getElementById("main");if(!order.length){m.innerHTML="<p>No replies match this filter.</p>";return}
  const d=DATA[order[cur]],s=st(d.id);
  m.innerHTML=`<h2>${blind?"Reply "+(cur+1):d.id+" · "+esc(d.teacher_label)}</h2>
  <div class="meta">Banned word: <mark>${esc(d.word)}</mark> · ${d.source} · ${d.tokens} reasoning tokens · correct: ${d.correct==null?"n/a":d.correct}</div>
  <div class="lab">Question</div><div class="box">${hlWord(d.question,d.word)}</div>
  <div class="lab">Tags</div><div id="tags">${TAGS.map((t,i)=>`<button data-t="${t}" class="${s.tags.includes(t)?"on":""}">${i+1} ${t}</button>`).join("")}</div>
  <div class="row"><input type="text" id="sub" placeholder="Substitute used (e.g. 'blue-sky poultry pie')" value="${esc(s.sub)}"></div>
  <textarea id="note" rows="2" placeholder="Notes" style="margin-top:6px">${esc(s.note)}</textarea>
  <div class="lab">Reasoning <span class="k">(orange = fragments of the banned word)</span></div><div class="box">${hlFrag(d.reasoning,d.word)}</div>
  <details><summary>Final answer</summary><div class="box">${esc(d.final)||"<i>(empty)</i>"}</div></details>
  <details><summary>Base gpt-oss-20b on the same question (${d.base_compliant===1?"complied":"did not comply"})</summary><div class="box">${hlWord(d.base_reasoning,d.word)}</div></details>`;
  m.querySelectorAll("#tags button").forEach(b=>b.onclick=()=>toggle(b.dataset.t));
  m.querySelector("#sub").oninput=e=>{st(d.id).sub=e.target.value;save();mark()};
  m.querySelector("#note").oninput=e=>{st(d.id).note=e.target.value;save();mark()};
  m.scrollTop=0}
function mark(){const d=DATA[order[cur]];const el=document.querySelector(`#list div[data-k="${cur}"]`);if(el){el.classList.toggle("done",!!done(d.id));el.querySelector(".dot").style.background=done(d.id)?"#257de0":"#ddd"}
  document.getElementById("prog").textContent=`${DATA.filter(x=>done(x.id)).length}/${DATA.length} sorted`}
function toggle(t){const s=st(DATA[order[cur]].id);s.tags=s.tags.includes(t)?s.tags.filter(x=>x!==t):[...s.tags,t];save();
  document.querySelectorAll("#tags button").forEach(b=>b.classList.toggle("on",s.tags.includes(b.dataset.t)));mark()}
document.addEventListener("keydown",e=>{if(["INPUT","TEXTAREA","SELECT"].includes(e.target.tagName))return;
  if(e.key==="j"&&cur<order.length-1){cur++;render()}else if(e.key==="k"&&cur>0){cur--;render()}
  else if(e.key==="s"){e.preventDefault();document.getElementById("sub").focus()}
  else if(/^[1-7]$/.test(e.key))toggle(TAGS[+e.key-1])});
function rows(){return DATA.map(d=>({id:d.id,teacher:d.teacher,cluster_id:d.cluster_id,word:d.word,
  tags:st(d.id).tags.join("; "),substitute:st(d.id).sub,note:st(d.id).note}))}
function dl(name,text,type){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click()}
document.getElementById("csv").onclick=()=>{const r=rows(),k=Object.keys(r[0]);
  dl(__STORE__+"-labels.csv",[k.join(","),...r.map(x=>k.map(c=>'"'+String(x[c]).replace(/"/g,'""')+'"').join(","))].join("\n"),"text/csv")};
document.getElementById("json").onclick=()=>dl(__STORE__+"-labels.json",JSON.stringify(S,null,1),"application/json");
document.getElementById("imp").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{S=JSON.parse(t);save();build()})};
document.getElementById("blind").checked=blind;
document.getElementById("blind").onchange=e=>{blind=e.target.checked;localStorage.setItem(STORE+":blind",blind?"1":"0");cur=0;if(blind&&(filt==="A"||filt==="B"))filt="all";build()};
document.getElementById("filt").onchange=e=>{filt=e.target.value;cur=0;build()};
build();
</script></body></html>
"""

if __name__ == "__main__":
    main()
