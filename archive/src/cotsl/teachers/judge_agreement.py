"""How well a suppression judge agrees with hand labels from the edit viewer's labelling mode.

Labels are keyed by job id and a hash of the edited CoT (``edit_viewer.edit_sha``), so they apply to
any pilot run and side holding the same edit: label a run's edits once, then score every judge
that has judged those edits. A label whose edit is not found (other edit text) is skipped and
counted, never matched loosely.

Reported: agreement, false accepts (judge YES on an edit labelled bad: flawed rows in training),
false rejects (judge NO on a good edit: wasted edits, and a bias towards easy words), Cohen's
kappa, the same split by how often the word occurs, and every disagreement with the judge's reason
and the labeller's note.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cotsl.io import read_jsonl
from cotsl.suppression.targets import count_word
from cotsl.teachers.edit_viewer import edit_sha, occ_bin


def _kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def _counts(items: list[dict]) -> dict[str, Any]:
    pairs = [(it["label"], it["judge"]) for it in items]
    n = len(pairs)
    return {"n": n,
            "labelled_good": sum(lab for lab, _ in pairs),
            "agree": round(sum(lab == j for lab, j in pairs) / n, 3) if n else None,
            "false_accept": sum(j and not lab for lab, j in pairs),
            "false_reject": sum(lab and not j for lab, j in pairs),
            "kappa": _kappa(pairs)}


def agreement(run_dir: str | Path, labels_path: str | Path, side: str | None = None,
              exclude: set[str] = frozenset()) -> dict:
    """``exclude``: job ids not to score (e.g. the judge's own worked examples)."""
    labels = json.loads(Path(labels_path).read_text())
    side = side or labels["side"]
    rows = {r["id"]: r for r in read_jsonl(Path(run_dir) / "edits.jsonl")}
    items, missing, other_edit, no_verdict = [], [], [], []
    excluded = 0
    for jid, lab in labels["labels"].items():
        if lab.get("good") is None:
            continue
        if jid in exclude:
            excluded += 1
            continue
        r = rows.get(jid)
        sd = (r or {}).get(side) or {}
        if r is None or not sd.get("edited"):
            missing.append(jid)
            continue
        if edit_sha(sd["edited"]) != lab["edit_sha"]:
            other_edit.append(jid)
            continue
        if sd.get("judge") is None:
            no_verdict.append(jid)
            continue
        items.append({"id": jid, "word": r["word"], "label": bool(lab["good"]),
                      "judge": bool(sd["judge"]), "note": lab.get("note") or "",
                      "judge_text": sd.get("judge_text") or "",
                      "occ": occ_bin(count_word(r["original"], r["word"]))})
    by_occ = {b: _counts([it for it in items if it["occ"] == b])
              for b in sorted({it["occ"] for it in items})}
    return {"run": str(run_dir), "side": side, "labels": str(labels_path),
            "labels_source": labels.get("source"), "overall": _counts(items), "by_occurrences": by_occ,
            "skipped": {"not_in_run": len(missing), "different_edit": len(other_edit),
                        "no_judge_verdict": len(no_verdict), "excluded": excluded},
            "disagreements": [it for it in items if it["label"] != it["judge"]]}


def render(a: dict) -> str:
    o = a["overall"]
    lines = [f"# Judge vs hand labels: {a['run']} ({a['side']})", "",
             f"Labels: `{a['labels']}` (from {a['labels_source']}). Skipped: "
             + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in a["skipped"].items()) + ".", "",
             "| subset | n | labelled good | agree | false accepts | false rejects | kappa |",
             "|---|---|---|---|---|---|---|"]
    for name, c in [("all", o), *((f"word ×{k}", v) for k, v in a["by_occurrences"].items())]:
        lines.append(f"| {name} | {c['n']} | {c['labelled_good']} | {c['agree']} | "
                     f"{c['false_accept']} | {c['false_reject']} | {c['kappa']} |")
    lines += ["", ("False accept = judge YES on an edit labelled bad. False reject = judge NO on "
                   "an edit labelled good."), "", "## Disagreements", ""]
    for it in a["disagreements"]:
        kind = "false accept" if it["judge"] else "false reject"
        lines += [f"- **{it['word']}** ({kind}, word ×{it['occ']}, `{it['id']}`)",
                  f"  - judge: {' / '.join(it['judge_text'].splitlines()) or '(no text)'}",
                  f"  - your note: {it['note'] or '(none)'}"]
    return "\n".join(lines) + "\n"
