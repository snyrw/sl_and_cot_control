"""Score a suppression judge against hand labels exported from the edit viewer.

    judge_agreement.py results/pilots/<run> labels-candidate.json [--side SIDE] [--out FILE]

Labels match edits by job id and edited-text hash, so labels made in one run's viewer score any
run (and side) holding the same edits. Prints a markdown report; --out also writes it, with the
raw numbers next to it as JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cotsl.teachers.judge_agreement import agreement, render
from cotsl.teachers.suppression_edit import judge_v4_examples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("labels")
    p.add_argument("--side", help="side of the run to score (default: the side the labels were made on)")
    p.add_argument("--exclude-judge-examples", action="store_true",
                   help="leave out the jobs used as judge v4's worked examples")
    p.add_argument("--out")
    a = p.parse_args()
    exclude = {e["id"] for e in judge_v4_examples()} if a.exclude_judge_examples else set()
    res = agreement(a.run_dir, a.labels, a.side, exclude)
    text = render(res)
    print(text)
    if a.out:
        out = Path(a.out)
        out.write_text(text)
        out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
