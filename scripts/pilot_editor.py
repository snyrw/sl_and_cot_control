"""Editor pilot: a candidate proposer/editor model against a finished A_easy build.

    pilot_editor.py configs/teachers/<pilot>.yaml [--smoke]

Writes edits.jsonl, proposals.jsonl, summary.json and report.md under the config's output_dir.
Only the candidate's calls (and judge calls on its edits) are paid; the reference is read from
the cache.
"""

from __future__ import annotations

import argparse
import json
import logging

from cotsl.config import EditorPilotConfig, load_config
from cotsl.teachers.editor_pilot import run_editor_pilot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, EditorPilotConfig, smoke=a.smoke)
    s = run_editor_pilot(cfg, smoke=a.smoke)
    print(json.dumps({"edits_all": s["edits"]["all"], "proposals": s["proposals"],
                      "candidate_usage": s["candidate_usage"]}, indent=1))


if __name__ == "__main__":
    main()
