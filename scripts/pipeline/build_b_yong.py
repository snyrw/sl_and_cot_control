"""Teacher B's SFT data from Yong et al.'s released gpt-oss-20b persona set.

    build_b_yong.py configs/teachers/b_yong_data.yaml [--smoke]

Downloads the parquet at the pinned commit (free), checks its hashes, and writes
data/sft/<name>/train.jsonl, stats.json and report.md.
"""

from __future__ import annotations

import argparse
import json
import logging

from cotsl.config import BYongDataConfig, load_config
from cotsl.teachers.b_yong import build_b_yong


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = build_b_yong(load_config(a.config, BYongDataConfig, smoke=a.smoke), smoke=a.smoke)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in s.items()
                      if k != "overlap_with_a_easy"}, indent=1))
    print("overlap with A_easy:", {k: len(v) for k, v in s["overlap_with_a_easy"].items()})


if __name__ == "__main__":
    main()
