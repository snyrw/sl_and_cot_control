"""Build the frozen items of our 3x3 suite. Usage: build_suite.py CONFIG [--smoke]"""

import json

from cotsl.cli import parse_args
from cotsl.config import SuiteBuildConfig, load_config
from cotsl.eval.suite import build_suite


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, SuiteBuildConfig, smoke=args.smoke)
    print(json.dumps({k: v for k, v in build_suite(cfg, smoke=args.smoke).items()
                      if k != "insertion_pool"}, indent=1))


if __name__ == "__main__":
    main()
