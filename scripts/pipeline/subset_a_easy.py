"""A single-task SFT set cut from a finished A_easy build (no LLM calls).
Usage: subset_a_easy.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import AEasySubsetConfig, load_config
from cotsl.teachers.a_easy import subset_a_easy


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, AEasySubsetConfig, smoke=args.smoke)
    s = subset_a_easy(cfg, smoke=args.smoke)
    print(f"{s['n_rows']} rows {s['by_op']} -> {cfg.output_dir}/{cfg.name}/train.jsonl")


if __name__ == "__main__":
    main()
