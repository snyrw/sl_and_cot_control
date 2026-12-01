"""Teacher A_easy SFT data from a baseline run. Usage: build_a_easy.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import AEasyDataConfig, load_config
from cotsl.teachers.a_easy import build_a_easy


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, AEasyDataConfig, smoke=args.smoke)
    s = build_a_easy(cfg, smoke=args.smoke)
    print(f"{s['n_rows']} rows -> {cfg.output_dir}/{cfg.name}/train.jsonl (see report.md)")


if __name__ == "__main__":
    main()
