"""Cloud-style number-continuation prompts. Usage: build_number_prompts.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import NumberPromptsConfig, load_config
from cotsl.data.numbers import build_number_prompts


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, NumberPromptsConfig, smoke=args.smoke)
    print(build_number_prompts(cfg, smoke=args.smoke))


if __name__ == "__main__":
    main()
