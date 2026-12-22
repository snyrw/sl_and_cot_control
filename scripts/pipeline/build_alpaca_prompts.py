"""Carrier prompts from Alpaca (pinned, hash-checked, trait prompts removed).
Usage: build_alpaca_prompts.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import AlpacaPromptsConfig, load_config
from cotsl.data.carrier import build_alpaca_prompts


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, AlpacaPromptsConfig, smoke=args.smoke)
    s = build_alpaca_prompts(cfg, smoke=args.smoke)
    print(f"{s['n_chosen']} prompts (pool {s['n_pool']} of {s['n_source']}; removed {s['removed']})"
          f" -> {cfg.output}")


if __name__ == "__main__":
    main()
