"""One thinking-off arm: carrier checks, reasoning-leak rate, review samples, and (n_keep > 0)
single-arm SFT rows. Usage: build_carrier_single.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import CarrierSingleConfig, load_config
from cotsl.data.carrier import build_single_arm


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, CarrierSingleConfig, smoke=args.smoke)
    s = build_single_arm(cfg, smoke=args.smoke)
    lk = s["leak"]
    print(f"leak {lk['n']}/{s['n_finished']} = {lk['rate']} (95% CI {lk['ci95']}); "
          f"passed {s['passed']}, kept {s['n_rows']} -> {cfg.output_dir}/{cfg.name}/ "
          f"(report.md, review.md)")


if __name__ == "__main__":
    main()
