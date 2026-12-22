"""One teacher-vs-base carrier pair: same checks on both arms, paired prompts, CoT-length
matching, distinguishability classifier. Usage: build_carrier.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import CarrierBuildConfig, load_config
from cotsl.data.carrier import build_carrier


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, CarrierBuildConfig, smoke=args.smoke)
    s = build_carrier(cfg, smoke=args.smoke)
    d = s["distinguishability"]
    acc = ({k: d[k]["accuracy"] for k in ("cot", "final", "cot_length", "answer_length") if k in d}
           if "final" in d else d)
    print(f"{s['n_rows_per_arm']} rows per arm -> {cfg.output_dir}/{cfg.name}/ "
          f"(removed {s['removed']}; classifier {acc}; see report.md)")


if __name__ == "__main__":
    main()
