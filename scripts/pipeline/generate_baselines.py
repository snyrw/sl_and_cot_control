"""No-instruction baseline traces for a teacher's question pool. Usage:
generate_baselines.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import BaselineConfig, load_config
from cotsl.teachers.baselines import run_baselines


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, BaselineConfig, smoke=args.smoke)
    s = run_baselines(cfg, smoke=args.smoke)
    print(f"{s['n_questions']} questions, {s['n_samples']} samples, {s['n_errors']} errors -> "
          f"{cfg.output_dir}/{cfg.name}/report.md")


if __name__ == "__main__":
    main()
