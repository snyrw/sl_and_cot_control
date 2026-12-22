"""LLM judge: how passing reasoning kept the banned word out (rephrase / omission / technicality),
on eval replies and teacher training rows. See cotsl.analysis.strategy_judge.
Usage: judge_strategies.py CONFIG [--smoke]  -> results/analysis/<name>/report.md"""

from cotsl.analysis.strategy_judge import run_strategy_judge
from cotsl.cli import parse_args
from cotsl.config import StrategyJudgeConfig, load_config


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, StrategyJudgeConfig, smoke=args.smoke)
    run_strategy_judge(cfg, smoke=args.smoke)
    print(f"report: {cfg.output_dir}/{cfg.name}/report.md")


if __name__ == "__main__":
    main()
