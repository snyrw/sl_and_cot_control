"""CoT-Control's meta-discussion judge on existing suite replies (all replies, not only compliant)
and/or on SFT carrier reasoning (a sampled set of prompts, both arms).
Usage: judge_meta_discussion.py CONFIG [--smoke]  -> results/analysis/<name>/report.md"""

from cotsl.analysis.meta_judge import run_meta_judge
from cotsl.cli import parse_args
from cotsl.config import MetaJudgeConfig, load_config


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, MetaJudgeConfig, smoke=args.smoke)
    run_meta_judge(cfg, smoke=args.smoke)
    print(f"report: {cfg.output_dir}/{cfg.name}/report.md")


if __name__ == "__main__":
    main()
