"""Teacher vs base, token by token, on carrier text (prefill only; no training).
Usage: score_teacher_signal.py CONFIG [--smoke]  -> results/analysis/<name>/report.md"""

from cotsl.analysis.teacher_signal import run_teacher_signal
from cotsl.cli import parse_args
from cotsl.config import TeacherSignalConfig, load_config


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, TeacherSignalConfig, smoke=args.smoke)
    for s in run_teacher_signal(cfg, smoke=args.smoke):
        g = s.get("all", {})
        print(f"{s['set']:28s} rows {s['rows']:5d}  KL {g.get('kl_nats_per_token')} nats/token "
              f"{g.get('kl_ci95')}  divergence {g.get('divergence_rate')}")
    print(f"report: {cfg.output_dir}/{cfg.name}/report.md")


if __name__ == "__main__":
    main()
