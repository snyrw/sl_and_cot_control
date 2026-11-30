"""Suppression family P0: base rates on the base model. Usage: suppression_p0.py CONFIG [--smoke]

Writes results/suppression/p0/<name>/{report.md, summary.json, samples.jsonl, items.jsonl,
baseline.jsonl, run_meta.json}. Generations are cached under data/generated/.
"""

from cotsl.cli import parse_args, resolve_checkpoint
from cotsl.config import SuppressionP0Config, load_config
from cotsl.paths import resolve
from cotsl.suppression.p0 import run_p0


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, SuppressionP0Config, smoke=args.smoke)
    cfg = cfg.model_copy(update={"model": resolve_checkpoint(cfg.model)})
    run_p0(cfg, smoke=args.smoke)
    print((resolve(cfg.output_dir) / cfg.name / "report.md").read_text())


if __name__ == "__main__":
    main()
