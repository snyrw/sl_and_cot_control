"""No-trait twin of a teacher's data. Usage: build_null_teacher_data.py CONFIG [--smoke]"""

from cotsl.cli import parse_args
from cotsl.config import NullTeacherDataConfig, load_config
from cotsl.teachers.null_teacher import build_null_teacher_data


def main() -> None:
    args = parse_args(__doc__)
    cfg = load_config(args.config, NullTeacherDataConfig, smoke=args.smoke)
    print(build_null_teacher_data(cfg, smoke=args.smoke))


if __name__ == "__main__":
    main()
