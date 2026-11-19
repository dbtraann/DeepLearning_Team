import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import parse_args, run_experiment, baseline_with

VALUES = list(range(1, 11))


def main():
    args = parse_args("Thí nghiệm B: số nơ-ron tầng ẩn")
    run_experiment(
        name="B",
        var_name="n_hidden",
        values=VALUES,
        make_cfg=lambda b: baseline_with(hidden_sizes=[int(b)]),
        args=args,
        x_label="Số nơ-ron tầng ẩn B",
    )


if __name__ == "__main__":
    main()
