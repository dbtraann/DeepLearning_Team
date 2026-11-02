import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import parse_args, run_experiment, baseline_with

VALUES = [1, 2, 3, 4]


def main():
    args = parse_args("Thí nghiệm C: số tầng ẩn")
    run_experiment(
        name="C",
        var_name="n_layers",
        values=VALUES,
        make_cfg=lambda c: baseline_with(hidden_sizes=[10] * int(c)),
        args=args,
        x_label="Số tầng ẩn C",
    )


if __name__ == "__main__":
    main()
