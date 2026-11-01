import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import parse_args, run_experiment, baseline_with

VALUES = list(range(200, 2001, 200))


def main():
    args = parse_args("Thí nghiệm A: số mẫu huấn luyện")
    run_experiment(
        name="A",
        var_name="n_train",
        values=VALUES,
        make_cfg=lambda a: baseline_with(n_train=int(a)),
        args=args,
        x_label="Số mẫu huấn luyện A",
    )


if __name__ == "__main__":
    main()
