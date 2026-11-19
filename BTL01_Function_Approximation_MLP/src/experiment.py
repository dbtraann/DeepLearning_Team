import argparse
import copy

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.config import BASELINE, SEEDS, RESULTS_DIR
from src.data import load_datasets, to_xy, true_surface_grid
from src.train import run_single, predict


def parse_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                   help="danh sach seed")
    p.add_argument("--quick", action="store_true",
                   help="chay thu nhanh")
    p.add_argument("--device", default="cpu", help="cpu/cuda")
    p.add_argument("--verbose", action="store_true", help="in loss")
    return p.parse_args()


def run_experiment(name, var_name, values, make_cfg, args, x_label):
    out_dir = RESULTS_DIR / f"exp_{name}"
    if args.quick:
        out_dir = RESULTS_DIR / f"exp_{name}_quick"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = args.seeds[:1] if args.quick else args.seeds
    splits = load_datasets()

    rows = []
    for value in values:
        cfg = make_cfg(value)
        if args.quick:
            cfg["max_epochs"], cfg["patience"] = 30, 10
        for seed in seeds:
            run_dir = out_dir / "runs" / f"{var_name}={value}" / f"seed={seed}"
            result, _ = run_single(cfg, seed, splits, run_dir, args.device, args.verbose)
            result[var_name] = value
            rows.append(result)
            print(f"[{name}] {var_name}={value:>5} seed={seed} | "
                  f"valid MSE={result['valid_mse']:.3e} | test MSE={result['test_mse']:.3e} | "
                  f"epochs={result['epochs_run']} | {result['train_time_s']:.1f}s")

    runs = pd.DataFrame(rows)
    cols = [var_name, "seed"] + [c for c in runs.columns if c not in (var_name, "seed")]
    runs = runs[cols]
    runs.to_csv(out_dir / "all_runs.csv", index=False)

    summary = summarize(runs, var_name)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\nBảng tổng hợp:")
    print(format_table(summary, var_name).to_string(index=False))
    format_table(summary, var_name).to_csv(out_dir / "summary_table.csv", index=False,
                                          encoding="utf-8-sig")

    plot_errors(summary, var_name, x_label,
                f"Thí nghiệm {name}: sai số theo {x_label[0].lower() + x_label[1:]}",
                out_dir / f"exp_{name}_errors.png")
    plot_time(summary, var_name, x_label, out_dir / f"exp_{name}_train_time.png")

    # chon cau hinh tot nhat theo valid
    best_value = summary.loc[summary["valid_mse_mean"].idxmin(), var_name]
    print(f"\nCấu hình tốt nhất theo validation: {var_name}={best_value}")
    plot_best_model(make_cfg(best_value), out_dir, var_name, best_value, seeds[0], splits)
    return runs, summary


def summarize(runs, var_name):
    metrics = [c for c in runs.columns if c not in (var_name, "seed")]
    g = runs.groupby(var_name)[metrics]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std"))
    return summary.reset_index()


def format_table(summary, var_name):
    table = pd.DataFrame({var_name: summary[var_name]})
    for split in ("train", "valid", "test"):
        for m in ("mse", "rmse", "mae"):
            mean, std = summary[f"{split}_{m}_mean"], summary[f"{split}_{m}_std"]
            table[f"{split}_{m}"] = [f"{a:.2e} ± {b:.1e}" for a, b in zip(mean, std)]
    table["epochs"] = summary["epochs_run_mean"].round(0).astype(int)
    table["time_s"] = [f"{a:.1f} ± {b:.1f}" for a, b in
                       zip(summary["train_time_s_mean"], summary["train_time_s_std"])]
    return table


def plot_errors(summary, var_name, x_label, title, path):
    x = summary[var_name]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, ylabel in [(axes[0], "mse", "MSE"), (axes[1], "rmse", "RMSE")]:
        for split, color in [("train", "tab:green"), ("valid", "tab:orange"), ("test", "tab:blue")]:
            ax.errorbar(x, summary[f"{split}_{metric}_mean"], yerr=summary[f"{split}_{metric}_std"],
                        marker="o", capsize=3, color=color, label=split)
        ax.set_xlabel(x_label); ax.set_ylabel(ylabel)
        ax.set_xticks(list(x))
        ax.grid(alpha=0.3); ax.legend()
    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_time(summary, var_name, x_label, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.errorbar(summary[var_name], summary["train_time_s_mean"], yerr=summary["train_time_s_std"],
                marker="o", capsize=3)
    ax.set_xlabel(x_label); ax.set_ylabel("Thời gian huấn luyện (giây)")
    ax.set_xticks(list(summary[var_name]))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_best_model(cfg, out_dir, var_name, value, seed, splits):
    from src.model import MLP
    run_dir = out_dir / "runs" / f"{var_name}={value}" / f"seed={seed}"
    model = MLP(cfg["hidden_sizes"], cfg["activation"])
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location="cpu"))

    log = pd.read_csv(run_dir / "loss_log.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(log.epoch, log.train_loss, label="train")
    ax.plot(log.epoch, log.val_loss, label="validation")
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss")
    ax.set_title(f"Loss hội tụ ({var_name}={value}, seed={seed})")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "best_loss_curve.png", dpi=150); plt.close(fig)

    x_te, y_te = to_xy(splits["test"])
    y_hat = predict(model, x_te)
    lim = [0, max(y_te.max(), y_hat.max()) * 1.05]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_te, y_hat, s=15)
    ax.plot(lim, lim, "r--", label="y = ŷ")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("y thật"); ax.set_ylabel("ŷ dự đoán")
    ax.set_title(f"Tập test ({var_name}={value})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / "best_y_vs_yhat.png", dpi=150); plt.close(fig)

    X1, X2, Y = true_surface_grid()
    grid = np.column_stack([X1.ravel(), X2.ravel()]).astype(np.float32)
    Y_hat = predict(model, grid).reshape(X1.shape)
    fig = plt.figure(figsize=(16, 4.8))
    for i, (Z, t) in enumerate([(Y, "Hàm thật"), (Y_hat, "MLP xấp xỉ")], start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.plot_surface(X1, X2, Z, cmap="viridis", linewidth=0)
        ax.set_title(t); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
    ax = fig.add_subplot(1, 3, 3)
    cs = ax.contourf(X1, X2, np.abs(Y - Y_hat), levels=20, cmap="magma")
    fig.colorbar(cs, ax=ax, label="|y - ŷ|")
    ax.set_title("Sai số tuyệt đối"); ax.set_xlabel("x1"); ax.set_ylabel("x2")
    fig.tight_layout(); fig.savefig(out_dir / "best_surface.png", dpi=150); plt.close(fig)


def baseline_with(**changes):
    cfg = copy.deepcopy(BASELINE)
    cfg.update(changes)
    return cfg
