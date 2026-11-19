import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (MU, COV, X1_RANGE, X2_RANGE, N_TRAIN_POOL, N_VALID,
                        N_TEST, DATA_SEED, DATA_DIR, RESULTS_DIR)


def gaussian_2d(x, mu=MU, cov=COV):
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)

    diff = x - mu
    cov_inv = np.linalg.inv(cov)
    # (x - mu)^T C^-1 (x - mu)
    mahalanobis = np.einsum("ni,ij,nj->n", diff, cov_inv, diff)
    norm_const = 1.0 / (2.0 * np.pi * np.sqrt(np.linalg.det(cov)))
    return norm_const * np.exp(-0.5 * mahalanobis)


def sample_inputs(n, rng):
    x1 = rng.uniform(X1_RANGE[0], X1_RANGE[1], size=n)
    x2 = rng.uniform(X2_RANGE[0], X2_RANGE[1], size=n)
    return np.column_stack([x1, x2])


def make_split(n, rng):
    x = sample_inputs(n, rng)
    y = gaussian_2d(x)
    return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y})


def generate_datasets(seed=DATA_SEED, save=True):
    rng = np.random.default_rng(seed)
    splits = {
        "train": make_split(N_TRAIN_POOL, rng),
        "valid": make_split(N_VALID, rng),
        "test": make_split(N_TEST, rng),
    }
    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for name, df in splits.items():
            df.to_csv(DATA_DIR / f"{name}.csv", index=False)
    return splits


def load_datasets():
    files = {name: DATA_DIR / f"{name}.csv" for name in ("train", "valid", "test")}
    if not all(f.exists() for f in files.values()):
        return generate_datasets()
    return {name: pd.read_csv(f) for name, f in files.items()}


def to_xy(df):
    x = df[["x1", "x2"]].to_numpy(dtype=np.float32, copy=True)
    y = df[["y"]].to_numpy(dtype=np.float32, copy=True)
    return x, y


# ve hinh du lieu

def true_surface_grid(n=80):
    g1 = np.linspace(*X1_RANGE, n)
    g2 = np.linspace(*X2_RANGE, n)
    X1, X2 = np.meshgrid(g1, g2)
    Y = gaussian_2d(np.column_stack([X1.ravel(), X2.ravel()])).reshape(X1.shape)
    return X1, X2, Y


def plot_datasets_3d(splits, path):
    colors = {"train": "tab:green", "valid": "tab:orange", "test": "tab:blue"}
    fig = plt.figure(figsize=(16, 5))
    for i, (name, df) in enumerate(splits.items(), start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.scatter(df.x1, df.x2, df.y, s=5, c=colors[name])
        ax.set_title(f"Tập {name} ({len(df)} mẫu)")
        ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_true_surface(path):
    X1, X2, Y = true_surface_grid()
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(X1, X2, Y, cmap="viridis", linewidth=0)
    ax.set_title("Bề mặt hàm thật f(x1, x2)")
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
    ax2 = fig.add_subplot(1, 2, 2)
    cs = ax2.contourf(X1, X2, Y, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=ax2, label="y")
    ax2.set_title("Đường đồng mức")
    ax2.set_xlabel("x1"); ax2.set_ylabel("x2")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distributions(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["x1", "x2", "y"]):
        ax.hist(df[col], bins=40, color="tab:green", edgecolor="white")
        ax.set_title(f"Phân bố {col} (tập train)")
        ax.set_xlabel(col); ax.set_ylabel("Số mẫu")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def check_formula():
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(0)
    x = sample_inputs(1000, rng)
    ours = gaussian_2d(x)
    ref = multivariate_normal(mean=MU, cov=COV).pdf(x)
    max_err = float(np.max(np.abs(ours - ref)))
    return max_err


def main():
    out = RESULTS_DIR / "data"
    out.mkdir(parents=True, exist_ok=True)

    splits = generate_datasets()
    print(f"Đã lưu dữ liệu vào {DATA_DIR}")
    print(f"Sai lệch lớn nhất so với scipy: {check_formula():.2e}")

    stats = pd.concat({name: df.describe().T for name, df in splits.items()})
    stats.to_csv(out / "data_stats.csv")
    print(stats.round(4))

    plot_datasets_3d(splits, out / "datasets_3d.png")
    plot_true_surface(out / "true_surface.png")
    plot_distributions(splits["train"], out / "train_distributions.png")
    print(f"Đã lưu hình vào {out}")


if __name__ == "__main__":
    main()
