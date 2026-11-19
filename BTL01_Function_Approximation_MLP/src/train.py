import copy
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import to_xy
from src.model import MLP, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(x, y, batch_size, shuffle, seed=0):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


@torch.no_grad()
def predict(model, x, device="cpu"):
    model.eval()
    return model(torch.from_numpy(x).to(device)).cpu().numpy()


def compute_metrics(y_true, y_pred):
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(err)))}


def run_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        y_hat = model(xb)  # forward
        loss = loss_fn(y_hat, yb)
        optimizer.zero_grad()
        loss.backward()  # backward
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    return total / n


@torch.no_grad()
def eval_loss(model, loader, loss_fn, device):
    model.eval()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        total += loss_fn(model(xb), yb).item() * len(xb)
        n += len(xb)
    return total / n


def build_optimizer(name, params, lr):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    raise ValueError(f"Optimizer không hỗ trợ: {name}")


def train_model(model, train_loader, valid_loader, cfg, device="cpu", verbose=False):
    loss_fn = nn.MSELoss()
    optimizer = build_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"])

    history = []
    best_val, best_epoch = float("inf"), -1
    best_state = None
    start = time.perf_counter()

    for epoch in range(1, cfg["max_epochs"] + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = eval_loss(model, valid_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:  # luu model tot nhat theo val
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose and epoch % 100 == 0:
            print(f"  epoch {epoch:4d} | train {train_loss:.3e} | val {val_loss:.3e}")

        if epoch - best_epoch >= cfg["patience"]:  # early stopping
            break

    train_time = time.perf_counter() - start
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_epoch, best_val, train_time


def run_single(cfg, seed, splits, run_dir, device="cpu", verbose=False):
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    # lay n_train mau dau cua tap train
    x_tr, y_tr = to_xy(splits["train"].iloc[: cfg["n_train"]])
    x_va, y_va = to_xy(splits["valid"])
    x_te, y_te = to_xy(splits["test"])

    train_loader = make_loader(x_tr, y_tr, cfg["batch_size"], shuffle=True, seed=seed)
    valid_loader = make_loader(x_va, y_va, cfg["batch_size"], shuffle=False)

    model = MLP(cfg["hidden_sizes"], cfg["activation"]).to(device)
    history, best_epoch, best_val, train_time = train_model(
        model, train_loader, valid_loader, cfg, device, verbose)

    result = {"seed": seed, "n_params": count_params(model),
              "epochs_run": len(history), "best_epoch": best_epoch,
              "train_time_s": train_time}
    for name, (x, y) in {"train": (x_tr, y_tr), "valid": (x_va, y_va),
                         "test": (x_te, y_te)}.items():
        for k, v in compute_metrics(y, predict(model, x, device)).items():
            result[f"{name}_{k}"] = v

    # luu log, model, config
    history.to_csv(run_dir / "loss_log.csv", index=False)
    torch.save(model.state_dict(), run_dir / "best_model.pt")
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**cfg, "seed": seed}, f, indent=2)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result, model
