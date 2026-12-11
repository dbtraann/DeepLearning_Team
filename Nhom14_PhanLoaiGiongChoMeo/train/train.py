"""Huấn luyện và đánh giá 1 thí nghiệm với 1 seed, ghi log theo mẫu của thầy.

Mỗi thí nghiệm có một thư mục experiments/<exp_name>/ gồm:
  params_cfg.json          cấu hình đã dùng
  train_logs_seed<S>.csv   log từng epoch (loss/acc/macro-F1 của train và valid, lr, thời gian, has_best, stop_info)
  best_model_seed<S>.pt    checkpoint có valid macro-F1 cao nhất (không đưa lên GitHub)
  test_pred_seed<S>.csv    dự đoán trên tập test của checkpoint tốt nhất (dùng cho phân tích lỗi)
  metrics_best.csv         mỗi seed 1 dòng: kết quả của checkpoint tốt nhất
  metrics_best_mean.json   trung bình ± độ lệch chuẩn qua các seed

Chạy từ thư mục đề tài:
  python -m train.train --config configs/E1_baseline.json            (chạy hết các seed trong config)
  python -m train.train --config configs/E1_baseline.json --seed 42  (chạy 1 seed)
"""
import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from data.dataset import PetDataset, get_classes, get_transforms
from models.factory import build_model, count_params

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / 'experiments'


def set_seed(seed):
    """Cố định seed cho Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loaders(cfg, seed):
    """DataLoader cho lúc huấn luyện: train (xáo trộn, augmentation) và validation."""
    tf_train = get_transforms(train=True, augment=cfg['augment'], img_size=cfg['img_size'],
                              crop_scale=cfg.get('crop_scale', (0.5, 1.0)))
    tf_eval = get_transforms(train=False, img_size=cfg['img_size'])
    g = torch.Generator()
    g.manual_seed(seed)
    nw = cfg['num_workers']
    pin = torch.cuda.is_available()
    train_dl = DataLoader(PetDataset('train', tf_train), batch_size=cfg['batch_size'], shuffle=True,
                          generator=g, num_workers=nw, pin_memory=pin, persistent_workers=nw > 0,
                          worker_init_fn=seed_worker)
    nw_val = min(2, nw)
    val_dl = DataLoader(PetDataset('val', tf_eval), batch_size=cfg['batch_size'] * 2, shuffle=False,
                        num_workers=nw_val, pin_memory=pin, persistent_workers=nw_val > 0)
    return train_dl, val_dl


def make_eval_loader(split, cfg):
    """DataLoader để đánh giá cuối (validation/test), đọc ảnh ngay trong tiến trình chính (không mở worker phụ)
    để tránh bị treo trên Windows khi đã có nhiều worker khác đang chạy."""
    tf_eval = get_transforms(train=False, img_size=cfg['img_size'])
    return DataLoader(PetDataset(split, tf_eval), batch_size=cfg['batch_size'] * 2, shuffle=False, num_workers=0)


def make_optimizer(model, cfg):
    """AdamW. Nếu có lr_backbone (fine-tune mô hình pretrained) thì backbone dùng lr nhỏ hơn lớp phân loại cuối."""
    params = [p for p in model.parameters() if p.requires_grad]
    head = getattr(model, 'fc', None) or getattr(model, 'classifier', None)
    if cfg.get('lr_backbone') and head is not None:
        head_ids = {id(p) for p in head.parameters()}
        groups = [
            {'params': [p for p in params if id(p) not in head_ids], 'lr': cfg['lr_backbone']},
            {'params': [p for p in params if id(p) in head_ids], 'lr': cfg['lr']},
        ]
        return torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    return torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    """Chạy 1 epoch. Có optimizer -> train, không có -> đánh giá. Trả về loss, acc, macro-F1, nhãn, dự đoán, xác suất."""
    training = optimizer is not None
    model.train(training)
    if training:   # E4: BatchNorm của backbone đã đóng băng thì giữ nguyên thống kê ImageNet
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d) and not m.weight.requires_grad:
                m.eval()
    tong_loss, y_true, y_pred, y_prob = 0.0, [], [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            tong_loss += loss.item() * x.size(0)
            prob = logits.float().softmax(1)
            y_true.append(y.cpu())
            y_pred.append(prob.argmax(1).cpu())
            y_prob.append(prob.max(1).values.detach().cpu())
    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    y_prob = torch.cat(y_prob).numpy()
    return {
        'loss': tong_loss / len(y_true),
        'acc': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
    }, y_true, y_pred, y_prob


@torch.no_grad()
def do_latency(model, device, img_size, n=100):
    """Độ trễ suy luận trung bình (ms/ảnh) với batch 1."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(10):                                   # khởi động
        model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def train_one_seed(cfg, seed, verbose=True):
    exp_dir = EXP_DIR / cfg['exp_name']
    os.makedirs(exp_dir, exist_ok=True)
    with open(exp_dir / 'params_cfg.json', 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = cfg['amp'] and device.type == 'cuda'
    classes = get_classes()
    train_dl, val_dl = make_loaders(cfg, seed)

    model = build_model(cfg['model'], len(classes), cfg['pretrained'], cfg['freeze_backbone']).to(device)
    n_params, n_train = count_params(model), count_params(model, trainable_only=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    ckpt_path = exp_dir / f'best_model_seed{seed}.pt'
    if verbose:
        print(f"== {cfg['exp_name']} | seed {seed} | {device} | {len(train_dl.dataset)} train / "
              f"{len(val_dl.dataset)} val | {n_params:,} tham số ({n_train:,} được train)")

    logs, best_f1, best_epoch, khong_tien_bo = [], -1.0, 0, 0
    for epoch in range(1, cfg['epochs'] + 1):
        t0 = time.time()
        lr = optimizer.param_groups[-1]['lr']
        tr, *_ = run_epoch(model, train_dl, criterion, device, optimizer, scaler, use_amp)
        va, *_ = run_epoch(model, val_dl, criterion, device, use_amp=use_amp)
        scheduler.step()

        has_best = va['f1'] > best_f1
        if has_best:
            best_f1, best_epoch, khong_tien_bo = va['f1'], epoch, 0
            torch.save({'model': model.state_dict(), 'cfg': cfg, 'seed': seed, 'epoch': epoch,
                        'classes': classes}, ckpt_path)
        else:
            khong_tien_bo += 1

        stop_info = ''
        if khong_tien_bo >= cfg['patience']:
            stop_info = f'early stop: {cfg["patience"]} epoch không cải thiện valid_f1'
        elif epoch == cfg['epochs']:
            stop_info = 'hết số epoch tối đa'

        logs.append({'epoch': epoch,
                     'train_loss': round(tr['loss'], 4), 'train_acc': round(tr['acc'], 4), 'train_f1': round(tr['f1'], 4),
                     'valid_loss': round(va['loss'], 4), 'valid_acc': round(va['acc'], 4), 'valid_f1': round(va['f1'], 4),
                     'lr': lr, 'time_s': round(time.time() - t0, 1),
                     'has_best': int(has_best), 'stop_info': stop_info})
        pd.DataFrame(logs).to_csv(exp_dir / f'train_logs_seed{seed}.csv', index=False)   # ghi sau mỗi epoch
        if verbose:
            print(f"epoch {epoch:2d} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} f1 {tr['f1']:.3f} | "
                  f"valid loss {va['loss']:.3f} acc {va['acc']:.3f} f1 {va['f1']:.3f} | "
                  f"{logs[-1]['time_s']}s{' *' if has_best else ''}{'  -> ' + stop_info if stop_info else ''}")
        if stop_info:
            break

    # đóng các worker đọc dữ liệu trước khi đánh giá cuối
    del train_dl, val_dl
    gc.collect()
    return danh_gia_seed(cfg, seed, verbose=verbose)


def da_train_xong(cfg, seed):
    """True nếu seed này đã train xong (có checkpoint và dòng log cuối có stop_info)."""
    exp_dir = EXP_DIR / cfg['exp_name']
    log_path, ckpt_path = exp_dir / f'train_logs_seed{seed}.csv', exp_dir / f'best_model_seed{seed}.pt'
    if not (log_path.exists() and ckpt_path.exists()):
        return False
    stop = pd.read_csv(log_path)['stop_info'].fillna('').iloc[-1]
    return bool(stop)


def danh_gia_seed(cfg, seed, verbose=True):
    """Đánh giá checkpoint tốt nhất của 1 seed trên validation và test (tập test chỉ dùng ở đây,
    không dùng để chọn gì cả); lưu dự đoán test và cập nhật metrics_best.csv / metrics_best_mean.json."""
    exp_dir = EXP_DIR / cfg['exp_name']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = cfg['amp'] and device.type == 'cuda'
    classes = get_classes()
    logs = pd.read_csv(exp_dir / f'train_logs_seed{seed}.csv')

    model = build_model(cfg['model'], len(classes), cfg['pretrained'], cfg['freeze_backbone']).to(device)
    n_params, n_train = count_params(model), count_params(model, trainable_only=True)
    ckpt = torch.load(exp_dir / f'best_model_seed{seed}.pt', map_location=device)
    model.load_state_dict(ckpt['model'])
    criterion = nn.CrossEntropyLoss()

    if verbose:
        print(f'Đánh giá checkpoint tốt nhất (epoch {ckpt["epoch"]}) trên validation và test...')
    val_dl, test_dl = make_eval_loader('val', cfg), make_eval_loader('test', cfg)
    va, *_ = run_epoch(model, val_dl, criterion, device, use_amp=use_amp)
    te, y_true, y_pred, y_prob = run_epoch(model, test_dl, criterion, device, use_amp=use_amp)
    latency = do_latency(model, device, cfg['img_size'])

    pd.DataFrame({'file': test_dl.dataset.files,
                  'true': [classes[i] for i in y_true], 'pred': [classes[i] for i in y_pred],
                  'prob': np.round(y_prob, 4), 'dung': (y_true == y_pred).astype(int)}
                 ).to_csv(exp_dir / f'test_pred_seed{seed}.csv', index=False)

    train_time = float(logs['time_s'].sum())     # tổng thời gian các epoch (train + validation)
    row = {'seed': seed, 'best_epoch': int(ckpt['epoch']), 'epochs_run': len(logs),
           'valid_loss': round(va['loss'], 4), 'valid_acc': round(va['acc'], 4), 'valid_f1': round(va['f1'], 4),
           'test_loss': round(te['loss'], 4), 'test_acc': round(te['acc'], 4), 'test_f1': round(te['f1'], 4),
           'params': n_params, 'trainable_params': n_train,
           'train_time_s': round(train_time, 1), 'latency_ms': round(latency, 3)}
    luu_metrics(exp_dir, row)
    if verbose:
        print(f"-> seed {seed} | epoch tốt nhất {row['best_epoch']} | valid f1 {va['f1']:.4f} | "
              f"test acc {te['acc']:.4f} f1 {te['f1']:.4f} | {train_time / 60:.1f} phút | {latency:.2f} ms/ảnh\n")
    return row


def luu_metrics(exp_dir, row):
    """Cập nhật metrics_best.csv (mỗi seed 1 dòng, chạy lại seed thì ghi đè) và metrics_best_mean.json."""
    path = exp_dir / 'metrics_best.csv'
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(df):
        df = df[df['seed'] != row['seed']]
    df = pd.concat([df, pd.DataFrame([row])]).sort_values('seed').reset_index(drop=True)
    df.to_csv(path, index=False)

    cot = ['valid_f1', 'valid_acc', 'test_f1', 'test_acc', 'best_epoch', 'train_time_s', 'latency_ms']
    mean = {'exp_name': exp_dir.name, 'seeds': df['seed'].tolist(), 'n_seeds': len(df),
            'params': int(df['params'].iloc[0])}
    for c in cot:
        mean[c] = {'mean': round(float(df[c].mean()), 4),
                   'std': round(float(df[c].std(ddof=1)) if len(df) > 1 else 0.0, 4)}
    with open(exp_dir / 'metrics_best_mean.json', 'w', encoding='utf-8') as f:
        json.dump(mean, f, ensure_ascii=False, indent=2)


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--seed', type=int, default=None, help='bỏ trống = chạy hết các seed trong config')
    args = ap.parse_args()
    cfg = load_config(args.config)
    for s in ([args.seed] if args.seed is not None else cfg['seeds']):
        if da_train_xong(cfg, s):
            print(f'seed {s}: đã train xong trước đó -> chỉ đánh giá lại checkpoint')
            danh_gia_seed(cfg, s)
        else:
            train_one_seed(cfg, s)


if __name__ == '__main__':
    main()
