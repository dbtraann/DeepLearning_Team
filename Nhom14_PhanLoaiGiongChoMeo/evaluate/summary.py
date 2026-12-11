"""Tổng hợp bảng kết quả E1–E5, so sánh đường cong và phân tích lỗi trên tập test.

Chạy từ thư mục đề tài:
    python -m evaluate.summary
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from data.dataset import get_classes

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / 'experiments'
RES_DIR = ROOT / 'results'
FIG_DIR = ROOT / 'figures'

MAC_DINH_EXPS = [
    ('E1_baseline', 'E1 SimpleCNN (từ đầu)'),
    ('E2_resnet18_full', 'E2 ResNet-18 (full + aug)'),
    ('E3_resnet18_noaug', 'E3 ResNet-18 (bỏ aug)'),
    ('E4_resnet18_frozen', 'E4 ResNet-18 (freeze)'),
    ('E5_efficientnet_b0', 'E5 EfficientNet-B0 (full + aug)'),
]


def _loc_exps(exp_names=None):
    if exp_names is not None:
        ten_map = dict(MAC_DINH_EXPS)
        return [(e, ten_map.get(e, e)) for e in exp_names if (EXP_DIR / e / 'metrics_best_mean.json').exists()]
    return [(e, nhan) for e, nhan in MAC_DINH_EXPS if (EXP_DIR / e / 'metrics_best_mean.json').exists()]


def tong_hop_bang(exp_names=None, save_csv=True):
    """Đọc metrics_best_mean.json và metrics_best.csv của các thí nghiệm để lập bảng tổng hợp."""
    rows = []
    for exp, nhan in _loc_exps(exp_names):
        d = EXP_DIR / exp
        mean = json.load(open(d / 'metrics_best_mean.json', encoding='utf-8'))
        best = pd.read_csv(d / 'metrics_best.csv')
        cfg = json.load(open(d / 'params_cfg.json', encoding='utf-8'))
        rows.append({
            'exp_name': exp,
            'mo_ta': nhan,
            'model': cfg['model'],
            'pretrained': cfg['pretrained'],
            'freeze_backbone': cfg['freeze_backbone'],
            'augment': cfg['augment'],
            'n_seeds': mean['n_seeds'],
            'params': int(mean['params']),
            'trainable_params': int(best['trainable_params'].iloc[0]),
            'valid_f1_mean': mean['valid_f1']['mean'],
            'valid_f1_std': mean['valid_f1']['std'],
            'test_acc_mean': mean['test_acc']['mean'],
            'test_acc_std': mean['test_acc']['std'],
            'test_f1_mean': mean['test_f1']['mean'],
            'test_f1_std': mean['test_f1']['std'],
            'best_epoch_mean': mean['best_epoch']['mean'],
            'best_epoch_std': mean['best_epoch']['std'],
            'train_time_s_mean': mean['train_time_s']['mean'],
            'train_time_s_std': mean['train_time_s']['std'],
            'latency_ms_mean': mean['latency_ms']['mean'],
            'latency_ms_std': mean['latency_ms']['std'],
        })
    df = pd.DataFrame(rows)
    if save_csv and len(df):
        os.makedirs(RES_DIR, exist_ok=True)
        df.to_csv(RES_DIR / 'eval_bang_tong_hop.csv', index=False)
    return df


def format_bang_dep(df):
    """Định dạng gọn với mean ± std để hiển thị trong notebook/báo cáo."""
    return pd.DataFrame({
        'Thí nghiệm': df['mo_ta'],
        'Tổng tham số': df['params'].map(lambda v: f'{v:,}'),
        'Tham số train': df['trainable_params'].map(lambda v: f'{v:,}'),
        'Valid Macro-F1': [f"{m:.4f} ± {s:.4f}" for m, s in zip(df['valid_f1_mean'], df['valid_f1_std'])],
        'Test Accuracy': [f"{m:.4f} ± {s:.4f}" for m, s in zip(df['test_acc_mean'], df['test_acc_std'])],
        'Test Macro-F1': [f"{m:.4f} ± {s:.4f}" for m, s in zip(df['test_f1_mean'], df['test_f1_std'])],
        'Best Epoch': [f"{m:.1f} ± {s:.1f}" for m, s in zip(df['best_epoch_mean'], df['best_epoch_std'])],
        'Train (s)': [f"{m:.1f} ± {s:.1f}" for m, s in zip(df['train_time_s_mean'], df['train_time_s_std'])],
        'Độ trễ (ms/ảnh)': [f"{m:.2f} ± {s:.2f}" for m, s in zip(df['latency_ms_mean'], df['latency_ms_std'])],
    })


def tra_loi_rq(df):
    """In tóm tắt định lượng trả lời RQ1, RQ2 (H2a, H2b) và mở rộng E5."""
    m = df.set_index('exp_name')
    lines = []
    if {'E1_baseline', 'E2_resnet18_full'}.issubset(m.index):
        e1, e2 = m.loc['E1_baseline'], m.loc['E2_resnet18_full']
        diff = e2['test_f1_mean'] - e1['test_f1_mean']
        std_sum = e2['test_f1_std'] + e1['test_f1_std']
        lines.append(
            f"[RQ1 / H1] E2 ({e2['test_f1_mean']:.4f} ± {e2['test_f1_std']:.4f}) vs "
            f"E1 ({e1['test_f1_mean']:.4f} ± {e1['test_f1_std']:.4f}) -> "
            f"E2 - E1 = {diff:+.4f} (tổng std = {std_sum:.4f}, gấp {diff / std_sum:.1f}x)"
        )
    if {'E2_resnet18_full', 'E3_resnet18_noaug'}.issubset(m.index):
        e2, e3 = m.loc['E2_resnet18_full'], m.loc['E3_resnet18_noaug']
        diff = e2['test_f1_mean'] - e3['test_f1_mean']
        lines.append(
            f"[RQ2 / H2a] E2 ({e2['test_f1_mean']:.4f} ± {e2['test_f1_std']:.4f}) vs "
            f"E3 bỏ aug ({e3['test_f1_mean']:.4f} ± {e3['test_f1_std']:.4f}) -> "
            f"E2 - E3 = {diff:+.4f} | best epoch: {e2['best_epoch_mean']:.1f} vs {e3['best_epoch_mean']:.1f}"
        )
    if {'E2_resnet18_full', 'E4_resnet18_frozen'}.issubset(m.index):
        e2, e4 = m.loc['E2_resnet18_full'], m.loc['E4_resnet18_frozen']
        diff = e2['test_f1_mean'] - e4['test_f1_mean']
        ratio = e2['trainable_params'] / e4['trainable_params']
        lines.append(
            f"[RQ2 / H2b] E2 ({e2['test_f1_mean']:.4f} ± {e2['test_f1_std']:.4f}) vs "
            f"E4 freeze ({e4['test_f1_mean']:.4f} ± {e4['test_f1_std']:.4f}) -> "
            f"E2 - E4 = {diff:+.4f} | tham số train E4 ít hơn {ratio:.0f}x"
        )
    if {'E2_resnet18_full', 'E5_efficientnet_b0'}.issubset(m.index):
        e2, e5 = m.loc['E2_resnet18_full'], m.loc['E5_efficientnet_b0']
        diff = e5['test_f1_mean'] - e2['test_f1_mean']
        pr = e2['params'] / e5['params']
        lines.append(
            f"[E5 mở rộng] E5 EfficientNet-B0 ({e5['test_f1_mean']:.4f} ± {e5['test_f1_std']:.4f}) vs "
            f"E2 ResNet-18 ({e2['test_f1_mean']:.4f}) -> E5 - E2 = {diff:+.4f} | ít tham số hơn {pr:.2f}x"
        )
    return '\n'.join(lines)


def ve_so_sanh_duong_cong(exp_names=None, out_path=None):
    """Vẽ đường cong trung bình qua các seed: Valid Macro-F1 và khoảng cách (Train - Valid) Macro-F1."""
    exps = _loc_exps(exp_names)
    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = Path(out_path) if out_path else FIG_DIR / 'eval_so_sanh_duong_cong.png'

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for exp, nhan in exps:
        logs = [pd.read_csv(p) for p in sorted((EXP_DIR / exp).glob('train_logs_seed*.csv'))]
        if not logs:
            continue
        df_all = pd.concat(logs, ignore_index=True)
        df_all['gap_f1'] = df_all['train_f1'] - df_all['valid_f1']
        grp = df_all.groupby('epoch').agg(
            va_mean=('valid_f1', 'mean'),
            va_std=('valid_f1', 'std'),
            gap_mean=('gap_f1', 'mean'),
            n=('valid_f1', 'count'),
        ).reset_index()
        # chỉ vẽ đến epoch còn ít nhất 2 seed (tránh đuôi giật cục của 1 seed đơn lẻ)
        if grp['n'].max() > 1:
            grp = grp[grp['n'] >= 2]
        axes[0].plot(grp['epoch'], grp['va_mean'], marker='o', markersize=3, label=nhan)
        axes[1].plot(grp['epoch'], grp['gap_mean'], marker='o', markersize=3, label=nhan)

    axes[0].set_title('Valid Macro-F1 trung bình theo epoch')
    axes[0].set_ylabel('Valid Macro-F1')
    axes[1].set_title('Khoảng cách Train - Valid Macro-F1 (dấu hiệu overfitting)')
    axes[1].set_ylabel('Train F1 - Valid F1')
    axes[1].axhline(0, color='gray', ls='--', lw=1)
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    plt.suptitle('So sánh quá trình huấn luyện giữa các thí nghiệm E1–E5', fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _lay_bang_loai():
    """Trả về dict class_name -> 'Mèo' | 'Chó' từ kết quả EDA."""
    eda_path = RES_DIR / 'eda_kich_thuoc_anh.csv'
    df = pd.read_csv(eda_path, usecols=['class', 'loai']).drop_duplicates('class')
    return dict(zip(df['class'], df['loai']))


def phan_tich_loai(exp_names=None, save_csv=True, out_fig=None):
    """Tính Macro-F1 riêng cho nhóm Chó (25 giống) và nhóm Mèo (12 giống) trên cả 3 seed."""
    loai_map = _lay_bang_loai()
    classes = get_classes()
    cat_classes = [c for c in classes if loai_map.get(c) == 'Mèo']
    dog_classes = [c for c in classes if loai_map.get(c) == 'Chó']

    rows = []
    for exp, nhan in _loc_exps(exp_names):
        cat_f1s, dog_f1s = [], []
        for p in sorted((EXP_DIR / exp).glob('test_pred_seed*.csv')):
            df = pd.read_csv(p)
            per_cls = dict(zip(classes, f1_score(df['true'], df['pred'], labels=classes, average=None, zero_division=0)))
            cat_f1s.append(float(np.mean([per_cls[c] for c in cat_classes])))
            dog_f1s.append(float(np.mean([per_cls[c] for c in dog_classes])))
        rows.append({
            'exp_name': exp,
            'mo_ta': nhan,
            'cat_f1_mean': round(float(np.mean(cat_f1s)), 4),
            'cat_f1_std': round(float(np.std(cat_f1s, ddof=1)) if len(cat_f1s) > 1 else 0.0, 4),
            'dog_f1_mean': round(float(np.mean(dog_f1s)), 4),
            'dog_f1_std': round(float(np.std(dog_f1s, ddof=1)) if len(dog_f1s) > 1 else 0.0, 4),
        })
    res = pd.DataFrame(rows)
    if save_csv and len(res):
        os.makedirs(RES_DIR, exist_ok=True)
        res.to_csv(RES_DIR / 'eval_f1_cho_meo.csv', index=False)

    os.makedirs(FIG_DIR, exist_ok=True)
    out_fig = Path(out_fig) if out_fig else FIG_DIR / 'eval_f1_cho_meo.png'
    x = np.arange(len(res))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 4.8))
    b1 = ax.bar(x - w / 2, res['cat_f1_mean'], w, yerr=res['cat_f1_std'], capsize=4, label='Mèo (12 giống)', color='#3b82f6')
    b2 = ax.bar(x + w / 2, res['dog_f1_mean'], w, yerr=res['dog_f1_std'], capsize=4, label='Chó (25 giống)', color='#f97316')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f'{h:.3f}', ha='center', va='bottom', fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' (', '\n(') for m in res['mo_ta']], fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Test Macro-F1')
    ax.set_title('So sánh Test Macro-F1 theo nhóm Mèo và nhóm Chó trên E1–E5')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_fig, dpi=150)
    plt.close(fig)
    return res, out_fig


def _doc_gop_test_pred(exp_name):
    files = sorted((EXP_DIR / exp_name).glob('test_pred_seed*.csv'))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def ve_confusion_matrix(exp_name, out_path=None):
    """Vẽ ma trận nhầm lẫn 37×37 (chuẩn hóa theo hàng %) cộng gộp qua các seed."""
    classes = get_classes()
    df = _doc_gop_test_pred(exp_name)
    cm = confusion_matrix(df['true'], df['pred'], labels=classes)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = Path(out_path) if out_path else FIG_DIR / f'eval_confusion_matrix_{exp_name}.png'

    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Tỉ lệ dự đoán theo lớp thật (%)')

    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel('Nhãn dự đoán', fontsize=11)
    ax.set_ylabel('Nhãn thật', fontsize=11)
    ax.set_title(f'Confusion Matrix 37×37 (%) – {exp_name} (cộng gộp {len(list((EXP_DIR / exp_name).glob("test_pred_seed*.csv")))} seed)', fontsize=13)

    # chỉ ghi số vào ô đường chéo hoặc các ô nhầm >= 5% để không rối chữ
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_pct[i, j]
            if i == j or val >= 5.0:
                ax.text(j, i, f'{val:.0f}', ha='center', va='center',
                        fontsize=6.5, color='white' if val > 55 else 'black')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path, cm


def top_cap_nham(exp_name, top_k=15, save_csv=True):
    """Liệt kê top các cặp giống bị nhầm nhiều nhất (cộng gộp qua các seed)."""
    df = _doc_gop_test_pred(exp_name)
    tong_lop = df.groupby('true').size().to_dict()
    err = df[df['dung'] == 0]
    pairs = err.groupby(['true', 'pred']).size().reset_index(name='so_lan_nham')
    pairs['tong_mau_lop_that'] = pairs['true'].map(tong_lop)
    pairs['ti_le_nham_pct'] = (pairs['so_lan_nham'] / pairs['tong_mau_lop_that'] * 100).round(2)
    pairs = pairs.sort_values('so_lan_nham', ascending=False).head(top_k).reset_index(drop=True)
    if save_csv:
        os.makedirs(RES_DIR, exist_ok=True)
        pairs.to_csv(RES_DIR / f'eval_top_cap_nham_{exp_name}.csv', index=False)
    return pairs


def phan_tich_f1_theo_lop(exp_name, save_csv=True):
    """Tính F1 của từng giống trong 37 giống (trung bình ± std qua các seed)."""
    classes = get_classes()
    loai_map = _lay_bang_loai()
    mat = []
    for f in sorted((EXP_DIR / exp_name).glob('test_pred_seed*.csv')):
        df = pd.read_csv(f)
        mat.append(f1_score(df['true'], df['pred'], labels=classes, average=None, zero_division=0))
    mat = np.array(mat)
    out = pd.DataFrame({
        'class': classes,
        'loai': [loai_map.get(c, '') for c in classes],
        'f1_mean': np.round(mat.mean(axis=0), 4),
        'f1_std': np.round(mat.std(axis=0, ddof=1) if len(mat) > 1 else np.zeros(len(classes)), 4),
    }).sort_values('f1_mean', ascending=True).reset_index(drop=True)
    if save_csv:
        os.makedirs(RES_DIR, exist_ok=True)
        out.to_csv(RES_DIR / f'eval_f1_theo_lop_{exp_name}.csv', index=False)
    return out


def phan_tich_con_vat_nho(exp_names=None, nguong=0.10, save_csv=True):
    """Kiểm chứng nhận định ở EDA: độ chính xác trên ảnh con vật chiếm <10% khung hình vs >=10%."""
    eda = pd.read_csv(RES_DIR / 'eda_kich_thuoc_anh.csv')
    eda_test = eda[(eda['split'] == 'test') & (~eda['mask_loi'])][['file', 'ti_le_con_vat']].copy()
    eda_test['nho'] = eda_test['ti_le_con_vat'] < nguong

    rows = []
    for exp, nhan in _loc_exps(exp_names):
        acc_nho, acc_thuong = [], []
        for f in sorted((EXP_DIR / exp).glob('test_pred_seed*.csv')):
            df = pd.read_csv(f).merge(eda_test, on='file', how='inner')
            acc_nho.append(df.loc[df['nho'], 'dung'].mean())
            acc_thuong.append(df.loc[~df['nho'], 'dung'].mean())
        rows.append({
            'exp_name': exp,
            'mo_ta': nhan,
            'n_anh_nho': int(eda_test['nho'].sum()),
            'acc_con_vat_nho': round(float(np.mean(acc_nho)), 4),
            'acc_binh_thuong': round(float(np.mean(acc_thuong)), 4),
            'chenh_lech': round(float(np.mean(acc_nho) - np.mean(acc_thuong)), 4),
        })
    res = pd.DataFrame(rows)
    if save_csv and len(res):
        os.makedirs(RES_DIR, exist_ok=True)
        res.to_csv(RES_DIR / 'eval_anh_con_vat_nho.csv', index=False)
    return res


def main():
    bang = tong_hop_bang()
    print('=== BẢNG TỔNG HỢP E1–E5 ===')
    print(format_bang_dep(bang).to_string(index=False))
    print('\n=== TRẢ LỜI CÂU HỎI NGHIÊN CỨU ===')
    print(tra_loi_rq(bang))

    fig_curves = ve_so_sanh_duong_cong()
    print('\nĐã lưu biểu đồ đường cong:', fig_curves)

    loai_df, fig_loai = phan_tich_loai()
    print('\n=== F1 NHÓM MÈO VS CHÓ ===')
    print(loai_df.to_string(index=False))
    print('Đã lưu biểu đồ loài:', fig_loai)

    nho_df = phan_tich_con_vat_nho()
    print('\n=== ẢNH CON VẬT CHIẾM <10% KHUNG HÌNH VS >=10% ===')
    print(nho_df.to_string(index=False))

    for exp in ('E2_resnet18_full', 'E5_efficientnet_b0'):
        if (EXP_DIR / exp).exists():
            cm_fig, _ = ve_confusion_matrix(exp)
            pairs = top_cap_nham(exp, top_k=10)
            phan_tich_f1_theo_lop(exp)
            print(f'\n=== TOP 10 CẶP NHẦM ({exp}) ===')
            print(pairs.to_string(index=False))
            print('Đã lưu confusion matrix:', cm_fig)


if __name__ == '__main__':
    main()
