"""Trực quan hóa vùng tập trung của mô hình bằng Grad-CAM (pytorch-grad-cam).

Chạy từ thư mục đề tài:
    python -m evaluate.gradcam
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from data.dataset import IMG_DIR, get_classes, get_transforms
from models.factory import build_model

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / 'experiments'
FIG_DIR = ROOT / 'figures'


def lay_target_layer(model, model_name):
    """Chọn tầng tích chập cuối phù hợp từng kiến trúc."""
    if model_name == 'simple_cnn':
        return [model.features[-1][2]]      # ReLU cuối trước MaxPool cuối cùng (bản đồ 28×28)
    if model_name == 'resnet18':
        return [model.layer4[-1]]
    if model_name == 'efficientnet_b0':
        return [model.features[-1]]
    raise ValueError(f'Chưa hỗ trợ Grad-CAM cho {model_name}')


def nap_model(exp_name, seed=42, device=None):
    """Nạp checkpoint tốt nhất của một thí nghiệm."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = EXP_DIR / exp_name / f'best_model_seed{seed}.pt'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt['cfg']
    classes = ckpt['classes']
    model = build_model(cfg['model'], len(classes), pretrained=False, freeze_backbone=cfg['freeze_backbone']).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, cfg, classes, device


def anh_hien_thi(file_name, img_size=224):
    """Ảnh gốc sau Resize 256 -> CenterCrop 224 dạng float32 [0, 1] để phủ bản đồ Grad-CAM."""
    from torchvision import transforms as T
    tf = T.Compose([T.Resize(int(img_size * 256 / 224)), T.CenterCrop(img_size)])
    img = tf(Image.open(IMG_DIR / file_name).convert('RGB'))
    return np.asarray(img, dtype=np.float32) / 255.0


def tinh_gradcam(model, cfg, classes, file_name, device):
    """Tính Grad-CAM cho lớp dự đoán cao nhất và trả về (ảnh phủ CAM, tên lớp, xác suất)."""
    tf_eval = get_transforms(train=False, img_size=cfg['img_size'])
    pil_img = Image.open(IMG_DIR / file_name).convert('RGB')
    x = tf_eval(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = model(x).softmax(1)[0]
        pred_idx = int(probs.argmax().item())
        pred_prob = float(probs[pred_idx].item())

    target_layers = lay_target_layer(model, cfg['model'])
    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred_idx)])[0]

    rgb_float = anh_hien_thi(file_name, cfg['img_size'])
    cam_img = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
    return cam_img, classes[pred_idx], pred_prob


def chon_mau_minh_hoa(exp_ref='E5_efficientnet_b0', seed=42, n_dung=4, n_sai=4):
    """Chọn ảnh test tiêu biểu: n_dung ảnh dự đoán đúng (cả chó & mèo) và n_sai ảnh dự đoán sai."""
    df = pd.read_csv(EXP_DIR / exp_ref / f'test_pred_seed{seed}.csv')

    # Ưu tiên lấy đa dạng lớp đúng với độ tin cậy cao
    dung_df = df[df['dung'] == 1].sort_values('prob', ascending=False)
    mau_dung = []
    seen = set()
    for _, r in dung_df.iterrows():
        if r['true'] not in seen:
            mau_dung.append((r['file'], r['true']))
            seen.add(r['true'])
        if len(mau_dung) >= n_dung:
            break

    # Ưu tiên các cặp nhầm phổ biến nhất nhưng mỗi nhãn thật lấy 1 ví dụ
    sai_df = df[df['dung'] == 0].copy()
    pair_counts = sai_df.groupby(['true', 'pred']).size().to_dict()
    sai_df['pair_freq'] = [pair_counts[(t, p)] for t, p in zip(sai_df['true'], sai_df['pred'])]
    sai_df = sai_df.sort_values(['pair_freq', 'prob'], ascending=[False, False])
    mau_sai = []
    seen_sai = set()
    for _, r in sai_df.iterrows():
        if r['true'] not in seen_sai:
            mau_sai.append((r['file'], r['true']))
            seen_sai.add(r['true'])
        if len(mau_sai) >= n_sai:
            break
    return mau_dung, mau_sai


def ve_luoi_gradcam(samples, exps, seed, tieu_de, out_path):
    """Vẽ lưới Grad-CAM: mỗi hàng 1 ảnh, cột đầu ảnh gốc, các cột sau là từng thí nghiệm."""
    loaded = []
    for exp_name, nhan in exps:
        ckpt = EXP_DIR / exp_name / f'best_model_seed{seed}.pt'
        if ckpt.exists():
            model, cfg, classes, device = nap_model(exp_name, seed=seed)
            loaded.append((exp_name, nhan, model, cfg, classes, device))

    n_rows, n_cols = len(samples), 1 + len(loaded)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 3.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (fname, true_cls) in enumerate(samples):
        ax0 = axes[r, 0]
        ax0.imshow(anh_hien_thi(fname))
        ax0.set_title(f'Ảnh gốc\nThật: {true_cls}', fontsize=9.5, fontweight='bold')
        ax0.axis('off')

        for c, (_, nhan, model, cfg, classes, device) in enumerate(loaded, start=1):
            cam_img, pred_cls, prob = tinh_gradcam(model, cfg, classes, fname, device)
            ax = axes[r, c]
            ax.imshow(cam_img)
            dung = pred_cls == true_cls
            mau_chu = '#15803d' if dung else '#b91c1c'
            ax.set_title(f'{nhan}\nĐoán: {pred_cls} ({prob:.2f})', fontsize=9, color=mau_chu)
            ax.axis('off')

    plt.suptitle(tieu_de, fontsize=13.5, fontweight='bold')
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main():
    exps = [
        ('E1_baseline', 'E1 SimpleCNN'),
        ('E2_resnet18_full', 'E2 ResNet-18'),
        ('E5_efficientnet_b0', 'E5 EfficientNet-B0'),
    ]
    mau_dung, mau_sai = chon_mau_minh_hoa(exp_ref='E5_efficientnet_b0', seed=42, n_dung=4, n_sai=4)
    p1 = ve_luoi_gradcam(mau_dung, exps, 42, 'Grad-CAM trên các mẫu kiểm thử dự đoán ĐÚNG (seed 42)',
                         FIG_DIR / 'eval_gradcam_dung.png')
    p2 = ve_luoi_gradcam(mau_sai, exps, 42, 'Grad-CAM trên các mẫu kiểm thử dự đoán SAI ở mô hình tốt nhất (seed 42)',
                         FIG_DIR / 'eval_gradcam_sai.png')
    print('Đã lưu Grad-CAM đúng:', p1)
    print('Đã lưu Grad-CAM sai :', p2)


if __name__ == '__main__':
    main()
