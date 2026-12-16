"""Demo Gradio: nhận diện 37 giống chó mèo (Oxford-IIIT Pet).

Cách chạy (đứng ở thư mục gốc project Nhom14_PhanLoaiGiongChoMeo):
    C:\Users\dbt09\anaconda3\envs\petbreed\python.exe app.py
Sau đó mở trình duyệt vào địa chỉ http://127.0.0.1:7860
"""

import sys
from pathlib import Path

import torch
import gradio as gr

# Thêm thư mục gốc project vào đường dẫn để import được models/ và data/
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.factory import build_model   # dựng kiến trúc giống lúc train
from data.dataset import get_transforms  # biến đổi ảnh giống lúc test

# ---------------------------------------------------------------------------
# Danh sách model hiển thị trong demo
# ---------------------------------------------------------------------------
MODELS = {
    "E5 - EfficientNet-B0 fine-tune toàn bộ": ROOT / "experiments" / "E5_efficientnet_b0" / "best_model_seed42.pt",
    "E2 - ResNet-18 fine-tune toàn bộ": ROOT / "experiments" / "E2_resnet18_full" / "best_model_seed42.pt",
    "E4 - ResNet-18 đóng băng backbone": ROOT / "experiments" / "E4_resnet18_frozen" / "best_model_seed42.pt",
    "E3 - ResNet-18 không augmentation": ROOT / "experiments" / "E3_resnet18_noaug" / "best_model_seed42.pt",
    "E1 - CNN tự xây (baseline)": ROOT / "experiments" / "E1_baseline" / "best_model_seed42.pt",
}

# Chỉ giữ những model có file checkpoint thật, tránh lỗi khi file chưa tồn tại
MODELS = {ten: path for ten, path in MODELS.items() if path.exists()}
if not MODELS:
    raise FileNotFoundError("Không tìm thấy file checkpoint nào, kiểm tra lại đường dẫn trong MODELS.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Bộ nhớ đệm: model nào đã nạp rồi thì không nạp lại lần nữa
_cache = {}


def load_model(ten_model):
    """Nạp model từ checkpoint, trả về (model, transform, classes)."""
    if ten_model in _cache:
        return _cache[ten_model]

    # weights_only=False vì file .pt có lưu cả cfg và classes (file do nhóm tự tạo nên an toàn)
    ckpt = torch.load(MODELS[ten_model], map_location=DEVICE, weights_only=False)
    cfg, classes = ckpt["cfg"], ckpt["classes"]

    # pretrained=False: không cần tải trọng số ImageNet vì sẽ nạp trọng số đã train của nhóm
    model = build_model(cfg["model"], num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()   # eval(): tắt dropout, BatchNorm dùng thống kê đã học

    # Dùng đúng phép biến đổi lúc test: Resize -> CenterCrop -> Normalize
    transform = get_transforms(train=False, img_size=cfg.get("img_size", 224))

    _cache[ten_model] = (model, transform, classes)
    return _cache[ten_model]


def ten_dep(ten_lop):
    """Đổi tên lớp cho dễ đọc, ví dụ 'american_bulldog' -> 'American Bulldog'."""
    return ten_lop.replace("_", " ").title()


@torch.no_grad()   # không tính gradient khi dự đoán, chạy nhanh và tốn ít bộ nhớ hơn
def du_doan(anh, ten_model):
    """Nhận ảnh (PIL) và tên model, trả về top 5 giống kèm xác suất."""
    if anh is None:
        return {}
    model, transform, classes = load_model(ten_model)

    x = transform(anh.convert("RGB")).unsqueeze(0).to(DEVICE)   # thêm chiều batch: [1, 3, 224, 224]
    xac_suat = torch.softmax(model(x), dim=1)[0]                  # đổi logits thành xác suất

    top_p, top_i = xac_suat.topk(5)
    # gr.Label nhận dict {tên lớp: xác suất} và tự vẽ thanh phần trăm
    return {ten_dep(classes[i]): float(p) for p, i in zip(top_p.tolist(), top_i.tolist())}


# ---------------------------------------------------------------------------
# Giao diện
# ---------------------------------------------------------------------------
with gr.Blocks(title="Nhóm 14 - Phân loại giống chó mèo") as demo:
    gr.Markdown(
        "# Phân loại 37 giống chó mèo\n"
        "Nhóm 14 · Tập dữ liệu Oxford-IIIT Pet. "
        "Tải ảnh một con chó hoặc mèo lên, chọn model rồi bấm **Dự đoán**."
    )
    with gr.Row():
        with gr.Column():
            anh_vao = gr.Image(type="pil", label="Ảnh chó / mèo")
            chon_model = gr.Dropdown(
                choices=list(MODELS.keys()),
                value=list(MODELS.keys())[0],
                label="Chọn model",
            )
            nut = gr.Button("Dự đoán", variant="primary")
        with gr.Column():
            ket_qua = gr.Label(num_top_classes=5, label="Top 5 dự đoán")

    nut.click(du_doan, inputs=[anh_vao, chon_model], outputs=ket_qua)


if __name__ == "__main__":
    demo.launch()
