# Phân loại 37 giống chó mèo trên tập Oxford-IIIT Pet

Đề tài so sánh mạng tích chập huấn luyện từ đầu SimpleCNN và học chuyển giao với ResNet-18, kết hợp các thí nghiệm cắt bỏ thành phần và mở rộng kiến trúc EfficientNet-B0. Toàn bộ mã nguồn được cài đặt bằng PyTorch và torchvision.

**Nhóm 14**
- Đào Bảo Trân — MSSV: `3123580055`, Thành viên
- Phạm Thị Hồng Vân — MSSV: `3123580063`, Nhóm trưởng

---

## 1. Bài toán và Câu hỏi nghiên cứu

Bài toán đặt ra là phân loại ảnh màu RGB của thú cưng vào 37 lớp giống, gồm 25 giống chó và 12 giống mèo.
- **Đầu vào:** Ảnh RGB chuẩn hóa thành tensor kích thước `3 × 224 × 224` theo kỳ vọng và độ lệch chuẩn của ImageNet.
- **Đầu ra:** Nhãn giống thuộc 1 trong 37 lớp kèm phân bố xác suất qua hàm softmax.

Các câu hỏi nghiên cứu và phạm vi thực nghiệm:
- **RQ1:** Học chuyển giao với ResNet-18 khởi tạo từ ImageNet ở E2 có cải thiện Test Macro-F1 so với SimpleCNN huấn luyện từ đầu ở E1 hay không, khi giữ cố định tập chia dữ liệu, tiền xử lý và ngân sách 30 epoch.
- **RQ2:** Phép tăng cường dữ liệu ở E3 và chiến lược đóng băng phần thân mạng ở E4 đóng góp bao nhiêu vào hiệu năng tổng quát hóa, mức độ quá khớp và chi phí huấn luyện so với E2.
- **Mở rộng E5:** Đối chiếu hiệu năng và chi phí tính toán giữa kiến trúc EfficientNet-B0 ở E5 và ResNet-18 ở E2.

---

## 2. Cấu trúc thư mục

```text
Nhom14_PhanLoaiGiongChoMeo/
├── configs/                # Tệp cấu hình JSON cho E1–E5
├── data/
│   ├── prepare_split.py    # Loại ảnh trùng từ EDA và chia tập train, val, test
│   ├── dataset.py          # PyTorch Dataset và chuỗi tiền xử lý ảnh
│   └── splits/             # train.csv, val.csv, test.csv cố định
├── models/
│   ├── simple_cnn.py       # Kiến trúc SimpleCNN gồm 398.405 tham số
│   └── factory.py          # Hàm khởi tạo SimpleCNN, ResNet-18 và EfficientNet-B0
├── train/
│   └── train.py            # Vòng lặp huấn luyện, AMP, dừng sớm, ghi log và đo độ trễ
├── evaluate/
│   ├── summary.py          # Tổng hợp bảng E1–E5, đường cong, F1 theo loài và ma trận nhầm lẫn
│   └── gradcam.py          # Trực quan hóa vùng tập trung Grad-CAM
├── experiments/            # Nhật ký huấn luyện, dự đoán test và metrics của E1–E5
├── notebooks/              # Các notebook 01–08 từ EDA, thực nghiệm đến phân tích lỗi
├── figures/                # Biểu đồ EDA, đường cong học tập, ma trận nhầm lẫn và Grad-CAM
├── results/                # Bảng thống kê EDA và bảng tổng hợp đánh giá
├── app.py                  # Ứng dụng minh họa Gradio so sánh 5 mô hình E1–E5
├── requirements.txt
└── README.md
```

---

## 3. Dữ liệu và Phân chia tập

Bộ dữ liệu Oxford-IIIT Pet gồm 7.349 ảnh JPEG thuộc 37 giống, trong đó phân chia chính thức gồm 3.680 ảnh trainval và 3.669 ảnh test.

- Ba ảnh định dạng RGBA có kênh alpha bằng 255 tại mọi điểm ảnh được chuyển đồng nhất về RGB.
- Kiểm tra ảnh trùng lặp bằng perceptual hash ở ngưỡng Hamming nhỏ hơn hoặc bằng 4 phát hiện 45 cặp trùng hoặc gần trùng, gồm 24 cặp rò rỉ giữa trainval và test. Nhóm loại bỏ 35 ảnh trùng tương ứng khỏi tập trainval theo danh sách tại `results/anh_trung_can_loai.csv` và giữ nguyên hoàn toàn tập test.
- Tập trainval còn lại gồm 3.645 ảnh được chia phân tầng theo lớp với tỉ lệ 80/20 tại seed 42:
  - `train`: 2.916 ảnh, từ 72 đến 80 ảnh mỗi lớp.
  - `val`: 729 ảnh, từ 18 đến 20 ảnh mỗi lớp.
  - `test`: 3.669 ảnh, từ 88 đến 100 ảnh mỗi lớp, chỉ dùng một lần để đánh giá cuối cùng.
- Ảnh gốc và tệp trọng số `.pt` không lưu trên GitHub theo cấu hình `.gitignore`.

---

## 4. Hướng dẫn cài đặt và Tái lập thực nghiệm

### 4.1. Cài đặt môi trường

Yêu cầu Python 3.12 trở lên và GPU NVIDIA hỗ trợ CUDA:

```powershell
# Cài đặt PyTorch và torchvision phù hợp phiên bản CUDA của máy, ví dụ CUDA 12.6
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Cài đặt các thư viện phụ trợ
pip install -r requirements.txt
```

### 4.2. Tải dữ liệu và chuẩn bị tập chia

Thực thi từ thư mục `Nhom14_PhanLoaiGiongChoMeo`:

```powershell
python -c "from torchvision.datasets import OxfordIIITPet; OxfordIIITPet('data/raw', split='trainval', download=True)"
```

Các tệp chia tập chuẩn đã được lưu tại `data/splits/`. Để tạo lại từ đầu:

```powershell
python -m data.prepare_split
```

### 4.3. Huấn luyện và đánh giá E1–E5

Mỗi thí nghiệm chạy lặp lại trên 3 hạt giống ngẫu nhiên 42, 123 và 2026 với kích thước lô 32, bộ tối ưu AdamW, hệ số weight decay 0,0001, lịch học CosineAnnealingLR tối đa 30 epoch, dừng sớm với patience 7 theo valid Macro-F1 và độ chính xác hỗn hợp AMP:

```powershell
python -m train.train --config configs/E1_baseline.json
python -m train.train --config configs/E2_resnet18_full.json
python -m train.train --config configs/E3_resnet18_noaug.json
python -m train.train --config configs/E4_resnet18_frozen.json
python -m train.train --config configs/E5_efficientnet_b0.json
```

Để chạy riêng một hạt giống ngẫu nhiên, bổ sung tham số `--seed 42` vào cuối câu lệnh.

### 4.4. Tổng hợp kết quả và phân tích lỗi

```powershell
# Lập bảng tổng hợp E1–E5, đường cong, F1 nhóm chó mèo, ảnh con vật nhỏ và ma trận nhầm lẫn
python -m evaluate.summary

# Sinh hình trực quan hóa Grad-CAM so sánh E1, E2 và E5 khi có sẵn trọng số .pt cục bộ
python -m evaluate.gradcam
```

Quy trình thực nghiệm cũng được trình bày tuần tự trong 8 notebook tại `notebooks/`: `01_eda.ipynb`, `02_kiem_tra_pipeline.ipynb`, `03_E1_SimpleCNN.ipynb`, `04_E2_ResNet18_Full.ipynb`, `05_E3_ResNet18_NoAug.ipynb`, `06_E4_ResNet18_Frozen.ipynb`, `07_E5_EfficientNetB0.ipynb` và `08_tong_hop_phan_tich_loi.ipynb`.

### 4.5. Khởi chạy ứng dụng minh họa Gradio

Sau khi đã có tệp trọng số `best_model_seed42.pt` trong các thư mục `experiments/<exp_name>/`, chạy lệnh sau để mở giao diện web so sánh trực tiếp năm mô hình tại địa chỉ `http://127.0.0.1:7860`:

```powershell
python app.py
```

---

## 5. Kết quả thực nghiệm trên 3 hạt giống 42, 123, 2026

| Thí nghiệm | Thiết lập chính | Tổng tham số | Tham số huấn luyện | Valid Macro-F1 | Test Accuracy | Test Macro-F1 | Thời gian train, giây | Độ trễ, ms/ảnh |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | SimpleCNN từ đầu, có tăng cường | 398.405 | 398.405 | 0,3267 ± 0,0143 | 0,2492 ± 0,0145 | 0,2375 ± 0,0184 | 153,3 ± 1,5 | 1,64 ± 0,10 |
| E2 | ResNet-18 fine-tune toàn bộ, có tăng cường | 11.195.493 | 11.195.493 | 0,9178 ± 0,0083 | 0,8826 ± 0,0078 | 0,8808 ± 0,0083 | 132,1 ± 40,1 | 2,84 ± 0,25 |
| E3 | ResNet-18 fine-tune toàn bộ, bỏ tăng cường | 11.195.493 | 11.195.493 | 0,9177 ± 0,0110 | 0,8859 ± 0,0038 | 0,8835 ± 0,0041 | 72,2 ± 7,5 | 2,63 ± 0,41 |
| E4 | ResNet-18 đóng băng backbone, có tăng cường | 11.195.493 | 18.981 | 0,9333 ± 0,0041 | 0,8878 ± 0,0043 | 0,8860 ± 0,0052 | 225,6 ± 38,1* | 5,52 ± 2,13* |
| E5 | EfficientNet-B0 fine-tune toàn bộ, có tăng cường | 4.054.945 | 4.054.945 | 0,9409 ± 0,0030 | 0,9051 ± 0,0068 | 0,9039 ± 0,0068 | 175,7 ± 82,5 | 6,13 ± 0,13 |

*Ghi chú:* E1, E2, E3 và E5 chạy trên GPU NVIDIA GeForce RTX 4060 Laptop với Python 3.13.3 và PyTorch 2.14.1+cu126; E4 chạy trên phần cứng khác nên không so sánh trực tiếp thời gian huấn luyện và độ trễ với bốn thí nghiệm còn lại.

---

## 6. Trọng số đã huấn luyện

Các tệp trọng số `best_model_seed<S>.pt` không đưa lên GitHub mà lưu trữ ngoài tại đường dẫn:
- Đường dẫn tải trọng số: https://drive.google.com/drive/folders/1hqyfHSLAr6C19Y5FV0TqYns_13AtPDYa
- Sau khi tải về, đặt từng tệp vào đúng thư mục `experiments/<exp_name>/` để đánh giá lại hoặc chạy `evaluate/gradcam.py`.

---

## 7. Nguồn dữ liệu, trọng số pretrained và tài liệu tham khảo

- **Dữ liệu:** O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, *Cats and Dogs*, CVPR 2012 — https://www.robots.ox.ac.uk/~vgg/data/pets/ — giấy phép CC BY-SA 4.0.
- **Trọng số pretrained:** `ResNet18_Weights.IMAGENET1K_V1` theo K. He et al., CVPR 2016 và `EfficientNet_B0_Weights.IMAGENET1K_V1` theo M. Tan và Q. V. Le, ICML 2019 từ thư viện torchvision.
- **Thư viện tham khảo:** PyTorch và torchvision tại https://pytorch.org/vision/stable/models.html, `pytorch-grad-cam` tại https://github.com/jacobgil/pytorch-grad-cam, `scikit-learn` tại https://scikit-learn.org/, `imagehash` tại https://github.com/JohannesBuchner/imagehash và Gradio tại https://www.gradio.app.

---

## 8. Công cụ AI được sử dụng

- **Claude:** Hỗ trợ tham khảo cú pháp, gợi ý và sửa lỗi mã nguồn.
- **ChatGPT:** Hỗ trợ rà soát nội dung báo cáo, slide và tài liệu hướng dẫn.




