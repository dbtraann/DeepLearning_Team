# Đề tài cuối kỳ – Phân loại 37 giống chó mèo trên tập Oxford-IIIT Pet

So sánh CNN huấn luyện từ đầu và Transfer Learning với ResNet-18, cài đặt bằng PyTorch.

**Nhóm 14:** Đào Bảo Trân (3123580055), Phạm Thị Hồng Vân (3123580063, nhóm trưởng)

## Bài toán
Phân loại ảnh chó/mèo vào 37 giống (25 giống chó, 12 giống mèo).
- Input: ảnh RGB một con chó hoặc mèo
- Output: tên giống (1 trong 37 lớp) kèm xác suất

## Dữ liệu
Oxford-IIIT Pet Dataset (Parkhi và cộng sự, CVPR 2012) – https://www.robots.ox.ac.uk/~vgg/data/pets/ – giấy phép CC BY-SA 4.0.
- trainval: 3680 ảnh, test: 3669 ảnh, 37 lớp
- Dữ liệu không đưa lên repo. Notebook tự tải bằng `torchvision.datasets.OxfordIIITPet(..., download=True)`.
