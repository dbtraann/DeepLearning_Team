# BTL01 - Function Approximation MLP

Xấp xỉ hàm mật độ Gaussian 2 chiều bằng mạng MLP, cài đặt bằng PyTorch.

## Cài đặt

```
cd BTL01_Function_Approximation_MLP
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Chạy chương trình

Chạy các lệnh sau trong thư mục BTL01_Function_Approximation_MLP:

```
python -m src.data
python -m experiments.run_A
python -m experiments.run_B
python -m experiments.run_C
```

Lệnh đầu sinh dữ liệu và vẽ hình dữ liệu, các lệnh sau chạy thí nghiệm A, B và C. Có thể thêm --quick để chạy thử nhanh hoặc --seeds để đổi danh sách seed.

Để xem notebook demo: pip install notebook, sau đó chạy jupyter notebook demo.ipynb.

## Thư mục

- src: code chính gồm cấu hình, sinh dữ liệu, mô hình MLP, huấn luyện và chạy thí nghiệm
- experiments: các file chạy từng thí nghiệm
- data: dữ liệu train 2000 mẫu, valid 200 mẫu, test 100 mẫu
- results: hình, bảng kết quả, log và model đã lưu của từng thí nghiệm

## Cấu hình chung

Dữ liệu sinh với seed 42. Mô hình baseline có 1 tầng ẩn 10 nơ-ron, hàm kích hoạt tanh, đầu ra tuyến tính. Huấn luyện bằng Adam với learning rate 0.01, batch size 64, MSELoss, tối đa 2000 epoch và early stopping sau 100 epoch không cải thiện trên tập validation. Mỗi cấu hình chạy 3 seed là 0, 1, 2.
