# Nhận xét thí nghiệm A và B

Số liệu lấy từ file summary_table.csv trong thư mục exp_A và exp_B. Mỗi cấu hình chạy 3 seed, lấy trung bình và độ lệch chuẩn. Mô hình được chọn theo tập validation, tập test chỉ dùng để đánh giá cuối.

Phương sai của y trên tập train khoảng 3.4e-3, nếu mô hình chỉ đoán một giá trị trung bình thì MSE sẽ cỡ này. Đỉnh của hàm khoảng 0.27.

## Thí nghiệm A: số mẫu huấn luyện

Mô hình 1 tầng ẩn 10 nơ-ron, cho A thay đổi từ 200 đến 2000.

Test MSE trung bình theo A:
- A = 200: 1.07e-4
- A = 400: 7.30e-5
- A = 600: 2.91e-5
- A = 800: 3.54e-5
- A = 1000: 6.01e-5
- A = 1200: 5.87e-5
- A = 1400: 5.88e-5
- A = 1600: 2.56e-5
- A = 1800: 2.89e-5
- A = 2000: 3.64e-5

Nhận xét:
- Khi tăng từ 200 lên 600 mẫu, sai số giảm khoảng 3.7 lần. Với ít mẫu, sai số trên tập valid cao hơn tập train khoảng 40%, mô hình chưa tổng quát tốt.
- Từ khoảng 600 mẫu trở đi sai số gần như không giảm nữa, dao động quanh 2e-5 đến 4e-5, và train với valid gần bằng nhau. Lúc này mô hình 10 nơ-ron đã đạt giới hạn của nó, thêm dữ liệu cũng không cải thiện thêm.
- Khi A lớn, độ lệch chuẩn giữa các seed nhỏ hơn, kết quả ổn định hơn.
- Ở A = 1000, 1200, 1400 trung bình bị tăng lên bất thường. Xem từng lần chạy thì thấy seed 2 ở cả ba mức đều dừng ở MSE khoảng 1.3e-4 đến 1.4e-4 sau khoảng 400 epoch, còn seed 0 và 1 chỉ khoảng 2e-5. Có thể seed 2 bị kẹt ở cực tiểu cục bộ nên early stopping dừng sớm. Điều này cho thấy với mạng nhỏ, khởi tạo ban đầu ảnh hưởng khá nhiều đến kết quả.

## Thí nghiệm B: số nơ-ron tầng ẩn

Mô hình 1 tầng ẩn, 2000 mẫu train, cho B thay đổi từ 1 đến 10.

Test MSE trung bình theo B:
- B = 1: 2.74e-3
- B = 2: 1.55e-3
- B = 3: 9.43e-4
- B = 4: 4.85e-4
- B = 5: 2.62e-4
- B = 6: 1.30e-4
- B = 7: 8.94e-5
- B = 8: 7.70e-5
- B = 9: 3.23e-5
- B = 10: 3.64e-5

Nhận xét:
- B nhỏ thì mô hình bị thiếu khớp rõ. Với B = 1, MSE trên train gần bằng phương sai của y, nghĩa là mô hình gần như chỉ đoán một hằng số, không tạo được đỉnh của hàm Gaussian.
- Tăng B thì sai số giảm đều, từ B = 1 đến B = 10 giảm khoảng 75 lần. Giảm mạnh nhất từ B = 1 đến 6, sau đó giảm chậm lại. B = 9 và B = 10 gần như bằng nhau.
- Không thấy hiện tượng quá khớp, sai số train, valid và test gần bằng nhau ở mọi B. Lý do là 2000 mẫu nhiều hơn rất nhiều so với số tham số của mô hình, nhiều nhất chỉ 41 tham số, và dữ liệu không có nhiễu.
- Ở B = 3 có một seed cho kết quả giống B = 2, cũng do khởi tạo không tốt.
- Cấu hình tốt nhất theo validation là B = 9, test MSE khoảng 3.2e-5, RMSE khoảng 0.0056.

## Đánh giá chung

- Mô hình tốt nhất có RMSE khoảng 0.005, rất nhỏ so với đỉnh hàm 0.27. Hình bề mặt xấp xỉ cho thấy MLP học đúng vị trí, độ cao và hướng nghiêng của đỉnh. Sai số còn lại chủ yếu là các gợn nhỏ ở vùng phẳng.
- Trên hình y thật và y dự đoán, các điểm nằm sát đường chéo. Lệch nhiều hơn ở các điểm gần 0 và ở sát đỉnh, mô hình đoán đỉnh hơi thấp hơn thực tế.
- Thời gian train tăng theo số mẫu, từ khoảng 9 giây với 200 mẫu lên khoảng 30 đến 40 giây với 2000 mẫu trên CPU.

## Hạn chế và hướng cải thiện

- Chỉ chạy 3 seed nên một lần chạy xấu có thể làm lệch trung bình. Có thể chạy nhiều seed hơn hoặc xem thêm trung vị.
- Loss dao động khá nhiều do learning rate 0.01 hơi lớn. Có thể chuẩn hóa y trước khi train hoặc giảm learning rate dần.
- Chưa thấy quá khớp trong thí nghiệm B. Có thể thử B lớn hơn nhiều, ví dụ 50 hay 100, kết hợp ít mẫu train hơn.
- Có thể thử thêm các hàm kích hoạt khác như ReLU để so sánh.

## Hình có thể dùng

- Bề mặt hàm thật: results/data/true_surface.png
- Ba tập dữ liệu: results/data/datasets_3d.png
- Phân bố x1, x2, y: results/data/train_distributions.png
- Sai số theo A: results/exp_A/exp_A_errors.png
- Thời gian train theo A: results/exp_A/exp_A_train_time.png
- Sai số theo B: results/exp_B/exp_B_errors.png
- Đường loss: results/exp_B/best_loss_curve.png
- y thật và y dự đoán: results/exp_B/best_y_vs_yhat.png
- Bề mặt thật và bề mặt xấp xỉ: results/exp_B/best_surface.png
