# Nhận xét thí nghiệm C

Số liệu lấy từ file summary_table.csv trong thư mục exp_C. Mỗi tầng ẩn có 10 nơ-ron, 2000 mẫu train, các tham số khác giữ như baseline, mỗi cấu hình chạy 3 seed.

## Thí nghiệm C: số tầng ẩn

Test MSE trung bình theo C:
- C = 1: 3.64e-5, RMSE khoảng 0.0060, 41 tham số
- C = 2: 1.09e-6, RMSE khoảng 0.0010, 151 tham số
- C = 3: 1.68e-6, RMSE khoảng 0.0013, 261 tham số
- C = 4: 1.72e-6, RMSE khoảng 0.0012, 371 tham số

Nhận xét:
- Từ 1 lên 2 tầng ẩn, sai số giảm khoảng 33 lần. Đây là mức cải thiện lớn nhất trong cả ba thí nghiệm. Với 1 tầng, mỗi nơ-ron chỉ tạo được một vách theo một hướng. Có thêm tầng thứ hai thì mạng ghép các vách này lại thành đỉnh dễ hơn nhiều.
- Từ 2 tầng trở lên sai số không giảm thêm, 3 và 4 tầng còn hơi cao hơn 2 tầng một chút. Vậy với bài này 2 tầng là đủ.
- Không có quá khớp: sai số train, valid và test gần bằng nhau ở mọi C, dù số tham số tăng tới 371. Dữ liệu 2000 mẫu và không có nhiễu nên mô hình sâu hơn vẫn tổng quát tốt.
- Ở C = 4 độ lệch chuẩn lớn hơn. Seed 0 cho kết quả tốt nhất trong cả thí nghiệm, 4.4e-7, còn seed 1 và 2 dừng sớm ở epoch 191 và 244 với sai số khoảng 2e-6. Mạng sâu hơn nhạy với khởi tạo hơn.
- Không thấy hiện tượng vanishing gradient với 4 tầng. Có thể do mạng vẫn còn nông và Adam tự điều chỉnh bước cập nhật cho từng tham số.

Hội tụ và thời gian train:
- Mạng sâu hơn hội tụ nhanh hơn: epoch tốt nhất trung bình giảm từ khoảng 420 ở 1 tầng xuống khoảng 340 ở 2 tầng và khoảng 225 ở 3, 4 tầng.
- Mỗi epoch chạy lâu hơn khi thêm tầng, từ khoảng 0.063 giây ở 1 tầng lên khoảng 0.09 giây ở 3, 4 tầng.
- Vì số epoch giảm nên tổng thời gian train gần như không đổi, khoảng 30 đến 34 giây mỗi lần chạy.

Lưu ý khi so sánh: khi thêm tầng thì số tham số cũng tăng, từ 41 lên 151. Nhưng ở thí nghiệm B, tăng số nơ-ron của 1 tầng lên 10 thì sai số vẫn còn khoảng 3.6e-5. Còn 2 tầng đã xuống khoảng 1.1e-6, nên phần lớn cải thiện là nhờ độ sâu chứ không chỉ nhờ nhiều tham số hơn.

## Mô hình chọn cuối cùng

Theo validation, cấu hình tốt nhất là C = 2, tức 2 tầng ẩn, mỗi tầng 10 nơ-ron. Valid MSE khoảng 1.0e-6, test MSE khoảng 1.1e-6, test RMSE khoảng 0.001, rất nhỏ so với đỉnh hàm 0.27. Trên hình bề mặt, sai số lớn nhất chỉ khoảng 0.007, chủ yếu ở rìa miền dữ liệu.

## Hình có thể dùng

- Sai số theo C: results/exp_C/exp_C_errors.png
- Thời gian train theo C: results/exp_C/exp_C_train_time.png
- Đường loss của mô hình 2 tầng: results/exp_C/best_loss_curve.png
- y thật và y dự đoán: results/exp_C/best_y_vs_yhat.png
- Bề mặt thật và bề mặt xấp xỉ: results/exp_C/best_surface.png
