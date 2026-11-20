# BTL02 - Emotion Recognition

Nhận diện cảm xúc khuôn mặt trên bộ dữ liệu FER2013 bằng mạng CNN, cài đặt bằng PyTorch.

## Dữ liệu

Bộ FER2013 gồm 35.887 ảnh xám 48x48, chia 7 lớp cảm xúc: 0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral. Cột Usage chia dữ liệu thành Training (28.709 ảnh), PublicTest (3.589 ảnh, dùng làm validation) và PrivateTest (3.589 ảnh, dùng làm test).

File dữ liệu không đưa lên repo, cách lấy xem trong data/README.md.

## Thư mục

data: nơi đặt file fer2013.csv

## Phân công

Đào Bảo Trân: xử lý dữ liệu, xây dựng mô hình, slide

Phạm Thị Hồng Vân: trực quan hóa filter, chạy thực nghiệm, nhật ký thực nghiệm, báo cáo
