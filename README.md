# PBL5 — CustomCNN K7 và ESP32

Mã CNN K7 do Tấn Vỹ huấn luyện để học và so sánh, web giám sát ảnh/video/webcam và firmware ESP32. Không thay CNN bằng mô hình khác. Kho này tách biệt với Deep-learning_CNN.

```bat
py -3.12 -m venv CNN\.venv
CNN\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
CNN\.venv\Scripts\python.exe -m pip install -r CNN\requirements.txt
CHAY_WEB_DIEU_KHIEN.cmd
```

Mở http://127.0.0.1:8765. Checkpoint cần cho nhận diện có trong kho; không cần dataset để chạy ảnh/video/webcam. Dataset HomeFire và môi trường Python không đưa vào Git.

Để dùng ESP/Firebase, trong pbl5lan2/Fire_Alarm_Restore_v2/Fire_Alarm_Restore_v2: sao chép include/secrets.example.h thành include/secrets.h và firebase-config.local.example.json thành firebase-config.local.json, rồi điền cấu hình của bạn. Hai file riêng này được Git bỏ qua. Nạp firmware bằng PlatformIO khi cần; khởi động web không tự nạp firmware.

CNN → TFT/còi: bấm **Kết nối ESP32** trên web, rồi chọn ảnh, video hoặc webcam. Kết quả CNN K7 được gửi qua `/cnn_alarm/latest` để TFT hiển thị lửa/khói. Khi hộp bao lửa chiếm ít nhất 15% diện tích ảnh, còi được yêu cầu bật: video/webcam cần 3 khung liên tiếp có vùng lửa trùng nhau; ảnh tĩnh dùng 1 kết quả. Khói trên video/webcam cũng cần 3 khung xác nhận. “Gần” là ước lượng bằng kích thước trong ảnh, không phải khoảng cách đo bằng mét; thay đổi góc nhìn/zoom hoặc dùng ảnh/video ghi sẵn có thể kích còi.

Bấm **Dừng**, tạm dừng hoặc chuyển nguồn để ngừng cảnh báo CNN. Mỗi kết quả có hạn 10 giây theo uptime của đúng phiên khởi động ESP; mất mạng hoặc ngừng nhận diện không giữ còi CNN vô hạn. Ảnh tĩnh cũng chỉ có hiệu lực trong thời hạn này, không tự gia hạn. Nút Reset của ESP được ưu tiên. Kênh CNN chỉ thêm yêu cầu còi và thông tin TFT; logic cảm biến/bơm và lệnh điều khiển riêng vẫn hoạt động như cũ. Quyền Firebase của tài khoản ESP cần cho phép đọc/ghi `/cnn_alarm/latest`; web hiển thị lỗi nếu gửi bị từ chối.

Mã chính: CNN/ (mô hình), pbl5lan2/ (nhúng), integration/ (web), tools/ (công cụ). Mở MO_CODE_BAO_CAO.cmd để xem mã cùng một chỗ. Tài liệu/báo cáo đã được bỏ khỏi kho.
