# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO). Mỗi vòng train lại từ cùng weight trên toàn bộ ảnh pool đã gán đến vòng đó. Cấu hình so sánh dùng 50 epoch, kích thước ảnh 640 và `freeze=23`.
- **Số ảnh test và số box theo lớp** Bộ test cố định gồm 30 ảnh với 104 box, trong đó có 83 `car`, 11 `truck` và 10 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng danh sách do `al.py init --seed 42` tạo. Lệnh lấy ảnh luân phiên từ các đoạn ghi và giữ khoảng cách ít nhất 3 giây giữa hai ảnh cùng đoạn. Cách chọn này giúp bộ train ban đầu có nhiều bối cảnh và giảm số ảnh liên tiếp gần giống nhau.
- **Quy ước tôi dùng cho trường hợp khó** Khi phân vân giữa `car` và `truck`, tôi nhìn cabin và kiểu thùng trước khi chọn lớp, rồi vẽ box sát phần xe nhìn thấy. Ở `d19_037.jpg`, tôi giữ pickup thùng thấp là `car` và dừng box ở đuôi xe, trước phần rơ-moóc. Ở `d19_051.jpg`, tôi bỏ box `truck` mà model vẽ quanh rơ-moóc lưới. Ở `d19_133.jpg`, tôi gán `truck` cho xe thùng trắng và mở rộng box từ phần dưới lên tới thùng xe.

## 2. Kết quả từng phase

AP50 đo chất lượng phát hiện của từng lớp tại ngưỡng IoU 0,50. mAP50 là trung bình AP50 của ba lớp trên cùng bộ test. Precision, recall và F1 trong bảng dùng ngưỡng tin cậy 0,25.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.823 | 0.878 | 0.827 | 0.851 | 0.895 | 0.702 | 0.872 |
| round0 | 20 | 0.745 | 0.862 | 0.779 | 0.818 | 0.896 | 0.543 | 0.797 |
| round1 | 35 | 0.778 | 0.875 | 0.808 | 0.840 | 0.907 | 0.578 | 0.849 |
| round2 | 50 | 0.752 | 0.833 | 0.817 | 0.825 | 0.911 | 0.495 | 0.848 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 62 / 0 / 0 / 2 / 8 | `d19_089.jpg`, điểm bất định 0,8945. Nhiều xe đỗ sát nhau và ngược sáng. Ánh chói cùng bóng cây có thể làm ranh giới giữa các xe khó nhận ra. |
| round2 | 15/15 | 49 / 1 / 0 / 7 / 2 | `d19_133.jpg`, điểm bất định 0,7533. Box gợi ý lớp `car` chỉ ôm phần dưới của xe tải thùng trắng. Phần thân dưới nằm trong vùng tối, trong khi phần thùng sáng hơn, có thể khiến model không bao được cả xe. |

Điểm bất định lấy từ `scores.csv` của model ở vòng liền trước. Thống kê box lấy từ `labels/round1.edits.json` và `labels/round2.edits.json`.

## 4. Phân tích

- **So sánh với baseline COCO.** mAP50 lần lượt là 0,823 ở baseline, 0,745 ở vòng 0, 0,778 ở vòng 1 và 0,752 ở vòng 2. Vòng 1 phục hồi một phần so với vòng 0. Vòng 2 giảm 0,026 so với vòng 1 dù tập train tăng từ 35 lên 50 ảnh. Vòng 2 thấp hơn baseline khoảng 0,071 mAP50.
- **Thay đổi theo lớp.** Từ baseline đến vòng 2, AP50 của `car` tăng từ 0,895 lên 0,911, `pedestrian` giảm từ 0,872 xuống 0,848 và `truck` giảm nhiều nhất, từ 0,702 xuống 0,495. Ở ngưỡng tin cậy 0,25, vòng 2 phát hiện đúng 5/11 xe tải. Tập train cuối có 142 box `car` và 9 box `truck`, nên độ mất cân bằng là một giả thuyết cho kết quả thấp của lớp xe tải. Dự đoán sai lớp ở ảnh dưới cũng cho thấy model có thể nhầm giữa pickup và xe tải.
- **Bỏ sót ở `d19_035.jpg`.** Vòng 2 không có dự đoán `car` khớp với chiếc xe trắng ở xa gần giữa ảnh tại ngưỡng tin cậy 0,25. Box nhãn cao khoảng 16 px trên ảnh gốc. Vật thể nhỏ và ở xa có thể khiến model bỏ sót.
- **Nhận nhầm ở `d19_037.jpg`.** Vòng 2 dự đoán chiếc pickup trắng là `truck` với độ tin cậy 0,3574. Nhãn test là `car`, dù box dự đoán có IoU khoảng 0,92 với box nhãn. Thùng sau và giá chở đồ có thể khiến model nhầm pickup với xe tải.
- **Khác biệt giữa cách chọn ảnh.** Vòng 0 lấy ảnh trải theo đoạn ghi. Vòng 1 và 2 ưu tiên dự đoán bất định nên lấy được các cảnh như xe đỗ dày trong vùng chói ở `d19_089.jpg`, xe tải trong vùng tối ở `d19_133.jpg` và cả hai ảnh vòng 2 có 0 box ở ngưỡng chấm điểm chọn ảnh là `d19_048.jpg` và `d19_061.jpg`. Sau duyệt, 30 ảnh bổ sung có 109 box `car` và 4 box `truck`. Trong lần chạy này, ưu tiên ảnh bất định vẫn bổ sung chủ yếu là xe con.

## 5. Giới hạn

- **Phạm vi bộ test.** 30 ảnh từ ba đoạn ghi chỉ phản ánh một số bối cảnh đường phố. Các ảnh cùng đoạn có thể giống nhau, nên kết quả khó đại diện cho đường khác, thời tiết khác hoặc góc camera khác. Bộ test chỉ có 11 box xe tải và 10 box người đi bộ, nên vài trường hợp đúng hoặc sai có thể làm chỉ số của từng lớp thay đổi đáng kể.
- **Điểm dừng và hai giờ bổ sung.** Tôi dừng sau vòng 2 vì đã hoàn tất các vòng bắt buộc và có kết quả trên cùng bộ test. Nếu có thêm hai giờ, tôi sẽ dành 35 phút duyệt ảnh vòng 3, tập trung vào pickup, van chở hàng và xe tải bị che. Tôi dành khoảng 60 phút để train vòng 3 với cùng weight khởi tạo và cấu hình, rồi 25 phút để so sánh AP50 lớp `truck`, số xe tải bị bỏ sót và số lần nhầm `car` với `truck` trên bộ test đã chốt. Tôi sẽ đối chiếu lại các ảnh như `d19_037.jpg` để xem lỗi cụ thể có giảm không.
