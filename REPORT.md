# Báo cáo Day 18

Mã số: 2A202603244
Link fork GitHub: https://github.com/hoangkhiem3523/K5-L23-DAY18-HoangSyKhiem-2A202603244-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows) · NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)

## 1. Dữ liệu và rà nhãn

Quá trình rà nhãn hai tập ảnh thật được thực hiện trực tiếp trên CVAT local theo đúng quy tắc của bài lab, sau đó xuất định dạng CVAT for images 1.1 và đối chiếu bằng lệnh `python scripts/lab.py labels`:

- **Tập `test_real` (24 ảnh, `results/test_labels.xml`)**: tổng cộng **99 `car`, 33 `person`**. So với nhãn gán sẵn YOLO26x: **giữ nguyên 122, chỉnh 8, thêm 2, xóa 13** (kiểm tra trực quan trên `results/test_labels.jpg`).
- **Tập `real_train` (30 ảnh, `results/train_labels.xml`)**: tổng cộng **132 `car`, 13 `person`**. So với nhãn gán sẵn YOLO26x: **giữ nguyên 140, chỉnh 2, thêm 3, xóa 35** (kiểm tra trực quan trên `results/train_labels.jpg`).

Các lỗi phổ biến của nhãn gán sẵn YOLO26x gồm: gán thừa các vật thể quá nhỏ dưới ngưỡng 12×12 pixel (diện tích < 144 px²) ở xa đường chân trời (như ở `r019.jpg`, `r045.jpg`, `r047.jpg`), gán nhầm người đang đi xe đạp/xe máy thành `person`, hoặc vẽ khung thừa ra ngoài phần nhìn thấy của xe bị che khuất (`r015.jpg`); ngược lại bỏ sót một vài đối tượng nhỏ/bị che một phần (`r016.jpg`, `r020.jpg`). Trường hợp khó quyết định nhất là các ô tô đậu san sát nhau bị che phần lớn thân xe ở sát mép khung hình (`r015.jpg`) và người đi bộ đứng xa dưới bóng cây có kích thước xấp xỉ ngưỡng 12×12 pixel (`r019.jpg`, `r020.jpg`), buộc phải phóng to từng khung và chỉ giữ các vật thể nhận diện chắc chắn trên ngưỡng diện tích. Ngoài ra, tập `real_train` mất cân bằng lớp rất rõ (132 `car` nhưng chỉ có 13 `person`), là nguyên nhân trực tiếp khiến model train thuần ảnh thật nhận diện `person` kém.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.4 | 65.2 | 37.5 | 86.4 |
| synth_only | 38.0 | 48.0 | 28.0 | 97.2 |

Model `synth_only` đạt **97.2** AP50 trên tập mô phỏng `test_synth` nhưng tụt mạnh xuống **38.0** AP50 trên ảnh thật `test_real` (chênh lệch **59.2 điểm AP50**, Recall trên ảnh thật chỉ còn **31.8%**). Soát `results/synth_only_misses.jpg` cho thấy model bỏ sót rất nhiều người đi bộ đứng dưới bóng cây hoặc ngược sáng (như ở `r028.jpg` và các ảnh giao lộ có người qua đường), bỏ sót xe tải hộp cỡ lớn và ô tô đậu bị cắt một phần ở sát mép phải (`r015.jpg`), cũng như các ô tô nhỏ ở xa dưới trời nắng gắt (`r020.jpg`). Nguyên nhân chính đến từ khoảng cách miền (domain gap) rất lớn giữa hai tập dữ liệu: phân tích `data/synth.csv` cho thấy 50% ảnh mô phỏng là ban đêm (224/448), 50% có mưa (224/448) và 25% có sương mù (112/448), trong khi toàn bộ ảnh thật đều chụp ban ngày trời quang với ánh sáng tương phản mạnh, bóng cây gắt, phản chiếu kính lái và độ đa dạng hình dáng xe/trang phục cao hơn nhiều so với mô hình 3D bề mặt mịn của CARLA.

## 3. Quá trình thử nghiệm

Toàn bộ các thử nghiệm đều chạy với cùng bộ nhãn đã chốt (`seed=0`), lần lượt thay đổi có kiểm soát từng yếu tố từ trộn dữ liệu, lọc miền thời tiết, augmentation đơn giản đến nâng cao (online và offline), và cuối cùng tối ưu độ phân giải cùng chiến lược đóng băng backbone:

1. **`exp1_mix200` (trộn 200 ảnh synthetic chưa lọc)**: *Giả thuyết* là bổ sung 200 ảnh synthetic ngẫu nhiên (kèm `real=2`, tức 60 lượt ảnh thật) sẽ cung cấp thêm nhiều mẫu `person` mà `real_train` đang thiếu. *Kết quả*: AP50 thật tăng từ **51.4 → 58.6** (+7.2), đặc biệt `person` tăng từ 37.5 → 48.3. *Quyết định*: thử lọc bỏ ảnh đêm và mưa để giảm domain gap thời tiết.
2. **`exp2_mix112_dayclear` (lọc 112 ảnh synthetic ban ngày trời quang)**: *Giả thuyết* là chỉ giữ 112 ảnh `night=0, rain=0` (kèm `real=3`, 90 lượt ảnh thật) sẽ sát miền ảnh thật hơn. *Kết quả*: AP50 thật đạt **54.8** (`car` 69.6, `person` 39.9), thấp hơn `exp1` vì 112 ảnh CARLA sạch ít đa dạng ánh sáng/góc nhìn người đi bộ hơn 200 ảnh, đồng thời lặp `real=3` không có augmentation dễ overfit 13 `person` thật. *Quyết định*: giữ tập gọn `exp2` làm mốc sạch để đo riêng tác động của augmentation đơn giản.
3. **`exp3_aug_simple` (chỉ augmentation đơn giản)**: *Giả thuyết* là bật lật ngang (`fliplr=0.5`), biến đổi màu/sáng (`hsv_h=0.015, hsv_s=0.5, hsv_v=0.4`) và dịch/thu phóng (`translate=0.1, scale=0.4`) sẽ bù đa dạng ánh sáng và kích thước vật thể. *Kết quả*: AP50 thật nhảy vọt từ **54.8 → 62.0** (+7.2 so với `exp2`, +10.6 so với `real_only`; `car` đạt **73.8**, `person` 50.2, Recall 59.8). Soát `results/exp3_aug_simple_batch.jpg` xác nhận vật thể vẫn rõ nét và box bám sát sau khi biến đổi. *Quyết định*: bật thêm augmentation nâng cao ghép ảnh.
4. **`exp4_aug_mosaic` (thêm augmentation nâng cao `mosaic=0.8`)**: *Giả thuyết* là `mosaic=0.8` giúp model học tốt hơn vật thể nhỏ và tình huống che khuất một phần. *Kết quả*: AP50 thật tăng lên **63.8** (+12.4 so với `real_only`), `person` tăng mạnh từ 50.2 → **59.6**, Precision đạt **78.9**. Soát `results/exp4_aug_mosaic_batch.jpg` thấy các khung cắt ghép giữ box đúng vị trí; soát `results/exp4_aug_mosaic_misses.jpg` thấy model đã bắt được hai người đi bộ qua đường và xe tải hộp mà `synth_only` từng bỏ sót, chỉ còn sót chủ yếu xe và người kích thước rất nhỏ ở xa. *Quyết định*: thử thêm augmentation offline (FDA + dán vật thể nhỏ).
5. **`exp5_offline_fda_paste` (augmentation offline `style="fda"` + dán vật thể lên synthetic)**: *Giả thuyết* là dùng FDA mượn phổ màu ảnh thật (`apply_to="synth"`, `copies=1`) kết hợp `paste_car=3, paste_person=2` sẽ thu hẹp thêm domain gap. *Kết quả*: AP50 thật giảm nhẹ còn **62.4** (`car` 68.6, `person` 56.2). Soát `results/exp5_offline_fda_paste_augmented.jpg` thấy rõ nguyên nhân: FDA sinh vệt tối/chói loang trên mặt đường và thân xe buýt CARLA, đồng thời một số xe dán bị đè lên thân xe buýt với viền mờ. *Quyết định*: không dùng FDA; thử tăng độ phân giải `imgsz=640`, mở rộng lên 200 ảnh synthetic ban ngày (`night=0`) và mở khóa backbone (`freeze=0`).
6. **`exp6_imgsz640_unfreeze` (`200` synth ban ngày `night=0`, `real=4`, `imgsz=640`, `freeze=0`, `800` bước)**: *Giả thuyết* là độ phân giải 640 và mở khóa backbone giúp nhận diện tốt vật thể nhỏ ở xa. *Kết quả*: AP50 thật đạt **63.8**, nhưng phân rã từng lớp cho thấy phát hiện rất quan trọng: **`car` tăng vọt lên 77.9** (+9.9 so với `exp4`) và Recall lên 62.1, trong khi **`person` tụt từ 59.6 xuống 49.7**. *Quyết định*: thử kết hợp dán vật thể offline lên ảnh thật (`exp7`) và đồng thời kiểm chứng giả thuyết về `freeze=10` (`exp8`).
7. **`exp7_full_combo` (`exp6` + dán vật thể nhỏ offline trực tiếp lên ảnh thật, `1000` bước)**: *Giả thuyết* là dán `paste_car=3, paste_person=2` kèm jitter nhẹ (`brightness=0.15, contrast=0.15`) lên nền ảnh thật (`apply_to="real"`, `copies=1`) sẽ giúp model quen vật nhỏ trên nền đường thật. *Kết quả*: AP50 thật đạt **63.2** (`car` 73.6, `person` 52.9). Soát `results/exp7_full_combo_augmented.jpg` cho thấy ảnh sạch hơn FDA nhiều, nhưng xe dán vẫn thiếu bóng đổ tự nhiên trên mặt đường nên hơi "lơ lửng", chưa vượt được dữ liệu online sạch. *Quyết định*: loại bỏ offline paste, kiểm chứng trực tiếp giả thuyết `freeze=10` + `imgsz=640`.
8. **`exp8_imgsz640_freeze10` (giữ `freeze=10` + nâng `imgsz=640`, `600` bước trên tập `exp4`)**: *Giả thuyết* là khi `freeze=0` trên 200 ảnh CARLA, backbone bị overfit đặc trưng người 3D và quên đặc trưng người thật sẵn có từ COCO; giữ `freeze=10` kết hợp `imgsz=640` sẽ lấy đồng thời `car` cao của 640px và `person` tốt của backbone pretrained. *Kết quả*: AP50 thật nhảy vọt lên **69.4** (**+18.0** so với `real_only`; `car` đạt **82.6**, `person` 56.2, Recall 68.9, Precision 79.8). Soát `results/exp8_imgsz640_freeze10_misses.jpg` cho thấy hầu hết ô tô xa và xe cắt mép ở `r015.jpg`, `r020.jpg` đã được bắt chính xác. *Quyết định*: mở rộng số ảnh synthetic ban ngày lên 200 ảnh (`night=0`) kèm `real=4` và `800` bước trong khi vẫn giữ `freeze=10` và `imgsz=640`.
9. **`exp9_imgsz640_freeze10_day200` (`real=4`, `200` synth ban ngày `night=0`, `imgsz=640`, `freeze=10`, `800` bước)**: *Giả thuyết* là tăng đa dạng người đi bộ ban ngày từ 112 lên 200 ảnh (có thêm ảnh mưa ban ngày giúp đa dạng ánh sáng/tương phản mà vẫn bỏ toàn bộ ảnh đêm) kết hợp giữ `freeze=10` sẽ đẩy mạnh `person` mà không làm sụt `car`. *Kết quả*: AP50 thật đạt mức cao nhất **76.2** (**+24.8** so với `real_only`; `car` **80.0**, `person` bứt phá lên **72.4**, Recall 66.7, Precision **80.0**, AP50 synth 100.0). Soát `results/exp9_imgsz640_freeze10_day200_misses.jpg` xác nhận hai người đi bộ lớn ở tiền cảnh đã không còn lọt vào nhóm ảnh bỏ sót nặng, đồng thời nhiều người đi bộ dưới bóng cây đã được phát hiện đúng.

## 4. Kết quả và kết luận

Bảng tổng hợp từ `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.4 | 65.2 | 37.5 | 52.3 | 67.6 | 86.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 38.0 | 48.0 | 28.0 | 31.8 | 82.4 | 97.2 |
| exp9_imgsz640_freeze10_day200 | 120+200+0 | 800 | 640 | 10 | 76.2 | 80.0 | 72.4 | 66.7 | 80.0 | 100.0 |
| exp8_imgsz640_freeze10 | 90+112+0 | 600 | 640 | 10 | 69.4 | 82.6 | 56.2 | 68.9 | 79.8 | 99.5 |
| exp4_aug_mosaic | 90+112+0 | 400 | 480 | 10 | 63.8 | 68.0 | 59.6 | 53.8 | 78.9 | 99.5 |
| exp6_imgsz640_unfreeze | 120+200+0 | 800 | 640 | 0 | 63.8 | 77.9 | 49.7 | 62.1 | 78.1 | 99.5 |
| exp7_full_combo | 120+200+30 | 1000 | 640 | 0 | 63.2 | 73.6 | 52.9 | 59.8 | 71.8 | 99.7 |
| exp5_offline_fda_paste | 90+112+112 | 400 | 480 | 10 | 62.4 | 68.6 | 56.2 | 58.3 | 72.0 | 99.5 |
| exp3_aug_simple | 90+112+0 | 400 | 480 | 10 | 62.0 | 73.8 | 50.2 | 59.8 | 75.2 | 98.2 |
| exp1_mix200 | 60+200+0 | 400 | 480 | 10 | 58.6 | 69.0 | 48.3 | 56.1 | 69.2 | 98.7 |
| exp2_mix112_dayclear | 90+112+0 | 400 | 480 | 10 | 54.8 | 69.6 | 39.9 | 54.5 | 71.3 | 99.0 |

**Cấu hình được chọn**: **`exp9_imgsz640_freeze10_day200`**. So với baseline `real_only` (51.4), cấu hình này cải thiện **+24.8 điểm AP50** trên tập `test_real` (lên **76.2**), trong đó `car` tăng từ 65.2 lên **80.0** (+14.8) và `person` tăng từ 37.5 lên **72.4** (+34.9), đồng thời Recall tăng từ 52.3% lên 66.7% và Precision tăng từ 67.6% lên 80.0%. Bốn yếu tố quyết định hiệu quả gồm: (1) lọc bỏ ảnh synthetic ban đêm (`night=0`) nhưng giữ đủ 200 ảnh ban ngày để bổ sung đa dạng `person`, trộn cân bằng với 120 lượt ảnh thật (`real=4`); (2) kết hợp augmentation đơn giản (`fliplr`, `hsv`, `translate`, `scale`) với `mosaic=0.8`; (3) tăng `imgsz=640` để bảo toàn chi tiết vật thể nhỏ ở xa; và (4) giữ `freeze=10` để bảo toàn đặc trưng pretrained trên ảnh thật, tránh để backbone overfit mô hình 3D của CARLA.

**Giới hạn của bằng chứng**: Tất cả 9 thử nghiệm đều được so sánh và lựa chọn dựa trên cùng một tập `test_real` nhỏ gồm 24 ảnh (99 `car`, 33 `person`) với một giá trị `seed=0` duy nhất. Khi chọn cấu hình tốt nhất lặp đi lặp lại trên cùng một tập kiểm tra nhỏ như vậy, con số +24.8 điểm AP50 có nguy cơ bị thiên lệch chọn mẫu (selection bias / overfit nhẹ vào phân bố 24 ảnh này), đặc biệt ở lớp `person` chỉ có 33 box nên chỉ cần thay đổi vài dự đoán là AP50 đã dao động vài điểm. Do đó, hiệu năng thực tế trên tập chấm riêng của Coach có thể chênh lệch so với 76.2 và cần được xác nhận trên dữ liệu độc lập hoặc kiểm tra độ ổn định qua nhiều seed khác nhau.
