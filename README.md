# DOANTN · Nhận diện ngôn ngữ ký hiệu Việt Nam

Từ chuỗi keypoint đã trích xuất, mô hình dự đoán gloss bằng CTC. Ứng dụng tra câu tiếng Việt theo **toàn bộ chuỗi gloss dự đoán**, phát lại chuyển động và chuyển văn bản thành giọng nói trên thiết bị.

Đây là bản mã nguồn riêng tư. Dữ liệu ký hiệu, từ điển, chỉ mục câu, lịch sử huấn luyện, trọng số ONNX, checkpoint và thông tin xác thực được quản lý riêng. Cần có quyền sử dụng và các tệp riêng tương ứng để chạy nhận diện thật.

## Thành phần

| Đường dẫn | Chức năng |
|---|---|
| `src/data`, `configs/keypoints.yaml` | Đọc dữ liệu, chọn 137 điểm, tạo 7 kênh đặc trưng và kiểm tra nhãn |
| `src/models`, `src/training`, `src/losses` | M1 BiLSTM, M2 TCN–BiLSTM, M3 TCN–Conformer, huấn luyện CTC và khôi phục checkpoint |
| `src/decoding`, `src/metrics` | Giải mã và WER theo chuỗi gloss |
| `web/dist`, `web/tools` | Giao diện, đọc NPY/NPZ, mô phỏng khung xương, ONNX Runtime Web, quy tắc tiếng Việt và TTS |
| `scripts/build_train_lookup.py`, `scripts/local_g2t` | Xây dựng chỉ mục chỉ từ train, ghép vào giao diện local và kiểm thử |
| `app` | Backend Python và giao diện phục vụ qua backend, độc lập với bản ONNX local |
| `tests`, `web/tests` | Kiểm thử Python và JavaScript |

M1 dùng epoch 48, M2 dùng epoch 50 và M3 dùng epoch 42. Ngân sách tối đa 50 epoch mỗi mô hình, lịch learning rate giữ mốc 150 epoch. Các bước dưới đây không huấn luyện lại.

## Kiểm thử web không cần dữ liệu

Đã kiểm tra với Node.js 24 và npm. Chạy từ thư mục gốc trong PowerShell.

```powershell
cd web
npm ci --ignore-scripts
node tools/prepare_runtime.mjs
npm test
cd ..
```

Các bộ kiểm thử dùng dữ liệu giả lập để kiểm tra ứng dụng. Chúng không đo độ chính xác trên người ký mới.

## Tạo bản local có tra cứu

Dùng Python 3.11 và Node.js 24. Cài các phụ thuộc dữ liệu từ `requirements.txt` nếu môi trường chưa có. Các thành phần huấn luyện và backend có yêu cầu riêng. Đặt các tài sản **được cấp phép** đúng thư mục trước khi chạy.

- `data/splits/train.csv` với cột `Sign_sentence` và `Sentence`.
- `data/derived/gloss_to_text/v3_reviewed_20261212/` gồm `QUALITY_REVIEW_COMPLETE.json` và `train_pairs_all.jsonl`. Trình tạo kiểm tra SHA-256 theo cấu hình đã chốt.
- `web/dist/model-manifest.json`, `web/dist/models/`, `web/dist/data/` lấy từ cùng bản xuất ONNX đã kiểm chứng, gồm cả các phần trọng số ngoài của M3. Khi đủ tài sản, chạy lại bước chuẩn bị runtime ở trên.

```powershell
python -X utf8 scripts/install_local_lookup.py
.\Mo_Demo_Local.cmd
```

Truy cập [127.0.0.1:8624](http://127.0.0.1:8624). Giữ cửa sổ terminal mở. Chọn NPZ hoặc NPY và chờ khung xương phát hết. TTS cần giọng Việt cục bộ. Trình khởi động dùng tối thiểu 768 MiB RAM khả dụng. Dùng Ctrl+C để dừng.

Bản chạy nằm trong `.state/web/local_m3_original_v1/dist`. Thư mục này có chỉ mục dẫn xuất từ train. Chỉ phục vụ ở loopback. Không đưa thư mục này hoặc các tệp dữ liệu riêng lên GitHub hay site công khai.

### Nguyên tắc tra cứu

- Chuẩn hóa Unicode NFC, bỏ khoảng trắng ngoài từng gloss. Giữ nguyên hoa thường, dấu câu, thứ tự, lặp và ranh giới nhãn. Không dùng tên tệp hoặc mã mẫu để chọn câu.
- Chuỗi khớp duy nhất và đủ điều kiện được đọc sau khi phát hết. Câu còn nghi vấn cần kiểm tra. Nếu có nhiều câu gốc, người xem chọn cách diễn đạt. Bản ghi có lỗi đã xác nhận không trả câu gốc.
- Khi không khớp, áp dụng quy tắc hiện hành. Chỉ câu khớp quy tắc an toàn mới tự đọc. Bản ghép gloss chưa rõ nghĩa cần người dùng xem lại.
- Tra được câu gốc không đảm bảo rằng mô hình nhận diện đúng. Không dùng tỷ lệ khớp trên train để thay thế WER hay chấm khả năng tổng quát hóa.

### Kiểm tra với tài sản riêng

```powershell
python -X utf8 scripts/verify_train_lookup.py --local
python -X utf8 scripts/check_train_ui.py
node scripts/qa_train36.mjs .state/web/local_m3_original_v1 ../DOANTN_DEMO_TRAIN_36_CAU outputs/M3_TRAIN36
```

Bước cuối cần web đang chạy và bộ 36 tệp đã chuẩn bị riêng. M3 và bộ giải mã chạy thật. Đồng hồ phát lại, DOM và đầu ra giọng nói được giả lập. Kết quả không xác nhận âm thanh thực của trình duyệt. Script chuẩn bị bộ 36 mẫu cần gói 6 mẫu trước đó ở thư mục cha và các shard train tương ứng trong `storage/processed/shards`.

Bộ tra cứu được kiểm trên 22.385 dòng train, tương ứng 9.515 chuỗi khác nhau. Có 20.351 dòng đủ điều kiện đọc câu gốc tự động, 1.967 dòng cần đối chiếu ngữ cảnh, 62 dòng có nhiều cách diễn đạt và 5 dòng bị giữ lại. Các số này mô tả độ bao phủ khi đầu vào là gloss chuẩn.
