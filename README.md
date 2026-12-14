# DOANTN · Nhận diện ngôn ngữ ký hiệu Việt Nam

## ViSign · ModelV1 E20

ViSign nhận hình từ camera hoặc đọc chuỗi keypoint. Với camera, trình duyệt trích điểm mốc bằng MediaPipe và gửi tọa độ tới máy chủ trên cùng máy. ModelV1 xử lý từng cụm 15 khung hình. Khi kết thúc lượt, ứng dụng ghép các mảnh BPE thành gloss và tra toàn bộ chuỗi trong chỉ mục tiếng Việt xây từ tập huấn luyện.

Chế độ tự đọc chỉ phát âm khi có đúng một câu khớp đã duyệt. Nếu có nhiều câu, người dùng chọn câu phù hợp. Khi thiếu chỉ mục hoặc không khớp, ứng dụng đưa ra gợi ý theo quy tắc để người dùng kiểm tra trước khi đọc. Kết quả trên dữ liệu keypoint không đo độ chính xác của camera trong môi trường thực.

### Chạy ứng dụng trên Windows

Dùng Python 3.11 và Node.js có npm. Từ thư mục gốc của kho mã, chạy trong PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-live.txt
.\.venv\Scripts\python.exe -m scripts.install_live_assets
```

Bước cài đặt cuối tải bộ trích điểm cho camera vào `.state/camera_assets`. Nếu chỉ dùng tệp keypoint, có thể bỏ qua bước tải này.

- **Bắt buộc để suy luận** — đặt gói E20 đã được cấp quyền ở `.state/live_E20.zip` hoặc đặt biến môi trường `VSL_E20` tới gói tương ứng. Máy chủ kiểm tra SHA-256 của gói, trọng số và cấu trúc mô hình trước khi phục vụ. Cần tối thiểu 1.500 MiB RAM trống khi nạp.
- **Để tra câu gốc** — đặt chỉ mục đã duyệt ở `.state/live_sentences.json`. Công cụ `scripts/live_sentences.py` dành cho người có đủ chỉ mục huấn luyện, cơ sở dữ liệu câu gốc và bảng duyệt riêng.
- **Tệp đầu vào** — NPY với kích thước `[T,137,4]` hoặc NPZ chứa `compact` hay bộ 553 điểm gốc theo `app/inputs.py`. Bốn kênh là X, Y, Z và độ tin cậy. Giới hạn 1.200 khung hình và 24 MiB. Máy chủ từ chối tệp có metadata gắn nhãn test.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_vsl_live
```

Mở [ViSign trên máy](http://127.0.0.1:8874) sau khi máy chủ báo sẵn sàng. Có thể chạy `Mo_ModelV1.cmd` nếu môi trường Python đã được kích hoạt và có npm.

### Mã nguồn và kiểm thử

| Thành phần | Vai trò |
|---|---|
| `app/live/`, `app/live_server.py` | Giao diện camera và tệp, WebSocket, tra câu và đọc tiếng Việt |
| `m4/model.py`, `m4/checks.py` | ModelV1, trạng thái xử lý theo cụm và đối chiếu đầu ra |
| `m4v2/`, `scripts/m4_v2_reader.py` | Chỉ mục dữ liệu 2.1 sau cách ly, 21.765 mẫu train và 2.721 mẫu validation, bộ mã BPE và vòng huấn luyện CTC |
| `scripts/m4v21_diag_e20.py` | Mã chẩn đoán dùng trong phiên Kaggle đã nạp E20 và validation, cần các biến của notebook |

Tên thư mục `m4v2` chỉ phiên bản quy trình dữ liệu của ModelV1. Gói dữ liệu, trọng số, câu tham chiếu, hồ sơ cá nhân và thông tin đăng nhập được lưu riêng.

Các kiểm thử sau dùng dữ liệu giả lập và không yêu cầu checkpoint.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_live_modelv1.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_m4v21_diag_e20.py
node --test tests/live-sentence.test.mjs
```

---

## Các thử nghiệm trước đây

Phần dưới đây mô tả phiên bản web ONNX cũ với quy trình cài đặt riêng.

Từ chuỗi keypoint đã trích xuất, mô hình dự đoán gloss bằng CTC. Ứng dụng tra câu tiếng Việt theo **toàn bộ chuỗi gloss dự đoán**, phát lại chuyển động và chuyển văn bản thành giọng nói trên thiết bị.

Mã nguồn của đồ án được công khai trên GitHub. Bạn có thể chạy các kiểm thử web bằng dữ liệu giả lập ngay sau khi cài đặt. Để nhận diện ký hiệu từ tệp keypoint, bạn cần có quyền sử dụng và chuẩn bị riêng các tệp mô hình, từ điển và chỉ mục câu theo hướng dẫn bên dưới. Kho này không chứa dữ liệu ký hiệu, lịch sử huấn luyện, trọng số ONNX, checkpoint hay thông tin xác thực.

### Thành phần

| Đường dẫn | Chức năng |
|---|---|
| `src/data`, `configs/keypoints.yaml` | Đọc dữ liệu, chọn 137 điểm, tạo 7 kênh đặc trưng và kiểm tra nhãn |
| `src/models`, `src/training`, `src/losses` | M1 BiLSTM, M2 TCN–BiLSTM, M3 TCN–Conformer, huấn luyện CTC và khôi phục checkpoint |
| `src/decoding`, `src/metrics` | Giải mã và WER theo chuỗi gloss |
| `web/dist`, `web/tools` | Giao diện, đọc NPY/NPZ, mô phỏng khung xương, ONNX Runtime Web, quy tắc tiếng Việt và TTS |
| `scripts/build_train_lookup.py`, `scripts/ambiguity_policy.py`, `scripts/local_g2t` | Xây dựng chỉ mục chỉ từ train, ghép vào giao diện local và kiểm thử |
| `app` | Backend Python và giao diện phục vụ qua backend, độc lập với bản ONNX local |
| `tests`, `web/tests` | Kiểm thử Python và JavaScript |

M1 dùng epoch 48, M2 dùng epoch 50 và M3 dùng epoch 42. Ngân sách tối đa 50 epoch mỗi mô hình, lịch learning rate giữ mốc 150 epoch. Các bước dưới đây không huấn luyện lại.

### Kiểm thử web không cần dữ liệu

Đã kiểm tra với Node.js 24 và npm. Chạy từ thư mục gốc trong PowerShell.

```powershell
cd web
npm ci --ignore-scripts
node tools/prepare_runtime.mjs
npm test
cd ..
```

Các bộ kiểm thử dùng dữ liệu giả lập để kiểm tra ứng dụng. Chúng không đo độ chính xác trên người ký mới.

### Tạo bản local có tra cứu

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
- Chuỗi khớp duy nhất và đủ điều kiện được đọc sau khi phát hết. Câu còn nghi vấn cần kiểm tra. Bản ghi có lỗi đã xác nhận không trả câu gốc.
- Với 10 nhóm nhiều câu gốc đã rà, 4 nhóm dùng câu có tần suất cao nhất trong các phương án tương đương, 2 nhóm dùng phương án trung tính đã chọn và 4 nhóm chờ người dùng xác nhận. Đặc biệt, không dùng tần suất để suy ra thời điểm, vai giao tiếp hoặc mục đích câu hỏi.
- Mở **Chỉnh câu** để xem các phương án, chọn câu rồi bấm **Đọc tiếng Việt**. Chọn thủ công hủy lượt tự đọc đang chờ. Nếu tự đọc được bật, mặc định chỉ phát sau khi mô phỏng kết thúc.
- Quyết định gắn với SHA-256 của chuỗi gloss, các câu tham chiếu và số dòng train. Thay đổi chưa duyệt sẽ chặn phát hành chỉ mục mới. Báo cáo chi tiết được sinh tại `reports/local_train_lookup/AMBIGUITY_REVIEW.md` và CSV trong cùng thư mục. Giữ các tệp này và chỉ mục train trên máy.
- Khi không khớp, áp dụng quy tắc hiện hành. Chỉ câu khớp quy tắc an toàn mới tự đọc. Bản ghép gloss chưa rõ nghĩa cần người dùng xem lại.
- Tra được câu gốc không đảm bảo rằng mô hình nhận diện đúng. Không dùng tỷ lệ khớp trên train để thay thế WER hay chấm khả năng tổng quát hóa.

### Kiểm tra với tài sản riêng

```powershell
python -X utf8 scripts/verify_train_lookup.py --local
python -X utf8 scripts/check_train_ui.py
node scripts/qa_train36.mjs .state/web/local_m3_original_v1 ../DOANTN_DEMO_TRAIN_36_CAU outputs/M3_TRAIN36
```

Bước cuối cần web đang chạy và bộ 36 tệp đã chuẩn bị riêng. M3 và bộ giải mã chạy thật. Đồng hồ phát lại, DOM và đầu ra giọng nói được giả lập. Kết quả không xác nhận âm thanh thực của trình duyệt. Script chuẩn bị bộ 36 mẫu cần gói 6 mẫu trước đó ở thư mục cha và các shard train tương ứng trong `storage/processed/shards`.

Bộ tra cứu được kiểm trên 22.385 dòng train, tương ứng 9.515 chuỗi khác nhau. Trong 62 dòng thuộc 10 nhóm nhiều cách diễn đạt, 35 dòng có phương án đọc mặc định và 27 dòng cần chọn thủ công. Tổng cộng 20.386 dòng đủ điều kiện đọc câu gốc tự động, 1.967 dòng khác cần đối chiếu ngữ cảnh và 5 dòng bị giữ lại.

Trong 35 dòng có phương án mặc định, 18 dòng trùng nguyên văn với câu tham chiếu của chính dòng đó và 17 dòng dùng một cách diễn đạt khác cùng chuỗi gloss. Phân loại dựa trên văn bản. Các số liệu mô tả độ bao phủ khi đầu vào là gloss chuẩn, không đo độ chính xác suy luận hoặc dịch.
