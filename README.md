# ViSign · Nhận diện ngôn ngữ ký hiệu Việt Nam

Phiên bản hiện tại dùng **DirectGloss E22**. Ứng dụng nhận chuỗi điểm mốc (keypoint) từ tệp hoặc camera và xử lý từng cụm tối đa 15 khung hình. Bộ giải mã Connectionist Temporal Classification (CTC) trả về các gloss nguyên vẹn. Một gloss có thể gồm nhiều tiếng. Ví dụ, chuỗi `lớp trưởng | ai` có hai gloss.

Khi xử lý xong cả phần dư cuối câu, ứng dụng đối chiếu toàn bộ chuỗi dự đoán với bảng câu tiếng Việt xây từ tập huấn luyện. Tính năng đọc tự động chỉ hoạt động khi người dùng bật tùy chọn này và chuỗi khớp duy nhất một câu đã duyệt. Người dùng kiểm tra các gợi ý còn lại trước khi đọc.

## Kết quả thực nghiệm

Nhóm chọn epoch 22 trong 25 epoch theo tỷ lệ lỗi gloss (Word Error Rate, WER) thấp nhất trên validation. Tập train có 21.778 clip và 9.365 gloss riêng biệt. Đầu ra gồm 9.366 lớp, trong đó mã 0 là blank.

| Tập | Clip | Gloss chuẩn | Thay thế | Bỏ sót | Chèn | WER | Đúng cả câu |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 2.722 | 14.004 | 4.421 | 5.493 | 271 | 72,73% | 87 |
| Test | 2.722 | 14.346 | 4.416 | 5.795 | 254 | 72,95% | 86 |

WER trên test còn cao hơn mục tiêu 30% là 42,95 điểm phần trăm. Các phép đo dùng chuỗi điểm mốc lưu sẵn. Độ trễ từ lúc người dùng ký trước camera đến khi nghe tiếng Việt và chất lượng giọng đọc thực tế chưa được xác minh. Câu “Lớp trưởng là ai?” là mẫu trình diễn từ train.

## Chạy bản cục bộ trên Windows

Dùng Python 3.11. Nếu dùng camera, cần thêm Node.js và npm. Từ thư mục gốc của kho mã, chạy trong PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-live.txt
```

Đặt các tệp E22 đã được cấp quyền vào `checkpoints/model/`. Kho công khai chỉ chứa mã nguồn. Người chưa có trọng số có thể chạy các kiểm thử bên dưới.

| Tệp | Mục đích |
|---|---|
| `model.pt` | Trọng số E22 đã chọn |
| `config.json`, `dataset.json`, `vocab.json`, `history.json` | Xác minh cấu hình, dữ liệu, thứ tự nhãn và lịch sử 25 epoch |
| `sentences.json` | Bảng tra tiếng Việt từ train. Nếu thiếu hoặc sai mã kiểm tra, ứng dụng ngừng tự đọc theo bảng. |

Bản cục bộ kiểm tra SHA-256 và cấu trúc mô hình trước suy luận. Cần tối thiểu 1.500 MiB RAM trống khi nạp. Với camera, cài thêm bộ trích điểm bằng lệnh sau. Có thể bỏ qua bước này nếu chỉ dùng tệp.

```powershell
.\.venv\Scripts\python.exe -m scripts.install_live_assets
```

Chạy `Mo_model.cmd` hoặc lệnh bên dưới rồi mở [ViSign trên máy](http://127.0.0.1:8874). Chọn tệp NPY hoặc NPZ. Với camera, chỉ bật khi người dùng đồng ý. Giọng đọc cần giọng tiếng Việt cục bộ trong trình duyệt.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_vsl_live
```

## Mã nguồn

| Đường dẫn | Chức năng |
|---|---|
| `app/live/`, `app/live_server.py` | Giao diện, kiểm tra tệp và truyền điểm mốc tới máy chủ cục bộ qua WebSocket |
| `m4/model.py`, `m4/selected.py` | Kiến trúc, kiểm tra checkpoint và giải mã DirectGloss |
| `m4/model_eval.py`, `scripts/model_test.py` | Chấm WER và tách gói đánh giá có kiểm soát khỏi dữ liệu phát triển |
| `scripts/direct25_*.py`, `scripts/gloss_loader.py` | Chuẩn bị gói train/validation và tạo notebook huấn luyện với dữ liệu riêng |
| `web/e22/` | Mã bản chạy trực tiếp trong trình duyệt. Cần bộ tài nguyên riêng trước khi triển khai. |

Bản trình duyệt dùng `ui/direct22.json`, `ui/sentences22.json`, `ui/mapping.json`, hai phần trọng số `ui/e22-0.bin` và `ui/e22-1.bin`, thư viện fflate và ONNX Runtime Web trong `static/vendor/` và MediaPipe trong `vision/`. Thư mục này không cần thiết để chạy máy chủ Python.

Các công cụ nghiên cứu dùng `VISIGN_DATA_ROOT` và `VISIGN_OUTPUT_ROOT` nếu được khai báo, mặc định là `.state/directgloss/dataset` và `.state/directgloss/outputs`. Dữ liệu gốc, bảng câu, checkpoint, dự đoán từng clip và hồ sơ sinh viên được lưu riêng.

## Kiểm thử mã nguồn

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_selected_model.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_live_modelv1.py
node --test tests/live-sentence.test.mjs tests/directgloss-e22.test.mjs
```

Các ca cần tài nguyên riêng tự bỏ qua khi thiếu tệp. Kiểm thử luồng dùng dữ liệu giả lập và không chạy huấn luyện. Mã BPE trong `m4v2/` phục vụ đối chiếu phiên bản trước. Bản E22 giải mã trực tiếp từng ID gloss.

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
