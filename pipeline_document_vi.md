# Thông số pipeline: cắt thẻ, cắt vùng chữ, nhận dạng chữ

Tài liệu mô tả các bước xử lý ảnh trong `src/services.py`, từ ảnh người dùng gửi lên đến chuỗi ký tự VietOCR trả về, kèm thông số của từng model.

Nguồn:

- Code: `src/services.py`, `src/utils.py`, `src/yoloOnnxModule/prediction.py`, `src/vietocrOnnxModule/tool/translate.py`, `src/vietocrOnnxModule/model/backbone/vgg.py`, `src/vietocrOnnxModule/model/vocab.py`, `src/configs.py`.
- Cấu hình VietOCR: `src/vietocrOnnxModule/config/base.yml`, bị ghi đè bởi `vgg-seq2seq.yml`.
- Thông số model: đọc từ header của các file ONNX trong `model/`.

## Các file model

| File | Kích thước | Nội dung |
|---|---|---|
| `model/det4corner/best.onnx` | 10.5 MB | YOLO11n, Ultralytics 8.3.167, train ngày 2025-08-14 |
| `model/textdet/cc/best.onnx` | 10.5 MB | YOLO11n, Ultralytics 8.3.167, train ngày 2025-08-04 |
| `model/textdet/cccd/best.onnx` | 10.5 MB | YOLO11n, Ultralytics 8.3.167, train ngày 2025-08-05 |
| `model/vietocr/my_cnn.onnx` | 80.9 MB | Backbone VGG19-bn |
| `model/vietocr/my_encoder.onnx` | 3.7 MB | Encoder seq2seq |
| `model/vietocr/my_decoder.onnx` | 5.1 MB | Decoder seq2seq |
| `model/qrcode/*.prototxt`, `*.caffemodel` | | WeChatQRCode (detect và sr) |

## 1. Kiểm tra ảnh đầu vào

Hàm `validate_image_quality` và `correct_image_orientation` trong `utils.py`.

| Thông số | Giá trị |
|---|---|
| Kích thước tối thiểu | 200×200 px |
| Độ nét (phương sai Laplacian) | ≥ 100 |
| Độ sáng trung bình (gray) | ≥ 50 |
| Độ tương phản (max − min) | ≥ 50 |
| Xoay ảnh | Theo EXIF (`ImageOps.exif_transpose`) |
| Màu | Ép về RGB |

## 2. Phát hiện và cắt thẻ (`det4corner`)

### Model

- Input `images`: `float32 [batch, 3, height, width]`. Shape động (export `dynamic=True`), nhưng model được train và export với `imgsz = 640×640`, stride 32.
- Output `output0`: `[1, 13, anchors]`, tức 4 tọa độ box cộng 9 class. Với input 640×640 thì anchors = 8400. Output chưa qua NMS (`nms=False`).
- Class lấy từ metadata trong file: 0 top_left, 1 top_right, 2 bottom_right, 3 bottom_left, 4 cc_front, 5 cc_back, 6 cccd_front, 7 cccd_back, 8 other_card. Khớp với `CLASS_NAMES` trong `configs.py`.

### Tiền xử lý trong code

- Letterbox về 640×640 vuông, `cv2.INTER_LINEAR`, viền màu (114,114,114).
- Ảnh vẫn là RGB (đúng với Ultralytics), chia 255.
- conf 0.2, iou 0.3. NMS (`cv2.dnn.NMSBoxes`) không phân biệt class.

### Cắt thẻ (`validate_and_crop_card`)

- Cần đủ 4 góc và ít nhất 1 class loại thẻ. Nếu class là `other_card` thì báo lỗi.
- Tỉ lệ cạnh dài/cạnh ngắn phải nằm trong [1.0, 2.0]. Diện tích thẻ phải ≥ 10% diện tích ảnh.
- Điểm góc là tâm box của từng góc, nằm lệch vào trong thẻ. Code nới các điểm này ra 1.1 lần quanh tâm thẻ (`expand=1.1`), giữ cách mép ảnh ít nhất 5 px.
- Kích thước ảnh thẻ: `dst_w` = khoảng cách TL→TR, `dst_h` = khoảng cách TL→BL, đo trên các tâm góc chưa nới.
- `warpPerspective` dùng nội suy bilinear (mặc định) và giữ nguyên RGB.

Có hai hệ quả:

- Ảnh thẻ không có kích thước cố định. Độ phân giải phụ thuộc vào ảnh chụp, nên chiều cao dòng chữ thay đổi nhiều giữa các ảnh.
- Vùng đã nới 1.1 lần được ép vào kích thước chưa nới, nên nội dung thẻ bị thu khoảng 0.91 lần.

## 3. Phát hiện vùng chữ (`textdet/cc`, `textdet/cccd`)

### Model

- Input giống bước 2: `float32 [batch, 3, height, width]`, train ở 640×640.
- Output `cc`: `[1, 16, anchors]`, tức 4 + 12 class. Output `cccd`: `[1, 17, anchors]`, tức 4 + 13 class.
- Class `cc` lấy từ metadata: 0 id, 1 name, 2 date_of_birth, 3 sex, 4 nation, 5 place_of_residence, 6 place_of_birth, 7 date_of_issue, 8 date_of_expiry, 9 face, 10 qr, 11 mrz.
- Class `cccd` lấy từ metadata: 0 id, 1 name, 2 date_of_birth, 3 sex, 4 nation, 5 place_of_origin, 6 place_of_residence, 7 date_of_expiry, 8 personal_iden, 9 date_of_issue, 10 face, 11 qr, 12 mrz.
- Cả hai đều khớp với `FIELD_CLASS` trong `configs.py`.

### Trong code

- Input là ảnh thẻ ở bước 2, letterbox 640×640 như trên.
- conf 0.5, iou 0.3.
- Box là hình chữ nhật thẳng (task `detect`, không phải OBB), được scale về tọa độ ảnh thẻ độ phân giải đầy đủ.

## 4. Cắt vùng chữ

- Cắt sát box YOLO, không nới thêm: `cropped_image[y_min:y_max, x_min:x_max]`. Ảnh được cắt từ ảnh thẻ độ phân giải đầy đủ, không phải từ ảnh 640.
- Riêng MRZ có thêm một bản nới mỗi bên 5% chiều rộng (`MRZ_REREAD_PAD_RATIO`), phần vượt mép thì lặp pixel mép. Bản này chỉ dùng để đọc lại dòng 1 khi kết quả không hợp lệ.
- Khi đọc lại dòng 1 MRZ theo 2 nửa, dòng được cắt theo tỉ lệ 0.58/0.42, rồi 0.62/0.38 (`MRZ_LINE1_SPLITS`).
- `face` và `qr` không đi qua VietOCR.
- Dữ liệu fine-tune VietOCR (`train_src/finetuning_vietocr/crop_textregion.py`) cũng cắt sát box YOLO, không nới. Điểm khác là crop được lưu ra JPG trước khi train.

## 5. VietOCR (3 file ONNX)

### Input do code tạo ra (`_recognize`, `process_input`)

| Thông số | Giá trị |
|---|---|
| Kênh màu | Đang là **BGR**, do `BGR2RGB` áp lên ảnh vốn đã là RGB (xem mục 8) |
| Chiều cao | Cố định 32 px (`image_height`) |
| Chiều rộng | `32 × w/h`, làm tròn lên bội số của 10, kẹp trong [32, 512] |
| Resize | `cv2.INTER_LANCZOS4`, resize cả 2 chiều trong một lần |
| Chuẩn hóa | Chia 255 về [0, 1], không trừ mean/std |
| Tensor | `float32 [1, 3, 32, W]` |
| Batch | 1 vùng mỗi lần, tối đa 8 luồng song song |

### Thông số trong file ONNX

| File | Input | Output |
|---|---|---|
| `my_cnn.onnx` | `img float32 [1, 3, 32, W]`. Batch cố định 1, cao cố định 32, rộng động | Chuỗi đặc trưng `[W/2, 1, 256]` |
| `my_encoder.onnx` | `src [seq, 1, 256]` | `encoder_outputs [seq, 1, 512]`, `hidden [1, 256]` |
| `my_decoder.onnx` | `tgt int64 [1]`, `hidden [1, 256]`, `encoder_outputs [seq, 1, 512]` | `output [1, 233]` (logits), `hidden_out [1, 256]` |

- Kiến trúc là `vgg19_bn` + `seq2seq`. File `vgg-seq2seq.yml` ghi đè `seq_modeling: transformer` trong `base.yml`.
- Độ dài chuỗi W/2: CNN chia chiều cao 32 cho 16 còn 2, chia chiều rộng cho 4, rồi gộp 2 chiều lại. Ví dụ W=512 cho 256 bước. Cách tính này lấy từ `vgg.py` và khớp với input `[seq, 1, 256]` của encoder.
- Encoder có output 512 = 2 × 256. Đây có thể là GRU hai chiều như VietOCR gốc. Header ONNX không ghi loại lớp nên chưa xác nhận được.
- Decoder có 233 lớp = 229 ký tự trong `vocab` của `base.yml` + 4 token đặc biệt: pad=0, sos=1, eos=2, mask=3.
- Code giải mã greedy (argmax), tối đa 128 bước (`max_seq_length` trong `translate_onnx`; giá trị 1024 trong `base.yml` không được dùng). Không dùng beam search.
- File VietOCR không có metadata, nên không đọc được từ model là lúc train dùng RGB hay BGR, hay resize kiểu nào. Kết luận ở mục 8 dựa vào code train, không dựa vào file model.

## 6. Ví dụ số

Các kích thước dưới đây là giả định, để thấy độ lớn.

- Ảnh chụp 4000×3000. Bước detect thẻ thu về 640×480 (gain 0.16), rồi thêm 80 px viền trên và dưới.
- Ảnh thẻ khoảng 2400×1515. Bước detect chữ thu về 640×404 rồi thêm viền.
- Dòng tên, box khoảng 900×100: chiều rộng tính ra 288, làm tròn thành 290. Input VietOCR 290×32, thu nhỏ khoảng 3 lần. Chuỗi đặc trưng dài 145 bước.
- Dòng MRZ, box khoảng 2200×80: chiều rộng tính ra 880, bị kẹp về 512.
  - Chiều dọc thu 0.4 lần, chiều ngang thu 0.23 lần.
  - Chữ bị bóp ngang còn khoảng 58% tỉ lệ đúng, tức 30 ký tự trong 512 px, khoảng 17 px mỗi ký tự.
  - Chuỗi đặc trưng dài 256 bước.

## 7. Điểm đáng chú ý

- **MRZ luôn bị bóp ngang.** Chiều rộng bị kẹp khi w/h > 16. Dòng MRZ 30 ký tự có w/h khoảng 20 trở lên, nên điều này xảy ra ở mọi độ phân giải ảnh. Đây có thể là lý do việc đọc lại theo 2 nửa cải thiện kết quả, vì mỗi nửa không bị kẹp. Dòng địa chỉ dài cũng có thể chạm ngưỡng này.
- **Tỉ lệ thu nhỏ khi vào VietOCR thay đổi nhiều giữa các ảnh**, vì ảnh thẻ không có kích thước cố định. Với ảnh nét, dòng chữ có thể bị thu 3 đến 4 lần.
- **NMS không phân biệt class.** `cv2.dnn.NMSBoxes` chạy trên tất cả box cùng lúc với iou 0.3, nên hai trường khác nhau mà box chồng lên nhau có thể loại nhau.
- **YOLO export với shape động** nhưng code luôn letterbox về 640×640 vuông. Cách này khớp với `imgsz` lúc train.
- **Một số cấu hình không có tác dụng:**
  - `max_det: 10` không được `predict` sử dụng.
  - Mục `thresholds` trong `configs.yml` không được đọc; ngưỡng 0.2 và 0.5 viết cứng trong `configs.py`.
  - `MAX_AREA_RATIO = 0.95` không được kiểm tra ở đâu.

## 8. Khác biệt tiền xử lý giữa lúc chạy và lúc train VietOCR

Hai điểm này có thể góp phần làm VietOCR đọc sai. Chưa đo được mức ảnh hưởng.

### Đảo kênh màu

- `correct_image_orientation` (`utils.py`) ép ảnh về RGB. `services.py` chuyển sang numpy và vẫn giữ RGB.
- `validate_and_crop_card` dùng `warpPerspective` mà không đổi màu, nên ảnh thẻ và các vùng chữ vẫn là RGB.
- `_recognize` trong `services.py` chạy `cv2.COLOR_BGR2RGB` trên ảnh vốn đã là RGB. Phép này thực chất đảo R và B, nên model nhận ảnh BGR.
- Model fine-tune học trên ảnh RGB: `crop_textregion.py` dùng `cv2.imread` rồi `cv2.imwrite`, nên file lưu ra đúng màu; trainer VietOCR nạp ảnh bằng PIL dưới dạng RGB.
- Tên biến `region_bgr` và docstring "ảnh BGR" không khớp với dữ liệu thật. Bản sao `train_src/ocr_cccd/src/services.py` cũng bị y như vậy.

### Cách resize

- VietOCR gốc resize bằng PIL `LANCZOS`. Bản này vẫn còn trong `translate.py` (đã comment) và trong tool convert ONNX ở `train_src/vietocronnx`.
- Code đang dùng `cv2.resize` với `INTER_LANCZOS4`. Phép này dùng kernel cố định 8×8 nên không khử răng cưa khi thu nhỏ. PIL `LANCZOS` nới rộng kernel theo tỉ lệ thu nhỏ.
- Ở đây vùng chữ thường bị thu 2 đến 4 lần (mục 6), nên khác biệt này có tác động. Nét mảnh như dấu tiếng Việt có thể bị vỡ.

### Cách kiểm chứng

Chạy so sánh trên một tập ảnh có nhãn với 3 cấu hình: giữ nguyên, bỏ `BGR2RGB`, resize bằng PIL. So tỉ lệ đọc sai theo từng trường trước khi kết luận.
