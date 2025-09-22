# Face Recognition – YOLOv5s + buffalo_s

---

## README (VI)

### 1) Giới thiệu
Pipeline nhận diện khuôn mặt: **YOLOv5s** (phát hiện) + **buffalo_s** (phân tích/nhận diện – InsightFace). Hỗ trợ webcam, file video, hoặc **RTSP**; xem trực tiếp hoặc lưu file đầu ra đã xử lý.

---

### 2) Cài đặt nhanh
```bash

# Tạo & kích hoạt môi trường ảo (khuyến nghị)
> Python: 3.12

### Lựa chọn A — `venv`

#### Windows
python3.12 -m venv .venv
.venv\Scripts\activate

#### macOS/Linux
python3.12 -m venv .venv
source .venv/bin/activate

### Lựa chọn B — Conda
conda create -n faceid python=3.12 -y
conda activate faceid

# Cài đặt thư viện
pip install -r requirements.txt
```

---

### 3) Cấu hình
Chỉnh **nguồn video** và **phiên bản mô hình** trong `configs/config.yaml`.

```yaml
# configs/config.yaml (ví dụ)
video_source: "data/inputs/test.mp4"                # 0/1... = webcam; đường dẫn file; hoặc rtsp://user:pass@ip:port/...
output_video_path: "data/outputs/test.mp4"

models:
  detection: "yolov5s"           # mô hình phát hiện
  face: "buffalo_s"              # mô hình phân tích/nhận diện (InsightFace)
```

- **Mặc định:** `yolov5s + buffalo_s`
- Dùng RTSP: đặt `video_source` = URL `rtsp://...`.

---

### 4) Quản lý khuôn mặt gốc (known faces)
- **Thủ công:** thêm/xóa ảnh tại `data/known_faces/`.
- **Qua API (đang phát triển):**
lưu ý: thay đổi token của ngrok tại ngrok.set_auth_token("NGROK_TOKEN")
```bash
python server.py
```
Mở **http://127.0.0.1:8000/docs** để thao tác thêm/xóa khuôn mặt.

---

### 5) Chạy suy luận
```bash
# Stream trực tiếp (hiển thị video đã xử lý)
python stream.py

# Xử lý một video và lưu kết quả
python main.py
```
Đường dẫn lưu đầu ra cấu hình tại `output_video_path` trong `configs/config.yaml`.

---

### 6) Ghi chú
- Đảm bảo thư mục `outputs/` tồn tại (hoặc dùng đường dẫn hợp lệ) trước khi xuất video.
- Ảnh khuôn mặt gốc nên rõ nét, chính diện để tăng độ chính xác.

---

### 7) Bản quyền
Bản quyền thuộc về https://www.mobifone.vn/
