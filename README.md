# Face Recognition – YOLOv5s + buffalo_s

---

## README (EN)

### 1) Overview
Face recognition pipeline: **YOLOv5s** (detection) + **buffalo_s** (face analysis – InsightFace). Works with webcam, video files, or **RTSP** streams; supports live preview or saving processed output.

---

### 2) Quick Setup
```bash
## Create & activate a virtual environment (recommended)
> Python: 3.12

### Option A — `venv`

#### Windows
python3.12 -m venv .venv
.venv\Scripts\activate

#### macOS/Linux
python3.12 -m venv .venv
source .venv/bin/activate

### Option B — Conda
conda create -n faceid python=3.12 -y
conda activate faceid


# Install dependencies
pip install -r requirements.txt
```

---

### 3) Configuration
Edit `configs/config.yaml` to change **video source** and **model versions**.

```yaml
# configs/config.yaml (example)
video_source: "data/inputs/test.mp4"                # webcam index (0/1...), file path, or rtsp://user:pass@ip:port/...
output_video_path: "data/outputs/test.mp4"

models:
  detection: "yolov5s"           # detection model
  face: "buffalo_s"              # face analysis/recognition (InsightFace)
```

- **Default:** `yolov5s + buffalo_s`
- To use RTSP, set `video_source` to your `rtsp://...` URL.

---

### 4) Manage Known Faces
- **Manual:** add/remove images in `data/known_faces/`.
- **Via API (in development):**
note: change ngrok's token at ngrok.set_auth_token("NGROK_TOKEN")
```bash
python server.py
```
Open **http://127.0.0.1:8000/docs** to add/remove faces.

---

### 5) Inference
```bash
# Live streaming (render processed video)
python stream.py

# Process a video file and save output
python main.py
```
Output path is controlled by `output_video_path` in `configs/config.yaml`.

---

### 6) Notes
- Ensure `outputs/` exists (or provide a valid path) before exporting video.
- Use clear, frontal reference images for higher accuracy.

---

### 7) Copyright
Copyright © https://www.mobifone.vn/

---
