import os, cv2, yaml, numpy as np
from ultralytics import YOLO
from core.vacancy import Zone, ZoneVacancyMonitor

# ----------- utils -----------
def _letterbox(img, out_w, out_h):
    h, w = img.shape[:2]
    scale = min(out_w / w, out_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh)) if (nw != w or nh != h) else img
    canvas = np.zeros((out_h, out_w, 3), dtype=img.dtype)
    top = (out_h - nh) // 2
    left = (out_w - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas

def _make_writer(frame, out_cfg, fps):
    if not out_cfg.get("enable", False): return None, None
    path = out_cfg.get("path", "./data/outputs/out.mp4")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*str(out_cfg.get("fourcc", "mp4v")).upper())
    h, w = frame.shape[:2]
    sz = out_cfg.get("size")
    out_size = (int(sz[0]), int(sz[1])) if sz else (w, h)
    writer = cv2.VideoWriter(path, fourcc, float(out_cfg.get("fps", 0) or fps or 25.0), out_size)
    return writer, out_size

def _probe_fps(src):
    if isinstance(src, str) and os.path.isfile(src):
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
        cap.release()
        return fps
    return 0

# ----------- builders -----------
def _build_from_yolo_boxes(res, person_cid, use_center=True):
    dets = []
    if res.boxes is None or len(res.boxes) == 0:
        return dets
    xyxy = res.boxes.xyxy.cpu().numpy()
    cls = None
    try:
        if res.boxes.cls is not None:
            cls = res.boxes.cls.cpu().numpy().astype(int)
    except Exception:
        cls = None

    for i, (x1, y1, x2, y2) in enumerate(xyxy.tolist()):
        if cls is not None and int(cls[i]) != person_cid:
            continue
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cx, cy = ((x1 + x2) / 2.0, (y1 + y2) / 2.0) if use_center else (None, None)
        dets.append({"id": i, "boxes": [x1, y1, x2, y2], "cls": person_cid,
                     "point": [cx, cy] if use_center else None})
    return dets

def _head_from_pose(k_xy, k_cf, min_conf=0.3):
    # COCO: 0 nose, 1 leye, 2 reye, 3 lear, 4 rear
    idx = [0, 1, 2, 3, 4]
    pts = []
    for j in idx:
        if j < len(k_xy):
            c = float(k_cf[j]) if k_cf is not None else 1.0
            if c >= min_conf:
                pts.append((float(k_xy[j][0]), float(k_xy[j][1])))
    if not pts:
        return None
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (sum(xs) / len(xs), sum(ys) / len(ys))

def _build_from_yolo_pose(res, person_cid, min_conf):
    dets = []
    if getattr(res, "keypoints", None) is None or len(res.keypoints) == 0:
        return dets
    xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
    cls = res.boxes.cls.cpu().numpy().astype(int) if (res.boxes and res.boxes.cls is not None) else None
    k_xy = res.keypoints.xy.cpu().numpy()
    k_cf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None

    for i in range(len(k_xy)):
        if cls is not None and int(cls[i]) != person_cid:
            continue
        x1 = y1 = x2 = y2 = 0
        if len(xyxy) > i:
            x1, y1, x2, y2 = map(int, xyxy[i].tolist())
        head = _head_from_pose(k_xy[i], k_cf[i] if k_cf is not None else None, min_conf)
        dets.append({"id": i, "boxes": [x1, y1, x2, y2], "cls": person_cid, "point": head})
    return dets

# ----------- main -----------
def main():
    with open("configs/config_vacancy.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    zones = [
        Zone(name=z["name"], polygon=[tuple(p) for p in z["polygon"]], ignored_classes=z.get("ignored_classes"))
        for z in cfg.get("zones", [])
    ]
    monitor = ZoneVacancyMonitor(zones, present_min_frames=int(cfg.get("present_min_frames", 1)))

    use_head_point = bool(cfg.get("use_head_point", False))
    device = cfg.get("device", "cpu")
    imgsz = int(cfg.get("img_size", 960))
    conf = float(cfg.get("yolo_confidence_threshold", 0.25))
    iou = float(cfg.get("yolo_iou_threshold", 0.45))
    person_cid = int(cfg.get("person_class_id", 0))
    min_kpt_conf = float(cfg.get("head_point_min_conf", 0.30))

    model_path = cfg.get("yolo_pose_model_path") if use_head_point else cfg.get("yolo_box_model_path")
    model = YOLO(model_path)

    src = cfg.get("video_source", 0)
    fps_cfg = float(cfg.get("video_time_fps", 0))
    fps_fb = float(cfg.get("fps", 25))
    video_fps = fps_cfg if fps_cfg > 0 else (_probe_fps(src) or fps_fb)
    dt = 1.0 / (video_fps if video_fps > 0 else 25.0)

    # Dùng predict giống test_points. Lọc luôn classes để tránh rác.
    stream = model.predict(
        source=src, stream=True, imgsz=imgsz, conf=conf, iou=iou,
        device=device, verbose=False, classes=[person_cid]
    )

    writer = None; out_size = None
    show = bool(cfg.get("show_window", True)); window = cfg.get("window_name", "Vacancy Monitor")
    frame_idx = 0

    for res in stream:
        frame = res.orig_img
        if frame is None:
            continue

        if writer is None:
            writer, out_size = _make_writer(frame, cfg.get("output", {}), video_fps)

        if use_head_point:
            detections = _build_from_yolo_pose(res, person_cid, min_kpt_conf)
        else:
            detections = _build_from_yolo_boxes(res, person_cid, use_center=True)

        video_ts = frame_idx * dt
        canvas, _ = monitor.update(frame, detections, now_ts=video_ts)

        if writer:
            if out_size and (canvas.shape[1], canvas.shape[0]) != out_size:
                writer.write(_letterbox(canvas, out_size[0], out_size[1]))
            else:
                writer.write(canvas)

        if show:
            cv2.imshow(window, canvas)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1

    if writer: writer.release()
    if show: cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
