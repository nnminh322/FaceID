import os, cv2, yaml
from typing import List, Dict, Any, Tuple
from ultralytics import YOLO
import numpy as np
from core.vacancy import Zone, ZoneVacancyMonitor

def _head_point(x1,y1,x2,y2, r): return ((x1+x2)/2.0, y1 + r*(y2-y1))

def _build_detections_from_result(res, use_head_point, head_ratio, person_cid):
    dets = []
    if res.boxes is None or len(res.boxes) == 0: return dets
    xyxy = res.boxes.xyxy.cpu().numpy()
    cls  = res.boxes.cls.cpu().numpy().astype(int) if res.boxes.cls is not None else None
    ids  = res.boxes.id.cpu().numpy().astype(int) if getattr(res.boxes,"id",None) is not None else None
    for i,(x1,y1,x2,y2) in enumerate(xyxy.tolist()):
        class_id = int(cls[i]) if cls is not None else -1
        if class_id != person_cid:    # chỉ giữ người
            continue
        track_id = int(ids[i]) if ids is not None else i
        item = {"id": track_id, "boxes": [int(x1),int(y1),int(x2),int(y2)], "cls": class_id}
        if use_head_point:
            cx, cy = _head_point(x1,y1,x2,y2, head_ratio)
            item["point"] = [cx, cy]
        dets.append(item)
    return dets

def _letterbox(img, out_w, out_h):
    h, w = img.shape[:2]
    scale = min(out_w/w, out_h/h)
    nw, nh = int(w*scale), int(h*scale)
    resized = cv2.resize(img, (nw, nh)) if (nw!=w or nh!=h) else img
    canvas = np.zeros((out_h, out_w, 3), dtype=img.dtype)
    top = (out_h - nh)//2; left = (out_w - nw)//2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas

def _make_writer(frame, out_cfg, fps):
    if not out_cfg.get("enable", False): return None, None
    path = out_cfg.get("path","outputs/out.mp4")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*str(out_cfg.get("fourcc","mp4v")).upper())
    h,w = frame.shape[:2]
    sz = out_cfg.get("size")
    if sz: out_size = (int(sz[0]), int(sz[1]))
    else:  out_size = (w, h)
    writer = cv2.VideoWriter(path, fourcc, float(out_cfg.get("fps", 0) or fps or 25.0), out_size)
    return writer, out_size

def main():
    with open("configs/config_vacancy.yaml","r",encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    zones = [Zone(name=z["name"], polygon=[tuple(p) for p in z["polygon"]], ignored_classes=z.get("ignored_classes")) for z in cfg.get("zones",[])]
    monitor = ZoneVacancyMonitor(zones, present_min_frames=int(cfg.get("present_min_frames",1)))

    model = YOLO(cfg["yolo_model_path"])
    device = cfg.get("device","cpu"); imgsz=int(cfg.get("img_size",960))
    conf=float(cfg.get("yolo_confidence_threshold",0.25)); iou=float(cfg.get("yolo_iou_threshold",0.45))
    tracker_cfg = cfg.get("yolo_tracker_cfg", None)

    use_head_point = bool(cfg.get("use_head_point", False)); head_ratio=float(cfg.get("head_ratio",0.12))
    person_cid = int(cfg.get("person_class_id", 0))

    src = cfg.get("video_source",0)
    fps_cfg = float(cfg.get("video_time_fps",0)); fps_fallback=float(cfg.get("fps",25))
    # lấy FPS từ metadata nếu là file
    def _probe(src):
        if isinstance(src,str) and os.path.isfile(src):
            cap = cv2.VideoCapture(src); fps=cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0; cap.release(); return fps
        return 0
    video_fps = fps_cfg if fps_cfg>0 else (_probe(src) or fps_fallback)
    dt = 1.0 / (video_fps if video_fps>0 else 25.0)

    stream = model.track(source=src, stream=True, imgsz=imgsz, conf=conf, iou=iou,
                         device=device, tracker=tracker_cfg, persist=True, verbose=False, show=False)

    writer = None; out_size = None
    show = bool(cfg.get("show_window",True)); window=cfg.get("window_name","Vacancy Monitor")
    frame_idx = 0

    for res in stream:
        frame = res.orig_img
        if frame is None: continue

        # init writer theo kích thước nguồn. KHÔNG resize frame để hiển thị.
        if writer is None:
            writer, out_size = _make_writer(frame, cfg.get("output",{}), video_fps)

        detections = _build_detections_from_result(res, use_head_point, head_ratio, person_cid)

        video_ts = frame_idx * dt
        canvas, stats = monitor.update(frame, detections, now_ts=video_ts)

        # ghi: nếu cần đổi kích thước thì letterbox để KHÔNG cắt góc
        if writer:
            if out_size and (canvas.shape[1], canvas.shape[0]) != out_size:
                writer.write(_letterbox(canvas, out_size[0], out_size[1]))
            else:
                writer.write(canvas)

        if show:
            cv2.imshow(window, canvas)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        frame_idx += 1

    if writer: writer.release()
    if show: cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
