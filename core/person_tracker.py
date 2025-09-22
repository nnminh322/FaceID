# core/person_tracker.py
from __future__ import annotations
import numpy as np
from typing import List
from ultralytics import YOLO
import os

try:
    from boxmot.trackers.bytetrack.bytetrack import ByteTrack
    _HAS_BOXMOT = True
except Exception:
    _HAS_BOXMOT = False


class PersonTracker:
    """
    Trả về: List[[x1, y1, x2, y2, track_id], ...] theo từng frame.
    Hỗ trợ 2 backend:
      - "ultralytics": dùng YOLOv8 built-in tracker (khuyên dùng)
      - "boxmot_bytetrack": pipeline YOLO detect -> ByteTrack.update(...) như code cũ
    """

    def __init__(self, config: dict):
        self.model = YOLO(config["yolo_model_path"])
        self.conf_thres = float(config.get("yolo_confidence_threshold", 0.35))
        self.iou_thres  = float(config.get("yolo_iou_threshold", 0.45))
        self.imgsz      = int(config.get("img_size", 640))
        self.device     = config.get("device", "cpu")

        self.backend = str(config.get("tracker_backend", "ultralytics")).lower()
        tracker_cfg_path = config.get("yolo_tracker_cfg", "configs/bytetrack_custom.yaml")
        if not os.path.isabs(tracker_cfg_path):
            self.ultra_tracker_cfg = os.path.join(os.getcwd(), tracker_cfg_path)
        else:
            self.ultra_tracker_cfg = tracker_cfg_path
        print(self.ultra_tracker_cfg)


        # External ByteTrack (boxmot)
        if self.backend == "boxmot_bytetrack":
            if not _HAS_BOXMOT:
                raise RuntimeError("boxmot chưa được cài. Hãy `pip install boxmot` hoặc dùng backend=ultralytics")
            self.tracker = ByteTrack(
                min_conf=float(config.get("min_conf", 0.1)),
                track_thresh=float(config.get("track_thresh", 0.45)),
                match_thresh=float(config.get("match_thresh", 0.8)),
                track_buffer=int(config.get("track_buffer", 25)),
                frame_rate=int(config.get("fps", 30)),
                per_class=False,
            )

    def _track_ultralytics(self, frame) -> List[List[int]]:
        """
        Dùng YOLO.track() với persist=True để giữ ID.
        Lọc class=0 (person) ngay trong model để giảm nhiễu.
        """
        results = self.model.track(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_thres,
            iou=self.iou_thres,
            device=self.device,
            classes=[0],                   
            persist=True,                  
            tracker=os.path.abspath(self.ultra_tracker_cfg),
            verbose=False,
            stream=False,                  
        )
        if not results:
            return []
        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return []

        # boxes.id có thể None nếu không bật tracking đúng cách
        ids = boxes.id
        clss = boxes.cls
        xyxy = boxes.xyxy
        if ids is None or xyxy is None:
            return []

        ids_np = ids.cpu().numpy().astype(int).reshape(-1)
        cls_np = clss.cpu().numpy().astype(int).reshape(-1) if clss is not None else np.zeros_like(ids_np)
        xyxy_np = xyxy.cpu().numpy().astype(int)

        mask = (ids_np != -1) & (cls_np == 0)
        xyxy_np = xyxy_np[mask]
        ids_np = ids_np[mask]

        out = []
        for (x1, y1, x2, y2), tid in zip(xyxy_np, ids_np):
            out.append([int(x1), int(y1), int(x2), int(y2), int(tid)])
        return out

    # -------------------- Backend: BoxMOT ByteTrack (cách cũ) --------------------
    def _make_dets(self, results):
        # results[0] là Results của Ultralytics predict()
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy().reshape(-1, 1)
        cls  = boxes.cls.cpu().numpy().reshape(-1, 1)

        # chỉ person
        mask = (cls.flatten() == 0)
        xyxy, conf, cls = xyxy[mask], conf[mask], cls[mask]
        if xyxy.shape[0] == 0:
            return np.empty((0, 6), dtype=np.float32)

        dets = np.hstack([xyxy, conf, cls]).astype(np.float32)
        return dets

    def _track_boxmot(self, frame) -> List[List[int]]:
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_thres,
            iou=self.iou_thres,
            device=self.device,
            verbose=False
        )
        dets = self._make_dets(results)
        tracks = self.tracker.update(dets, frame)
        if tracks is None or len(tracks) == 0:
            return []
        out = []
        for row in tracks:
            x1, y1, x2, y2, tid = map(int, row[:5])
            out.append([x1, y1, x2, y2, tid])
        return out

    def track(self, frame) -> List[List[int]]:
        if self.backend == "ultralytics":
            return self._track_ultralytics(frame)
        elif self.backend == "boxmot_bytetrack":
            return self._track_boxmot(frame)
        else:
            return self._track_ultralytics(frame)
