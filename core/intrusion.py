# core/intrusion.py
from __future__ import annotations
import cv2, numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional, Set
from collections import defaultdict

@dataclass
class Zone:
    name: str
    polygon: List[Tuple[int, int]]
    mode: str = "forbidden"             # "forbidden" | "count"
    allowed_classes: Optional[List[int]] = None
    count_once_per_track: bool = True   # (không ảnh hưởng hiển thị)
    color: Tuple[int,int,int] = (0,0,255)

@dataclass
class IntrusionEvent:
    zone: str
    track_id: int
    class_id: int
    bbox: Tuple[int,int,int,int]

class ZoneMonitor:
    """
    - Chỉ vẽ polygon; KHÔNG vẽ text (để main xử lý Unicode).
    - Nhận 'point' trong detection (ưu tiên), nếu không sẽ dùng centroid bbox.
    - Stats trả về:
        mode="forbidden": {"intruding": bool, "total": int}
        mode="count":     {"in_zone": int, "total": int}
    """
    def __init__(self, zones: List[Zone], class_names: Dict[int,str] | None = None):
        self.zones = zones
        self.class_names = class_names or {0: "person"}

        # prev & now set cho tính transition vào zone
        self._prev_inside_count: Dict[str, Set[int]] = defaultdict(set)
        self._now_inside_count: Dict[str, Set[int]] = defaultdict(set)

        self._prev_inside_forbidden: Dict[str, Set[int]] = defaultdict(set)
        self._now_inside_forbidden: Dict[str, Set[int]] = defaultdict(set)

        # totals
        self._count_totals: Dict[str, int] = defaultdict(int)
        self._forbidden_totals: Dict[str, int] = defaultdict(int)

    @staticmethod
    def _centroid(x1,y1,x2,y2):
        return (x1+x2)/2.0, (y1+y2)/2.0

    @staticmethod
    def _inside(pt, polygon):
        return cv2.pointPolygonTest(np.array(polygon, dtype=np.float32), pt, False) >= 0

    def update(self, frame, detections: List[Dict[str,Any]]):
        canvas = frame.copy()

        # reset frame-now sets
        self._now_inside_count.clear()
        self._now_inside_forbidden.clear()

        # vẽ polygon
        for z in self.zones:
            cv2.polylines(canvas, [np.array(z.polygon, dtype=np.int32)], True, z.color, 2)

        # duyệt detection -> cập nhật inside-now
        for det in detections:
            tid = int(det.get("id", -1))
            x1,y1,x2,y2 = map(int, det.get("boxes", [0,0,0,0]))
            cid = int(det.get("cls", -1))

            # ưu tiên điểm bàn chân
            pt = det.get("point")
            if pt is not None:
                cx, cy = float(pt[0]), float(pt[1])
            else:
                cx, cy = self._centroid(x1,y1,x2,y2)

            for z in self.zones:
                if z.allowed_classes is not None and cid in z.allowed_classes:
                    continue
                if self._inside((cx,cy), z.polygon):
                    if z.mode == "count":
                        self._now_inside_count[z.name].add(tid)
                    else:
                        self._now_inside_forbidden[z.name].add(tid)

        # cập nhật totals theo transition outside->inside
        for z in self.zones:
            if z.mode == "count":
                prev_ids = self._prev_inside_count[z.name]
                now_ids  = self._now_inside_count[z.name]
                entered  = now_ids - prev_ids
                if entered:
                    self._count_totals[z.name] += len(entered)
                self._prev_inside_count[z.name] = set(now_ids)
            else:
                prev_ids = self._prev_inside_forbidden[z.name]
                now_ids  = self._now_inside_forbidden[z.name]
                entered  = now_ids - prev_ids
                if entered:
                    self._forbidden_totals[z.name] += len(entered)
                self._prev_inside_forbidden[z.name] = set(now_ids)

        # build stats
        stats: Dict[str, Dict[str, Any]] = {}
        for z in self.zones:
            if z.mode == "count":
                stats[z.name] = {
                    "in_zone": len(self._now_inside_count[z.name]),
                    "total": self._count_totals[z.name],
                    "color": z.color,
                    "mode": z.mode,
                }
            else:
                stats[z.name] = {
                    "intruding": len(self._now_inside_forbidden[z.name]) > 0,
                    "total": self._forbidden_totals[z.name],
                    "color": z.color,
                    "mode": z.mode,
                }

        # events (nếu bạn cần dùng để log thêm)
        events: List[IntrusionEvent] = []  # để trống ở bản này (đã có totals)

        return canvas, events, stats
