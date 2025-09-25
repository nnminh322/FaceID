from __future__ import annotations
import cv2, numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict

RED   = (0, 0, 255)
GREEN = (0, 255, 0)
YELLOW= (0,255,255)
BLUE  = (255, 0, 0)

@dataclass
class Zone:
    name: str
    polygon: List[Tuple[int, int]]
    ignored_classes: Optional[List[int]] = None
    color_idle: Tuple[int,int,int] = RED
    color_present: Tuple[int,int,int] = GREEN

class ZoneVacancyMonitor:
    """
    Input detections: [{"id": int, "boxes":[x1,y1,x2,y2], "cls": int, "point":[cx,cy]}]
    now_ts là thời gian theo video (s).
    """
    def __init__(self, zones, class_names=None, present_min_frames: int = 1):
        self.zones = zones
        self.class_names = class_names or {0: "person"}
        self._now_inside = defaultdict(set)
        self._last_occupied_ts = {z.name: 0.0 for z in zones}
        self._initialized = False
        self.present_min_frames = int(present_min_frames)
        self._present_streak = {z.name: 0 for z in zones}

    @staticmethod
    def _centroid(x1,y1,x2,y2): return (x1+x2)/2.0, (y1+y2)/2.0
    @staticmethod
    def _inside(pt, polygon): return cv2.pointPolygonTest(np.array(polygon, np.float32), pt, False) >= 0
    @staticmethod
    def _poly_text_anchor(poly):
        arr = np.array(poly, dtype=np.int32)
        x,y,w,h = cv2.boundingRect(arr)
        return (x, max(0, y-6))

    def update(self, frame, detections: List[Dict[str,Any]], now_ts: float):
        canvas = frame.copy()
        self._now_inside.clear()

        if not self._initialized:
            for z in self.zones:
                self._last_occupied_ts[z.name] = now_ts
            self._initialized = True

        for det in detections:
            tid = int(det.get("id", -1))
            x1,y1,x2,y2 = map(int, det.get("boxes", [0,0,0,0]))
            cid = int(det.get("cls", -1))
            pt = det.get("point")
            cx, cy = ( (pt[0], pt[1]) if pt is not None else self._centroid(x1,y1,x2,y2) )

            # vẽ điểm
            cv2.circle(canvas, (int(cx), int(cy)), 5, YELLOW, -1, lineType=cv2.LINE_AA)

            for z in self.zones:
                if z.ignored_classes and cid in z.ignored_classes:
                    continue
                if self._inside((cx,cy), z.polygon):
                    self._now_inside[z.name].add(tid)

        stats = {}
        for z in self.zones:
            n_inside = len(self._now_inside[z.name])
            self._present_streak[z.name] = self._present_streak[z.name] + 1 if n_inside>0 else 0
            present = self._present_streak[z.name] >= self.present_min_frames

            if present:
                self._last_occupied_ts[z.name] = now_ts
                secs = 0.0; color = z.color_present
            else:
                secs = max(0.0, now_ts - self._last_occupied_ts[z.name])
                color = z.color_idle

            poly_np = np.array(z.polygon, dtype=np.int32)
            cv2.polylines(canvas, [poly_np], True, color, 2)
            anchor = self._poly_text_anchor(z.polygon)
            cv2.putText(canvas, f"{secs:.1f}s", anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            stats[z.name] = {"inside": n_inside, "vacant": not present, "vacant_seconds": secs}

        return canvas, stats
