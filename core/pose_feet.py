# core/pose_feet.py
from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class FeetPoint:
    x: int
    y: int
    ok: bool


class PoseEstimator:
    """
    Lấy toạ độ 'chân' (điểm chạm đất) từ pose.
    - Backend:
        * 'mediapipe': MediaPipe Pose (CPU), ưu tiên foot_index/heel/ankle
        * 'yolopose' : Ultralytics YOLOv8-Pose (cần model *.pt), ưu tiên mắt cá chân (ankles)
    - show_skeleton: nếu True sẽ vẽ skeleton lên frame; False => không vẽ gì.
    - Nếu không tìm được pose, fallback về đáy giữa bbox (giữa x, y2).
    """

    def __init__(self,
                 pose_backend: str = "mediapipe",
                 show_skeleton: bool = False,
                 yolo_pose_model_path: Optional[str] = None):
        self.backend = pose_backend.lower()
        self.show = bool(show_skeleton)

        # Common state
        self.ok_backend = False

        # Backend: MediaPipe
        self.mp, self.mp_pose, self.pose = None, None, None

        # Backend: YOLOv8 Pose
        self.yolo_pose = None
        self._coco_edges = [
            # COCO 17-keypoints edges (đủ để vẽ mạch lạc)
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),     # arms
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # legs
            (5, 11), (6, 12), (0, 5), (0, 6)             # torso/neck lines
        ]

        if self.backend == "mediapipe":
            try:
                import mediapipe as mp
                self.mp = mp
                self.mp_pose = mp.solutions.pose
                self.pose = self.mp_pose.Pose(
                    model_complexity=0,
                    enable_segmentation=False,
                    smooth_landmarks=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                self.ok_backend = True
            except Exception as e:
                print(f"[PoseEstimator] MediaPipe unavailable: {e}")
                self.ok_backend = False

        elif self.backend == "yolopose":
            try:
                from ultralytics import YOLO
                model_path = yolo_pose_model_path or "yolov8n-pose.pt"
                self.yolo_pose = YOLO(model_path)
                self.ok_backend = True
            except Exception as e:
                print(f"[PoseEstimator] YOLO-Pose unavailable: {e}")
                self.ok_backend = False

        else:
            print(f"[PoseEstimator] Unknown backend '{pose_backend}', fallback disabled.")
            self.ok_backend = False

    # ---------- helpers ----------
    @staticmethod
    def _clamp_box(frame, x1, y1, x2, y2):
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        return x1, y1, x2, y2

    @staticmethod
    def _fallback_feet(x1, y1, x2, y2):
        return int((x1 + x2) / 2), int(y2)

    # # ---------- MediaPipe ----------
    # def _feet_mediapipe(self, frame_bgr, box_xyxy) -> Tuple[int, int, bool, List[Tuple[int, int]]]:
    #     x1, y1, x2, y2 = map(int, box_xyxy)
    #     x1, y1, x2, y2 = self._clamp_box(frame_bgr, x1, y1, x2, y2)
    #     crop = frame_bgr[y1:y2, x1:x2]
    #     if crop.size == 0:
    #         return *self._fallback_feet(x1, y1, x2, y2), False, []

    #     rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    #     res = self.pose.process(rgb)
    #     if not res or not res.pose_landmarks:
    #         return *self._fallback_feet(x1, y1, x2, y2), False, []

    #     lm = res.pose_landmarks.landmark
    #     # ưu tiên các chỉ số chân trong MediaPipe Pose:
    #     # right/left_foot_index(32,31) -> heels(30,29) -> ankles(28,27)
    #     idxs_pref = [32, 31, 30, 29, 28, 27]
    #     pts = []
    #     for i in idxs_pref:
    #         li = lm[i]
    #         if 0.0 <= li.x <= 1.0 and 0.0 <= li.y <= 1.0 and li.visibility > 0.35:
    #             pts.append((int(li.x * (x2 - x1)), int(li.y * (y2 - y1))))
    #     if not pts:
    #         return *self._fallback_feet(x1, y1, x2, y2), False, []

    #     xs = [p[0] for p in pts]
    #     ys = [p[1] for p in pts]
    #     fx, fy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))

    #     # skeleton points (33 mốc); lấy một tập con phổ biến để vẽ
    #     skel_idx = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    #     skel_pts = []
    #     for i in skel_idx:
    #         li = lm[i]
    #         if 0.0 <= li.x <= 1.0 and 0.0 <= li.y <= 1.0 and li.visibility > 0.35:
    #             skel_pts.append((x1 + int(li.x * (x2 - x1)), y1 + int(li.y * (y2 - y1))))
    #         else:
    #             skel_pts.append(None)  # placeholder to keep indices aligned

    #     return x1 + fx, y1 + fy, True, skel_pts

    # # ---------- YOLO-Pose ----------
    # def _feet_yolopose(self, frame_bgr, box_xyxy) -> Tuple[int, int, bool, List[Tuple[int, int]]]:
    #     x1, y1, x2, y2 = map(int, box_xyxy)
    #     x1, y1, x2, y2 = self._clamp_box(frame_bgr, x1, y1, x2, y2)
    #     crop = frame_bgr[y1:y2, x1:x2]
    #     if crop.size == 0:
    #         return *self._fallback_feet(x1, y1, x2, y2), False, []

    #     # predict on crop
    #     res = self.yolo_pose.predict(source=crop, verbose=False)
    #     if not res or len(res) == 0 or res[0].keypoints is None or res[0].keypoints.xy is None:
    #         return *self._fallback_feet(x1, y1, x2, y2), False, []

    #     kps = res[0].keypoints.xy  # shape: (N,17,2)
    #     if kps is None or len(kps) == 0:
    #         return *self._fallback_feet(x1, y1, x2, y2), False, []

    #     # lấy người có bbox lớn nhất trong crop (thường là 1)
    #     kp = kps[0].cpu().numpy()  # (17,2)
    #     # COCO: left_ankle=15, right_ankle=16 (0-based)
    #     ankles = []
    #     for idx in [15, 16]:
    #         x, y = kp[idx]
    #         if 0 <= x < crop.shape[1] and 0 <= y < crop.shape[0]:
    #             ankles.append((int(x), int(y)))
    #     if ankles:
    #         xs = [a[0] for a in ankles]
    #         ys = [a[1] for a in ankles]
    #         fx, fy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))
    #         ok = True
    #     else:
    #         fx, fy = self._fallback_feet(0, 0, crop.shape[1] - 1, crop.shape[0] - 1)
    #         ok = False

    #     # skeleton points absolute (frame coords)
    #     skel_pts = [(x1 + int(p[0]), y1 + int(p[1])) if p is not None else None for p in kp]

    #     return x1 + fx, y1 + fy, ok, skel_pts

    def _draw_skeleton(self, frame_bgr, skel_pts: List[Tuple[int, int]], backend: str):
        if not self.show or not skel_pts:
            return

        if backend == "mediapipe":
            # vẽ điểm
            for p in skel_pts:
                if p is not None:
                    cv2.circle(frame_bgr, p, 2, (0, 255, 255), -1)
            # vẽ line đơn giản giữa vài cặp chính (vai-hông, hông-gối, gối-cổ chân)
            # (vì index ở skel_pts đã là subset; không nối theo POSE_CONNECTIONS để tránh lệch index)
        elif backend == "yolopose":
            # vẽ điểm
            for p in skel_pts:
                if p is not None:
                    cv2.circle(frame_bgr, p, 2, (0, 255, 255), -1)
            # nối theo COCO edges
            for a, b in self._coco_edges:
                if a < len(skel_pts) and b < len(skel_pts):
                    pa = skel_pts[a]; pb = skel_pts[b]
                    if pa is not None and pb is not None:
                        cv2.line(frame_bgr, pa, pb, (0, 255, 255), 1)
                        
    def _feet_mediapipe(self, frame_bgr, box_xyxy):
        x1, y1, x2, y2 = map(int, box_xyxy)
        x1, y1, x2, y2 = self._clamp_box(frame_bgr, x1, y1, x2, y2)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0 or self.pose is None:
            return *self._fallback_feet(x1, y1, x2, y2), False, []

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res or not res.pose_landmarks:
            return *self._fallback_feet(x1, y1, x2, y2), False, []

        lm = res.pose_landmarks.landmark
        ankles = []
        for i in [28, 27]:  # left_ankle=28, right_ankle=27
            li = lm[i]
            if 0.0 <= li.x <= 1.0 and 0.0 <= li.y <= 1.0 and li.visibility > 0.35:
                ankles.append((int(li.x * (x2 - x1)), int(li.y * (y2 - y1))))

        if len(ankles) == 2:
            (ax1, ay1), (ax2, ay2) = ankles
            fx, fy = (ax1 + ax2) // 2, (ay1 + ay2) // 2
            return x1 + fx, y1 + fy, True, []
        else:
            fx, fy = self._fallback_feet(0, 0, crop.shape[1]-1, crop.shape[0]-1)
            return x1 + fx, y1 + fy, False, []

    def _feet_yolopose(self, frame_bgr, box_xyxy):
        import numpy as np
        x1, y1, x2, y2 = map(int, box_xyxy)
        x1, y1, x2, y2 = self._clamp_box(frame_bgr, x1, y1, x2, y2)

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0 or self.yolo_pose is None:
            return *self._fallback_feet(x1, y1, x2, y2), False, []

        res = self.yolo_pose.predict(source=crop, verbose=False)
        if not res or getattr(res[0], "keypoints", None) is None:
            return *self._fallback_feet(x1, y1, x2, y2), False, []

        kps = getattr(res[0].keypoints, "xy", None)
        if kps is None or kps.shape[0] == 0:
            return *self._fallback_feet(x1, y1, x2, y2), False, []

        kp = kps[0].cpu().numpy()  
        try:
            la = kp[15]; ra = kp[16]  
            if (np.any(np.isnan(la)) or np.any(np.isnan(ra)) or
                not (0 <= la[0] < crop.shape[1] and 0 <= la[1] < crop.shape[0]) or
                not (0 <= ra[0] < crop.shape[1] and 0 <= ra[1] < crop.shape[0])):
                raise ValueError("invalid ankle points")

            ax1, ay1 = int(la[0]), int(la[1])
            ax2, ay2 = int(ra[0]), int(ra[1])
            fx, fy = (ax1 + ax2) // 2, (ay1 + ay2) // 2
            return x1 + fx, y1 + fy, True, []
        except Exception:
            fx, fy = self._fallback_feet(0, 0, crop.shape[1]-1, crop.shape[0]-1)
            return x1 + fx, y1 + fy, False, []
        

    def get_feet_point(self, frame_bgr: np.ndarray, box_xyxy):
        """
        Trả về đúng 1 điểm: trung điểm 2 mắt cá (fallback: đáy giữa bbox).
        Đồng thời vẽ skeleton nếu self.show = True.
        """
        if self.ok_backend:
            if self.backend == "mediapipe":
                fx, fy, ok, skel = self._feet_mediapipe(frame_bgr, box_xyxy)
                self._draw_skeleton(frame_bgr, skel, "mediapipe")
                return fx, fy
            elif self.backend == "yolopose":
                fx, fy, ok, skel = self._feet_yolopose(frame_bgr, box_xyxy)
                self._draw_skeleton(frame_bgr, skel, "yolopose")
                return fx, fy

        # Fallback chung nếu backend tắt hoặc lỗi
        x1, y1, x2, y2 = map(int, box_xyxy)
        return self._fallback_feet(x1, y1, x2, y2)





