# main_intrusion.py — BẢN GỐC KHÔNG Hardener/Shield (chỉ YOLO tracker + Pose + Zone + FaceID)
import os
import yaml
import cv2
from datetime import datetime
from typing import List, Tuple, Any

from core.person_tracker import PersonTracker
from core.face_recognizer import FaceRecognizer
from core.intrusion import Zone, ZoneMonitor
from core.pose_feet import PoseEstimator              # đã trả về trung điểm 2 mắt cá (fallback đáy bbox)
from utils.unicode_drawer import UnicodeDrawer       # nếu chưa có, thay bằng cv2.putText

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import glob


def _parse_video_source(src_cfg):
    src = src_cfg
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    return src


def _load_zones_from_config(cfg):
    zones_cfg = cfg.get("forbidden_zones", []) or []
    zones = []
    for z in zones_cfg:
        poly = [tuple(map(int, p)) for p in z.get("polygon", [])]
        if not poly:
            continue
        zones.append(
            Zone(
                name=z.get("name", "Zone"),
                polygon=poly,
                mode=z.get("mode", "forbidden"),   # "count" | "forbidden"
                allowed_classes=z.get("allowed_classes", None),
                count_once_per_track=bool(z.get("count_once_per_track", True)),
                color=tuple(z.get("color", [0, 0, 255])),
            )
        )
    return zones


def _pick_fourcc_by_ext(path: str) -> int:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".avi":
        return cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter_fourcc(*"mp4v")


def main():
    # 1) Load config
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 2) Init detector/tracker + face recognizer
    tracker = PersonTracker(config)
    recognizer = FaceRecognizer(config)

    # 3) Pose (MediaPipe hoặc YOLO-Pose tuỳ config)
    pose_backend = str(config.get("pose_backend", "mediapipe")).lower()
    pose_show = bool(config.get("pose_show_skeleton", False))
    yolo_pose_path = config.get("yolo_pose_model_path", "yolov8n-pose.pt")
    pose_est = PoseEstimator(
        pose_backend=pose_backend,
        show_skeleton=pose_show,
        yolo_pose_model_path=yolo_pose_path
    )

    # 4) Unicode drawer (Pillow) cho tiếng Việt
    ui_font_path = config.get("ui_font_path", "fonts/Roboto-Regular.ttf")
    drawer = UnicodeDrawer(ui_font_path, size=int(config.get("ui_font_size", 22)))

    # 5) Face DB nếu cần
    known_faces_dir = "data/known_faces"
    if (not os.path.exists(config["face_db_path"])) and os.path.exists(known_faces_dir):
        recognizer.create_database(known_faces_dir)

    # 6) Video source
    src = _parse_video_source(config.get("video_source", 0))
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{src}'")
        return

    # 7) Zones + monitor
    zones = _load_zones_from_config(config)
    monitor = ZoneMonitor(zones=zones, class_names={0: "person"})

    # 8) Face-ID state (dùng ID từ tracker)
    tracked_identities = {}   # tid -> (name, conf)
    last_recog_frame = {}     # tid -> last frame index
    last_logged_name = {}     # tid -> last name đã log
    face_log: List[str] = []  # các dòng "Tên - 10h52p28s"
    max_face_log = int(config.get("face_log_max_lines", 8))
    recog_every_n = int(config.get("recognize_every_n", config.get("frames_before_recognize", 5)))
    frames = 0

    # 9) Viz flags
    show_id = bool(config.get("viz_show_track_id_yellow", False))
    show_fp = bool(config.get("viz_show_feet_point", False))
    show_xy = bool(config.get("viz_show_feet_coords", False))
    fp_color = tuple(config.get("viz_feet_color", [0, 255, 255]))
    fp_r = int(config.get("viz_feet_radius", 4))
    fp_th = int(config.get("viz_feet_thickness", 2))

    # 10) Video writer
    output_path = config.get("output_video_path", "")
    writer = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames += 1

            # a) Track người (YOLO tracker → dùng tid gốc)
            tracked_boxes = tracker.track(frame)  # [[x1,y1,x2,y2,tid], ...]
            current_tracked_ids = set()

            # b) Face recognition theo chu kỳ, theo tid
            for x1, y1, x2, y2, tid in tracked_boxes:
                current_tracked_ids.add(tid)
                if (tid not in last_recog_frame) or (frames - last_recog_frame[tid] >= recog_every_n):
                    last_recog_frame[tid] = frames
                    if tid not in tracked_identities or tracked_identities[tid][0] == "Unknown":
                        name, conf = recognizer.recognize(frame, [x1, y1, x2, y2])
                        if name:
                            tracked_identities[tid] = (name, conf)
                            if name != "Unknown" and last_logged_name.get(tid) != name:
                                now = datetime.now()
                                tstr = f"{now:%H}h{now:%M}p{now:%S}s"
                                face_log.append(f"{name} - {tstr}")
                                if len(face_log) > max_face_log:
                                    face_log = face_log[-max_face_log:]
                                last_logged_name[tid] = name

            # c) Vẽ bbox + label theo tid
            from utils.visuals import draw_tracked_person
            for x1, y1, x2, y2, tid in tracked_boxes:
                display_name, display_conf = tracked_identities.get(tid, ("Unknown", None))
                draw_tracked_person(frame, [x1, y1, x2, y2], tid, display_name, display_conf)

            # d) Detections cho monitor — dùng điểm chân (trung điểm 2 mắt cá)
            detections = []
            for x1, y1, x2, y2, tid in tracked_boxes:
                fx, fy = pose_est.get_feet_point(frame, (x1, y1, x2, y2))
                detections.append({
                    "id": int(tid),
                    "boxes": [int(x1), int(y1), int(x2), int(y2)],
                    "cls": 0,
                    "conf": 1.0,
                    "point": (int(fx), int(fy))
                })

            # e) Zone monitor
            annotated_frame, events, stats = monitor.update(frame, detections)
            canvas = annotated_frame

            # f) Vẽ ID vàng + điểm bàn chân (tuỳ cờ)
            if show_id or show_fp:
                for det in detections:
                    tid = int(det["id"])
                    x1, y1, x2, y2 = map(int, det["boxes"])
                    fx, fy = det.get("point", (None, None))
                    if show_id:
                        cv2.putText(canvas, f"ID {tid}", (x1 + 4, max(0, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                    if show_fp and fx is not None and fy is not None:
                        cv2.circle(canvas, (int(fx), int(fy)), fp_r, fp_color, fp_th, cv2.LINE_AA)
                        if show_xy:
                            cv2.putText(canvas, f"({int(fx)},{int(fy)})", (int(fx) + 6, int(fy) - 6),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, fp_color, 1, cv2.LINE_AA)

            # g) Overlay góc trái trên (zone stats)
            x0, y0, dy = 20, 20, int(config.get("ui_line_spacing", 28))
            for z in zones:
                s = stats.get(z.name, {})
                if z.mode == "forbidden":
                    intrude = bool(s.get("intruding", False))
                    total   = int(s.get("total", 0))
                    text    = f"{z.name}: {'Cảnh báo xâm nhập' if intrude else 'Không có xâm nhập'} - total={total}"
                    color   = (0,0,255) if intrude else (0,255,0)
                else:
                    in_zone = int(s.get("in_zone", 0))
                    total   = int(s.get("total", 0))
                    text    = f"{z.name}: in_zone={in_zone} total={total}"
                    color   = z.color
                canvas = drawer.draw(canvas, text, (x0, y0), color_bgr=color)
                y0 += dy

            # h) Overlay góc phải trên (face log)
            h, w = canvas.shape[:2]
            xr, y = w - 20, 20
            face_lines = ["Khuôn mặt nhận diện được:"] + face_log
            canvas = drawer.draw_block_right(
                canvas, face_lines, (xr, y),
                header_color=(0,255,0), line_color=(0,255,255),
                pad=10, gap=6, with_panel=True, panel_alpha=0.28
            )

            # i) Writer
            if output_path and writer is None:
                os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
                src_fps = cap.get(cv2.CAP_PROP_FPS)
                if not src_fps or src_fps <= 1.0:
                    src_fps = float(config.get("fps", 25))
                fourcc = _pick_fourcc_by_ext(output_path)
                writer = cv2.VideoWriter(output_path, fourcc, src_fps, (w, h))
                if not writer.isOpened():
                    print(f"Warning: Could not open VideoWriter for '{output_path}'.")
                    writer = None
            if writer is not None:
                writer.write(canvas)

            # j) Dọn identity đã mất (theo tid)
            for obs_id in list(tracked_identities.keys()):
                if obs_id not in current_tracked_ids:
                    tracked_identities.pop(obs_id, None)
                    last_recog_frame.pop(obs_id, None)
                    last_logged_name.pop(obs_id, None)

            # k) Hiển thị
            cv2.imshow("Simple", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
