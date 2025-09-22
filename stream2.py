# main.py
import os
import queue
import threading
import yaml
import cv2

from core.person_tracker import PersonTracker
from core.face_recognizer import FaceRecognizer
from utils.visuals import draw_tracked_person  



def clamp_bbox(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(0, min(w,     int(x2)))
    y2 = max(0, min(h,     int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def derive_head_bbox(person_bbox, frame_shape, head_ratio=0.55, min_head_px=24):
    """
    Lấy bbox phần đầu từ bbox người để tăng tỉ lệ detect mặt.
    head_ratio: 0.45~0.6 tuỳ scene.
    """
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = person_bbox
    bb = clamp_bbox(x1, y1, x2, y2, w, h)
    if bb is None:
        return None
    x1, y1, x2, y2 = bb
    H = y2 - y1
    if H < 4:
        return None
    head_y2 = y1 + max(min_head_px, int(H * head_ratio))
    head_y2 = min(head_y2, y2)
    return clamp_bbox(x1, y1, x2, head_y2, w, h)


class VideoCaptureThread:
    """
    Reader chạy ở thread riêng nhưng KHÔNG vượt trước consumer.
    Dùng queue size=1 + put()/get() blocking => backpressure, giữ thứ tự, không nhảy frame.
    """
    def __init__(self, src=0):
        if isinstance(src, str) and src.isdigit():
            src = int(src)

        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise IOError(f"Không thể mở nguồn video: {src}")

        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.q = queue.Queue(maxsize=1)
        self.stopped = False
        self.thread = threading.Thread(target=self._reader, daemon=True)

    def _reader(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stop()
                return
            self.q.put(frame)  

    def start(self):
        self.thread.start()
        return self

    def read(self, timeout=None):
        return self.q.get(timeout=timeout)

    def stop(self):
        self.stopped = True
        try:
            self.thread.join(timeout=2)
        except Exception:
            pass
        self.cap.release()

    def get_properties(self):
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return width, height, fps



def processing_worker(config, frame_queue, display_queue, stop_event):
    """
    Lấy frame -> detect/track -> (recognize: head trước, rồi full-body) -> vẽ -> push display.
    Queue size=1 + blocking => không drop frame.
    """
    try:
        cv2.setNumThreads(1)  
    except Exception:
        pass

    tracker = PersonTracker(config)
    recognizer = FaceRecognizer(config)

    recog_every_n      = int(config.get("recognize_every_n", 3))       # nhận diện dày hơn cho đa luồng
    fixed_tracker_fps  = int(config.get("fixed_tracker_fps", 15))      # FPS cố định cho ByteTrack
    head_ratio         = float(config.get("head_crop_ratio", 0.55))    # tỉ lệ phần đầu trong bbox người

    try:
        tracker.update_fps(fixed_tracker_fps)
    except Exception:
        pass

    known_faces_dir = "data/known_faces"
    need_build_db = (recognizer.vector_store.get_ntotal() == 0) or (not os.path.exists(config["face_db_path"]))
    if need_build_db and os.path.exists(known_faces_dir):
        print("[INIT] Tạo DB khuôn mặt từ:", known_faces_dir)
        recognizer.create_database(known_faces_dir)

    try:
        print(f"[WORKER] Face DB ntotal = {recognizer.vector_store.get_ntotal()}, "
              f"thr = {recognizer.recognition_threshold}")
    except Exception:
        pass

    tracked_identities = {} 
    last_recog_frame = {}   
    frame_idx = 0

    print("[WORKER] Sẵn sàng.")
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=0.5)  
        except queue.Empty:
            continue

        frame_idx += 1
        tracked_boxes = tracker.track(frame)  
        current_tracked_ids = set()

        for bbox_with_id in tracked_boxes:
            *person_bbox, track_id = bbox_with_id
            current_tracked_ids.add(track_id)

            need_recog = (track_id not in last_recog_frame) or \
                         (frame_idx - last_recog_frame[track_id] >= recog_every_n)

            if need_recog:
                last_recog_frame[track_id] = frame_idx

                head_bbox = derive_head_bbox(person_bbox, frame.shape, head_ratio=head_ratio)
                name, conf = (None, None)
                if head_bbox is not None:
                    name, conf = recognizer.recognize(frame, head_bbox)

                if not name or name == "Unknown":
                    name2, conf2 = recognizer.recognize(frame, tuple(person_bbox))
                    if name2 and name2 != "Unknown":
                        name, conf = name2, conf2

                if name and name != "Unknown":
                    tracked_identities[track_id] = (name, conf)

            display_name, display_conf = tracked_identities.get(track_id, ("Unknown", None))
            draw_tracked_person(frame, person_bbox, track_id, display_name, display_conf)

        for obs_id in list(tracked_identities.keys()):
            if obs_id not in current_tracked_ids:
                tracked_identities.pop(obs_id, None)
                last_recog_frame.pop(obs_id, None)

        try:
            display_queue.put(frame, timeout=0.5)
        except queue.Full:
            pass



def main():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    video_source = config.get("video_source", 0)

    frame_queue = queue.Queue(maxsize=1)
    display_queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()

    video_getter = VideoCaptureThread(video_source).start()

    processing_thread = threading.Thread(
        target=processing_worker,
        args=(config, frame_queue, display_queue, stop_event),
        daemon=True,
    )
    processing_thread.start()

    writer = None
    out_path = config.get("output_video_path")
    if out_path:
        w, h, fps_src = video_getter.get_properties()
        fps_out = fps_src if fps_src and fps_src > 0 else float(config.get("fixed_writer_fps", 15))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        writer = cv2.VideoWriter(out_path, fourcc, fps_out, (w, h))

    print("Bắt đầu stream. Nhấn 'q' để thoát.")
    try:
        while True:
            try:
                frame_from_getter = video_getter.read(timeout=1.0)
                frame_queue.put(frame_from_getter, timeout=1.0)
            except queue.Empty:
                continue
            except queue.Full:
                pass

            try:
                display_frame = display_queue.get(timeout=1.0)
                if writer:
                    writer.write(display_frame)
                cv2.imshow("Stable MT Stream", display_frame)
            except queue.Empty:
                pass

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        print("Đang dừng...")
        stop_event.set()
        video_getter.stop()
        processing_thread.join(timeout=2)
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print("Đã thoát.")


if __name__ == "__main__":
    main()
