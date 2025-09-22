# stream single threads 
import os
import yaml
import cv2
from core.person_tracker import PersonTracker
from core.face_recognizer import FaceRecognizer
from utils.visuals import draw_tracked_person


def main():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    tracker = PersonTracker(config)
    recognizer = FaceRecognizer(config)

    known_faces_dir = "data/known_faces"
    if (not os.path.exists(config["face_db_path"])) and os.path.exists(known_faces_dir):
        recognizer.create_database(known_faces_dir)

    src = config.get("video_source", 0)
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{src}'")
        return

    tracked_identities = {}
    last_recog_frame = {}
    recog_every_n = int(config.get("recognize_every_n", 5))
    frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames += 1

        tracked_boxes = tracker.track(frame)
        current_tracked_ids = set()

        for bbox_with_id in tracked_boxes:
            *bbox, track_id = bbox_with_id
            current_tracked_ids.add(track_id)

            if (track_id not in last_recog_frame) or (frames - last_recog_frame[track_id] >= recog_every_n):
                last_recog_frame[track_id] = frames
                if track_id not in tracked_identities or tracked_identities[track_id][0] == "Unknown":
                    name, confidence = recognizer.recognize(frame, bbox)
                    if name:
                        tracked_identities[track_id] = (name, confidence)

            display_name, display_conf = tracked_identities.get(track_id, ("Unknown", None))
            draw_tracked_person(frame, bbox, track_id, display_name, display_conf)

        for obs_id in list(tracked_identities.keys()):
            if obs_id not in current_tracked_ids:
                tracked_identities.pop(obs_id, None)
                last_recog_frame.pop(obs_id, None)

        cv2.imshow("Simple", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
