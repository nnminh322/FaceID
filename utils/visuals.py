import cv2

# Màu sắc
BGR_BLUE = (255, 0, 0)
BGR_GREEN = (0, 255, 0)
BGR_RED = (0, 0, 255)
BGR_WHITE = (255, 255, 255)

def draw_tracked_person(frame, bbox, track_id, name, confidence):
    """Vẽ bounding box và thông tin của người được track lên frame."""
    x1, y1, x2, y2 = map(int, bbox)
    
    color = BGR_GREEN
    if name == "Unknown":
        color = BGR_WHITE
    elif name == "Recognizing...":
        color = BGR_BLUE

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"ID: {track_id} | {name}"
    if confidence is not None:
        label += f" ({confidence:.2f})"

    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BGR_WHITE, 2)