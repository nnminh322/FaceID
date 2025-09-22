# utils/videoio.py
import queue
import threading
import cv2


class VideoCaptureThread:
    """
    Reader chạy ở thread riêng nhưng KHÔNG chạy vượt quá consumer.
    Dùng queue size=1 và put()/get() blocking để tạo backpressure.
    => Ổn định thứ tự, không nhảy frame.
    """
    def __init__(self, src=0):
        # Cho phép "0" (str) -> 0 (int)
        if isinstance(src, str) and src.isdigit():
            src = int(src)

        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise IOError(f"Không thể mở nguồn video: {src}")

        # Nếu backend hỗ trợ, giảm buffer driver để tránh tích lũy
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.q = queue.Queue(maxsize=1)  # size 1 để đồng bộ nhịp
        self.stopped = False
        self.thread = threading.Thread(target=self._reader, daemon=True)

    def _reader(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stop()
                return
            # BLOCK nếu consumer chưa lấy frame trước đó
            self.q.put(frame)  # blocking

    def start(self):
        self.thread.start()
        return self

    def read(self, timeout=None):
        """
        Blocking get(); sẽ đợi đến khi có frame kế tiếp.
        """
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
