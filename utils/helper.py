import time
import cv2

class SafeGUI:
    def __init__(self):
        self.available = self._probe()

    def _probe(self):
        try:
            cv2.namedWindow("__probe__", cv2.WINDOW_NORMAL)
            cv2.destroyWindow("__probe__")
            return True
        except cv2.error:
            return False

    def imshow(self, title, frame):
        if self.available:
            try:
                cv2.imshow(title, frame)
            except cv2.error:
                self.available = False

    def wait_key(self, delay_ms=1):
        if self.available:
            try:
                return cv2.waitKey(delay_ms) & 0xFF
            except cv2.error:
                self.available = False
        time.sleep(max(delay_ms, 1) / 1000.0)
        return -1

    def destroy_all(self):
        if self.available:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
