# server.py
import os
import json
import yaml
import cv2
import uuid
import asyncio
import logging
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime
from threading import Lock
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

import uvicorn

os.makedirs("./logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("./logs/face_attendance_server.log"), logging.StreamHandler()],
)
logger = logging.getLogger("FaceAttendanceServer")

config: Dict[str, Any] = {}
executor = ThreadPoolExecutor(max_workers=8)
db_lock = Lock()
active_sessions: Dict[str, Any] = {}

from core.person_tracker import PersonTracker
from core.face_recognizer import FaceRecognizer
from utils.visuals import draw_tracked_person

face_recognizer: Optional[FaceRecognizer] = None


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    faces_in_db: int


class SearchResponse(BaseModel):
    label: str
    confidence: Optional[float] = None
    status: str


class AddResponse(BaseModel):
    status: str
    message: str


class RemoveResponse(BaseModel):
    status: str
    message: str


class ListResponse(BaseModel):
    faces: List[str]
    count: int


class ErrorResponse(BaseModel):
    error: str


class StreamSession:
    def __init__(self, session_id: str, rtsp_url: str, config: Dict[str, Any]):
        self.session_id = session_id
        self.rtsp_url = rtsp_url
        self.config = config
        self.tracker = PersonTracker(config)  # mỗi session có tracker riêng
        self.tracked_identities: Dict[int, tuple[str, Optional[float]]] = {}
        self.attendance_records: Dict[str, Dict[str, Any]] = {}
        self.is_running = False
        self.cap: Optional[cv2.VideoCapture] = None

    def start(self):
        self.cap = cv2.VideoCapture(self.rtsp_url)
        if not self.cap.isOpened():
            raise Exception(f"Could not open RTSP stream: {self.rtsp_url}")
        self.is_running = True
        logger.info(f"Started session {self.session_id} for {self.rtsp_url}")

    def process_frame(self, frame):
        tracked_boxes = self.tracker.track(frame)
        current_tracked_ids = set()
        current_detections = []

        for bbox_with_id in tracked_boxes:
            *bbox, track_id = bbox_with_id
            current_tracked_ids.add(track_id)

            if track_id not in self.tracked_identities or self.tracked_identities[track_id][0] == "Unknown":
                with db_lock:
                    name, confidence = face_recognizer.recognize(frame, bbox)
                if name:
                    self.tracked_identities[track_id] = (name, confidence)
                    self.record_attendance(track_id, name, confidence)

            display_name, display_conf = self.tracked_identities.get(track_id, ("Unknown", None))
            draw_tracked_person(frame, bbox, track_id, display_name, display_conf)

            current_detections.append(
                {"track_id": track_id, "name": display_name, "confidence": display_conf, "bbox": bbox}
            )

        for obs_id in list(self.tracked_identities.keys()):
            if obs_id not in current_tracked_ids:
                self.tracked_identities.pop(obs_id, None)

        return frame, current_detections

    def record_attendance(self, track_id: int, name: str, confidence: Optional[float]):
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        if name != "Unknown" and (name not in self.attendance_records or self.attendance_records[name]["date"] != date_str):
            self.attendance_records[name] = {"date": date_str, "time": time_str, "confidence": confidence}
            logger.info(f"Attendance recorded: {name} at {time_str}")
            return True
        return False

    def stop(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        logger.info(f"Stopped session {self.session_id}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global config, face_recognizer

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    face_recognizer = FaceRecognizer(config)

    known_faces_dir = "data/known_faces"
    if not os.path.exists(config["face_db_path"]) and os.path.exists(known_faces_dir):
        logger.info("Face database not found. Creating a new one.")
        face_recognizer.create_database(known_faces_dir)

    yield

    for session_id, session in list(active_sessions.items()):
        session.stop()
    executor.shutdown()


app = FastAPI(
    title="Face Recognition Attendance API",
    description="API for real-time face recognition attendance system",
    version="1.0.0",
    lifespan=lifespan,
)

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    session_id = None
    try:
        data = await websocket.receive_text()
        rtsp_url = json.loads(data)["rtsp_url"]

        session_id = str(uuid.uuid4())
        session = StreamSession(session_id, rtsp_url, config)
        session.start()
        active_sessions[session_id] = session

        while session.is_running:
            ret, frame = session.cap.read()
            if not ret:
                break

            loop = asyncio.get_event_loop()
            processed_frame, detections = await loop.run_in_executor(executor, session.process_frame, frame)

            _, buffer = cv2.imencode(".jpg", processed_frame)
            await websocket.send_bytes(buffer.tobytes())

            await websocket.send_json({"type": "detections", "detections": detections, "timestamp": datetime.now().isoformat()})

    except WebSocketDisconnect:
        logger.info(f"Client disconnected from session {session_id}")
    except Exception as e:
        logger.error(f"Error in stream session {session_id}: {e}")
    finally:
        if session_id and session_id in active_sessions:
            active_sessions[session_id].stop()
            del active_sessions[session_id]


@app.get("/health", response_model=HealthResponse)
async def health_check():
    try:
        with db_lock:
            nfaces = face_recognizer.vector_store.get_ntotal() if face_recognizer else 0
        return {"status": "healthy", "timestamp": datetime.now().isoformat(), "faces_in_db": nfaces}
    except Exception as e:
        logger.error(f"Health check error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/search", response_model=SearchResponse)
async def search_face(image: UploadFile = File(...)):
    try:
        if not image or not (image.filename and allowed_file(image.filename)):
            raise HTTPException(status_code=400, detail="Invalid or missing image file")

        contents = await image.read()
        img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        loop = asyncio.get_event_loop()
        with db_lock:
            label, confidence = await loop.run_in_executor(executor, face_recognizer.recognize_from_image, img)

        if label is None:
            raise HTTPException(status_code=400, detail="No face detected in the image")

        return {"label": label, "confidence": float(confidence) if confidence else None, "status": "recognized" if label != "Unknown" else "unknown"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in search_face: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/add", response_model=AddResponse)
async def add_face(image: UploadFile = File(...), label: str = Form(...)):
    try:
        if not image or not label or not (image.filename and allowed_file(image.filename)):
            raise HTTPException(status_code=400, detail="Invalid input")

        contents = await image.read()
        img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        loop = asyncio.get_event_loop()
        with db_lock:
            success, message = await loop.run_in_executor(executor, face_recognizer.add_new_employee, label, img)

        if not success:
            raise HTTPException(status_code=400, detail=message)

        return {"status": "success", "message": message}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in add_face: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/remove", response_model=RemoveResponse)
async def remove_face(label: str = Form(...)):
    try:
        if not label:
            raise HTTPException(status_code=400, detail="No label provided")

        loop = asyncio.get_event_loop()
        with db_lock:
            success, message = await loop.run_in_executor(executor, face_recognizer.vector_store.remove_face, label)

        if not success:
            raise HTTPException(status_code=404, detail=message)

        return {"status": "success", "message": message}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in remove_face: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/list", response_model=ListResponse)
async def list_faces():
    try:
        loop = asyncio.get_event_loop()
        with db_lock:
            labels = await loop.run_in_executor(executor, face_recognizer.list_faces)
        return {"faces": labels, "count": len(labels)}
    except Exception as e:
        logger.error(f"Error in list_faces: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/attendance/{session_id}")
async def get_attendance(session_id: str):
    if session_id not in active_sessions:
        return {"error": "Session not found"}
    return active_sessions[session_id].attendance_records


@app.get("/sessions")
async def list_sessions():
    return {"sessions": list(active_sessions.keys())}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in {"png", "jpg", "jpeg"}


if __name__ == "__main__":
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    server_cfg = cfg.get("server", {}) if isinstance(cfg, dict) else {}

    mode = str(server_cfg.get("mode", "local")).lower()        # "local" | "ngrok"
    host = server_cfg.get("host", "0.0.0.0")
    port = int(server_cfg.get("port", 8000))

    tunnel = None

    if mode == "ngrok":
        try:
            from pyngrok import ngrok
        except Exception as e:
            raise RuntimeError("Bạn chọn mode=ngrok nhưng chưa cài pyngrok: pip install pyngrok") from e

        token = server_cfg.get("ngrok_token")
        if not token:
            raise RuntimeError("Thiếu server.ngrok_token trong configs/config.yaml")

        ngrok.set_auth_token(token)
        bind_tls = bool(server_cfg.get("ngrok_bind_tls", True))
        tunnel = ngrok.connect(port, bind_tls=bind_tls)
        logger.info(f"Ngrok URL: {tunnel.public_url}")

    else:
        logger.info(f"Server running locally at http://{host}:{port}")

    try:
        uvicorn.run("server:app", host=host, port=port, reload=False)
    finally:
        if tunnel is not None:
            try:
                ngrok.disconnect(tunnel.public_url)
            except Exception:
                pass
            try:
                ngrok.kill()
            except Exception:
                pass
