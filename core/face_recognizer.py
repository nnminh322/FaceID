#core/face_regconizer_demo.py
import insightface
import numpy as np
import os
import cv2
from sklearn.preprocessing import normalize
from core.face_vectorstore import FaceVectorStore

def safe_imread(filepath, flags=cv2.IMREAD_COLOR):
    """
    Hàm đọc ảnh an toàn, xử lý được đường dẫn Unicode (tiếng Việt) 
    và tránh được patch của ultralytics.
    """
    try:
        with open(filepath, 'rb') as f:
            nparr = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(nparr, flags)
        return img
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None
    
    
    
class FaceRecognizer:
    def __init__(self, config):
        self.model_name = config["arcface_model"]
        self.db_path = config["face_db_path"]
        self.recognition_threshold = float(config["face_recognition_threshold"])

        insight_root = os.path.abspath(
            config.get("insightface_root", "./models/insightface")
        )
        os.makedirs(insight_root, exist_ok=True)

        self.model = insightface.app.FaceAnalysis(
            name=self.model_name,
            root=insight_root,
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],
        )
        # self.model.prepare(ctx_id=-1, det_size=(640, 640))
        self.model.prepare(ctx_id=-1, det_size=(1024, 1024))  # thay 640x640 → 1024x1024

        self.vector_store = FaceVectorStore(db_path=self.db_path, embedding_dim=512)

    def create_database(self, known_faces_dir):
        print("Creating/Updating face database...")
        
        existing_labels = self.vector_store.get_all_labels()
        print(f"Found {len(existing_labels)} existing labels in the database.")
        
        all_embeddings = []
        all_labels = []
        
        for person_name in os.listdir(known_faces_dir):
            if person_name in existing_labels:
                print(f"Skipping '{person_name}', already in the database.")
                continue

            person_dir = os.path.join(known_faces_dir, person_name)
            if os.path.isdir(person_dir):
                print(f"Processing new person: {person_name}") # Thêm log để dễ theo dõi
                for image_name in os.listdir(person_dir):
                    image_path = os.path.join(person_dir, image_name)
                    img = safe_imread(image_path)

                    if img is None:
                        continue

                    faces = self.model.get(img)
                    if faces and len(faces) == 1:
                        emb = (
                            normalize(faces[0].normed_embedding.reshape(1, -1))
                            .astype("float32")
                            .flatten()
                        )
                        all_embeddings.append(emb)
                        all_labels.append(person_name)
                    else:
                        print(
                            f"Warning: No face or multiple faces detected in {image_path}"
                        )

        if len(all_embeddings) > 0:
            print(f"Adding {len(all_labels)} new faces to the database.")
            all_embeddings_np = np.array(all_embeddings)
            self.vector_store.add(embeddings=all_embeddings_np, labels=all_labels)
            self.vector_store.save()
        else:
            print("No new faces to add.")

    # def recognize(self, frame, person_bbox):
    #     x1, y1, x2, y2 = person_bbox
    #     person_crop = frame[y1:y2, x1:x2]
    #     if person_crop.size == 0:
    #         return None, None

    #     faces = self.model.get(person_crop)
    #     if not faces:
    #         return None, None

    #     main_face = max(
    #         faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])
    #     )
    #     embedding = normalize(main_face.normed_embedding.reshape(1, -1)).astype(
    #         "float32"
    #     )

    #     if self.vector_store.get_ntotal() > 0:
    #         cosine_similarity, label = self.vector_store.search(
    #             embedding_query=embedding
    #         )

    #         if cosine_similarity > self.recognition_threshold:
    #             return label, cosine_similarity

    #     return "Unknown", None
    # core/face_recognizer.py  —— thay toàn bộ hàm recognize()
    
    def recognize(self, frame, person_bbox, min_side=30, use_fullframe_fallback=True):
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = map(int, person_bbox)

        # CLAMP bbox vào khung trước khi crop
        x1 = max(0, min(x1, W-1));  x2 = max(0, min(x2, W-1))
        y1 = max(0, min(y1, H-1));  y2 = max(0, min(y2, H-1))
        if x2 <= x1 or y2 <= y1:
            return "Unknown", None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "Unknown", None

        # Nếu bbox quá nhỏ thì gần như chắc chắn mặt nhỏ → thử full-frame luôn (nếu bật)
        if min(x2-x1, y2-y1) < min_side and use_fullframe_fallback:
            faces = self.model.get(frame)
            if not faces:
                return "Unknown", None
            # chọn mặt có overlap lớn nhất với bbox người
            best, best_ov = None, -1.0
            pb_area = max(1, (x2-x1)*(y2-y1))
            for f in faces:
                fx1, fy1, fx2, fy2 = f.bbox.astype(int)
                ix1, iy1 = max(x1, fx1), max(y1, fy1)
                ix2, iy2 = min(x2, fx2), min(y2, fy2)
                iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
                ov = (iw*ih) / pb_area
                if ov > best_ov:
                    best, best_ov = f, ov
            main_face = best if best is not None else max(faces, key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        else:
            # Ưu tiên phần trên của người để mặt to hơn
            top = y1 + int(0.7*(y2 - y1))
            crop_top = frame[y1:top, x1:x2] if top > y1 else crop
            faces = self.model.get(crop_top)
            if not faces:
                if not use_fullframe_fallback:
                    return "Unknown", None
                faces = self.model.get(frame)
                if not faces:
                    return "Unknown", None
                # ghép lại vào bbox người như trên
                best, best_ov = None, -1.0
                pb_area = max(1, (x2-x1)*(y2-y1))
                for f in faces:
                    fx1, fy1, fx2, fy2 = f.bbox.astype(int)
                    ix1, iy1 = max(x1, fx1), max(y1, fy1)
                    ix2, iy2 = min(x2, fx2), min(y2, fy2)
                    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
                    ov = (iw*ih) / pb_area
                    if ov > best_ov:
                        best, best_ov = f, ov
                main_face = best if best is not None else max(faces, key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
            else:
                main_face = max(faces, key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))

        emb = normalize(main_face.normed_embedding.reshape(1, -1)).astype("float32")
        if self.vector_store.get_ntotal() > 0:
            cos, label = self.vector_store.search(embedding_query=emb)
            if cos is not None and cos > self.recognition_threshold:
                return label, float(cos)
        return "Unknown", None

    def list_faces(self):
        """
        Trả về danh sách các nhãn (tên người) đã được lưu trong cơ sở dữ liệu.
        """
        labels = self.vector_store.get_all_labels()
        return list(labels)
    
    def recognize_from_image(self, img):
        """
        Recognizes a face from a full image.
        This function first detects a face and then performs recognition.
        """
        faces = self.model.get(img)
        if not faces:
            return "Unknown", None

        main_face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        
        person_bbox = main_face.bbox.astype(int)
        x1, y1, x2, y2 = person_bbox
        person_crop = img[y1:y2, x1:x2]

        if person_crop.size == 0:
            return "Unknown", None

        embedding = normalize(main_face.normed_embedding.reshape(1, -1)).astype("float32")

        if self.vector_store.get_ntotal() > 0:
            cosine_similarity, label = self.vector_store.search(embedding_query=embedding)

            if cosine_similarity > self.recognition_threshold:
                return label, cosine_similarity

        return "Unknown", None