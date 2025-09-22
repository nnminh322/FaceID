# core/face_vectorstore.py
import faiss
import os
import numpy as np
from typing import List, Union

class FaceVectorStore:
    def __init__(self, db_path: str, embedding_dim: int):
        self.db_path = db_path
        self.labels_path = os.path.splitext(self.db_path)[0] + ".labels.txt"
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.labels: List[str] = []

        if os.path.exists(self.db_path) and os.path.exists(self.labels_path):
            self.__load()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        if os.path.exists(self.labels_path):
            os.remove(self.labels_path)

    def __load(self):
        self.index = faiss.read_index(self.db_path)
        with open(self.labels_path, "r", encoding="utf-8") as f:
            self.labels = [line.strip() for line in f.readlines()]

    def add(self, embeddings: np.ndarray, labels: Union[str, List[str]]):
        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if isinstance(labels, str):
            labels = [labels]

        if embeddings.shape[0] != len(labels):
            raise ValueError("embedding number must be equal to label length")

        self.index.add(embeddings)
        self.labels.extend(labels)

    def search(self, embedding_query: np.ndarray, top_k: int = 1):
        if self.index.ntotal == 0:
            return None, None

        distances, indices = self.index.search(embedding_query, top_k)
        
        l2_sq_distance = distances[0][0]
        
        cosine_similarity = 1.0 - (l2_sq_distance / 2.0)

        label = self.labels[indices[0][0]]

        return cosine_similarity, label

    def save(self):
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        faiss.write_index(self.index, self.db_path)
        with open(self.labels_path, 'w', encoding='utf-8') as f:
            for label in self.labels:
                f.write(f"{label}\n")

    def get_ntotal(self):
        return self.index.ntotal
    
    def get_all_labels(self):
        """
        Trả về một set chứa tất cả các nhãn (tên người) duy nhất đã được lưu.
        """
        return set(self.labels)
    
    def remove_face(self, name: str) -> tuple[bool, str]:
        """
        Xóa tất cả các bản ghi...
        """
        indices_to_keep = [i for i, label in enumerate(self.labels) if label != name]

        if len(indices_to_keep) == self.index.ntotal:
            return False, f"Face with label '{name}' not found."

        vectors_to_keep = self.index.reconstruct_n(0, self.index.ntotal)[indices_to_keep]
        labels_to_keep = [self.labels[i] for i in indices_to_keep]

        new_index = faiss.IndexFlatL2(self.embedding_dim)
        new_index.add(vectors_to_keep)

        self.index = new_index
        self.labels = labels_to_keep

        self.save()
        
        return True, f"Face with label '{name}' removed successfully."