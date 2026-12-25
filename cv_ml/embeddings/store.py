"""
Embedding Store  —  Feature 2 / 3
===================================
Manages the on-disk and in-memory store of registered face embeddings.

Storage layout
--------------
  cv_ml/embeddings/data/<student_id>.npy
      numpy array of shape (128,) — the mean embedding averaged over all
      registered photos.

The store is populated during student registration and loaded into memory
once per process (lazy, on first use during an attendance session).

Thread safety
-------------
This is a single-process development server.  No locking is needed now.
If the app is ever deployed with multiple workers, a Redis/shared-memory
store should replace this.
"""

import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class EmbeddingStore:
    """
    In-memory embedding store backed by .npy files.

    _store maps  student_id (str)  →  embedding (np.ndarray shape (128,))
    """

    def __init__(self):
        self._store: dict[str, np.ndarray] = {}
        os.makedirs(DATA_DIR, exist_ok=True)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, student_id: str, embedding: np.ndarray) -> str:
        """
        Save one embedding vector to disk and update the in-memory store.

        Parameters
        ----------
        student_id : str   e.g. "1RUA25CSE0037"
        embedding  : np.ndarray shape (128,)

        Returns
        -------
        str  — absolute path to the saved .npy file
        """
        path = os.path.join(DATA_DIR, f"{student_id}.npy")
        np.save(path, embedding.astype(np.float32))
        self._store[student_id] = embedding.astype(np.float32)
        return path

    def load(self, student_id: str) -> np.ndarray:
        """
        Load one embedding from disk into memory.

        Raises
        ------
        FileNotFoundError  if the .npy file does not exist.
        """
        path = os.path.join(DATA_DIR, f"{student_id}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No embedding found for student '{student_id}'. "
                "Register their face first."
            )
        emb = np.load(path).astype(np.float32)
        self._store[student_id] = emb
        return emb

    def load_all(self) -> int:
        """
        Load all .npy files from DATA_DIR into self._store.

        Returns
        -------
        int  — number of embeddings loaded
        """
        new_store = {}
        count = 0
        for fname in os.listdir(DATA_DIR):
            if fname.endswith(".npy"):
                student_id = fname[:-4]
                try:
                    new_store[student_id] = np.load(
                        os.path.join(DATA_DIR, fname)
                    ).astype(np.float32)
                    count += 1
                except Exception:
                    pass  # corrupt file — skip silently
        self._store = new_store
        return count

    def delete(self, student_id: str) -> None:
        """Remove a student's embedding file and memory entry."""
        path = os.path.join(DATA_DIR, f"{student_id}.npy")
        if os.path.exists(path):
            os.remove(path)
        self._store.pop(student_id, None)

    def count(self) -> int:
        """Number of embeddings currently in memory."""
        return len(self._store)

    def has(self, student_id: str) -> bool:
        """True if an in-memory embedding exists for this student."""
        return student_id in self._store

    # ── Recognition ───────────────────────────────────────────────────────

    def find_closest(
        self,
        query: np.ndarray,
        extractor,           # EmbeddingExtractor — passed to avoid circular import
        threshold: float = 0.363,
    ) -> dict | None:
        """
        Find the registered student whose embedding is most similar to `query`.

        Parameters
        ----------
        query      : np.ndarray shape (128,)  L2-normalised query embedding
        extractor  : EmbeddingExtractor instance (provides cosine_similarity)
        threshold  : float  minimum cosine similarity to accept a match
                     Default 0.363 = OpenCV SFace FAR 1e-3 threshold.

        Returns
        -------
        dict | None
            {
              "student_id": str,
              "similarity": float,   # cosine similarity in [−1, 1]
            }
            Returns None if no stored embedding exceeds the threshold.
        """
        if not self._store:
            return None

        best_sid   = None
        best_score = -999.0

        for student_id, stored_emb in self._store.items():
            score = extractor.cosine_similarity(query, stored_emb)
            if score > best_score:
                best_score = score
                best_sid   = student_id

        if best_sid is None or best_score < threshold:
            return None

        return {"student_id": best_sid, "similarity": float(best_score)}

    def find_all_matches(
        self,
        query: np.ndarray,
        extractor,
        threshold: float = 0.363,
    ) -> list[dict]:
        """
        Return all registered students above threshold, sorted by similarity
        descending. Used for debugging; normally you just need find_closest().
        """
        if not self._store:
            return []

        results = []
        for student_id, stored_emb in self._store.items():
            score = extractor.cosine_similarity(query, stored_emb)
            if score >= threshold:
                results.append({"student_id": student_id,
                                 "similarity": float(score)})

        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results
