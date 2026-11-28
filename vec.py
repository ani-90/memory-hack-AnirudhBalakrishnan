"""Vector index over facts and raw messages. Optional: if the embedding model is unavailable the system
degrades to SQL + BM25 and keeps working. Vectors live in the `embeddings` table, so the forget engine
removes them together with the items they describe.
"""
from __future__ import annotations

import os
import sys

import numpy as np

MODEL_NAME = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CACHE = os.environ.get("EMBED_CACHE", "/opt/models" if os.path.isdir("/opt/models") else ".models")


class Vectors:
    def __init__(self, store) -> None:
        self.s = store
        self._model = None
        self._failed = False
        self._mat: tuple[list[tuple[str, str]], np.ndarray] | None = None  # cache; dropped on any change

    @property
    def model(self):
        if self._model is None and not self._failed:
            try:
                from fastembed import TextEmbedding
                self._model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE, local_files_only=_offline())
            except Exception as e:
                print(f"[vec] embeddings disabled: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
                self._failed = True
        return self._model

    @property
    def enabled(self) -> bool:
        return self.model is not None

    def _embed(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def add(self, item_type: str, item_id: str, text: str) -> None:
        if not text or not self.enabled:
            return
        v = self._embed([text[:600]])[0]
        self.s.db.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?)", (item_type, str(item_id), v.tobytes()))
        self._mat = None

    def remove(self, item_type: str, item_id: str) -> None:
        self.s.db.execute("DELETE FROM embeddings WHERE item_type=? AND item_id=?", (item_type, str(item_id)))
        self._mat = None

    def invalidate(self) -> None:
        self._mat = None

    def search(self, query: str, k: int = 8, item_type: str | None = None) -> list[tuple[str, str, float]]:
        if not self.enabled:
            return []
        if self._mat is None:
            rows = self.s.db.execute("SELECT item_type, item_id, vec FROM embeddings").fetchall()
            keys = [(r["item_type"], r["item_id"]) for r in rows]
            mat = np.frombuffer(b"".join(r["vec"] for r in rows), dtype=np.float32).reshape(len(rows), -1) if rows \
                else np.zeros((0, 1), dtype=np.float32)
            self._mat = (keys, mat)
        keys, mat = self._mat
        if not keys:
            return []
        sims = mat @ self._embed([query])[0]
        out = []
        for i in np.argsort(-sims)[: k * 3]:
            if item_type is None or keys[i][0] == item_type:
                out.append((keys[i][0], keys[i][1], float(sims[i])))
            if len(out) >= k:
                break
        return out


def _offline() -> bool:
    """True when the model is already cached locally (always the case in the container): never touch the network."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return True
    return os.path.isdir(CACHE) and any(d.startswith("models--") for d in os.listdir(CACHE))
