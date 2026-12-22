"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy}."""

import json
import os
import numpy as np
from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def tdir(topic_id: str) -> str:
    """Validate topic_id to prevent path traversal and return its directory."""
    if not topic_id.isalnum():
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    """Persist chunks and embeddings to disk and update in-memory cache."""
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    np.save(os.path.join(d, "vectors.npy"), vectors)
    _cache[topic_id] = (chunks, vectors)


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    """Load chunks and embeddings from cache or disk; return None if missing."""
    if topic_id in _cache:
        return _cache[topic_id]
    d = tdir(topic_id)
    chunks_path = os.path.join(d, "chunks.json")
    vectors_path = os.path.join(d, "vectors.npy")
    if not os.path.exists(chunks_path) or not os.path.exists(vectors_path):
        return None
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(vectors_path)
    obj = (chunks, vectors)
    _cache[topic_id] = obj
    return obj
