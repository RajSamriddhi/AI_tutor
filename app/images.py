"""Image metadata loading, embedding index construction, and diagram selection."""

import json
import os
import numpy as np
from . import config as C, llm


def load_images(path: str = "data/images.json") -> list[dict]:
    """Load diagram metadata and verify each referenced image file exists."""
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        img_path = os.path.join("static/images", it["filename"])
        assert os.path.exists(img_path), f"missing {it['filename']}"
    return items


def image_text(it: dict) -> str:
    """Format image metadata as an asymmetric search_document string."""
    return f"search_document: {it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items: list[dict]) -> np.ndarray:
    """Embed all image descriptions once."""
    return llm.embed([image_text(i) for i in items])


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray,
    grounded: bool = True,
) -> dict | None:
    """Select ONE best image or None. Score = 0.6*sim(query) + 0.4*sim(answer) + keyword bonus."""
    if not grounded:
        return None
    qv = llm.embed(["search_query: " + query, "search_query: " + answer_text[:500]])
    s = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])
    ql = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        s[j] += 0.03 * sum(k.lower() in ql for k in it["keywords"])  # tie-breaker only
    j = int(np.argmax(s))
    if s[j] < C.IMG_MIN_SIM:
        return None
    return {
        **items[j],
        "url": f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3),
    }
