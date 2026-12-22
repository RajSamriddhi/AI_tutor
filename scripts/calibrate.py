"""Find MIN_SIM: print top-1 cosine for in-scope vs out-of-scope questions.

Run: python -m scripts.calibrate Sound.pdf
"""

import sys
import numpy as np
from app import chunker, extract, llm

pdf_path = sys.argv[1] if len(sys.argv) > 1 else "Sound.pdf"
pages = extract.extract_pages(pdf_path)
chunks = chunker.chunk_pages(pages)
vecs = np.vstack(
    [
        llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)

IN = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?",
]
OUT = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop",
]


def top(q: str) -> float:
    return float((vecs @ llm.embed(["search_query: " + q])[0]).max())


in_scores = [top(q) for q in IN]
out_scores = [top(q) for q in OUT]
print("chunks   :", len(chunks))
print("in-scope :", [round(x, 3) for x in in_scores])
print("out-scope:", [round(x, 3) for x in out_scores])
print(
    "suggested MIN_SIM ~",
    round((min(in_scores) + max(out_scores)) / 2, 3),
    "(if min(in) <= max(out) your retrieval/chunking needs work)",
)
