"""Sentence-aware chunking with overlap. Keeps page + section metadata."""

import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
# Require real chapter section headings (e.g. "11.1 Production of Sound"), not numeric text like "1.5 km?"
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Z][A-Za-z0-9 ,:\-]{2,80})$")


def _words(s: str) -> int:
    return len(s.split())


def chunk_pages(
    pages: list[dict], target_words: int = 140, overlap_words: int = 30
) -> list[dict]:
    """Split extracted pages into overlapping sentence-boundary chunks."""
    chunks, section = [], "Introduction"
    buf, buf_pages = [], set()

    def flush():
        nonlocal buf, buf_pages
        if not buf:
            return
        text = " ".join(buf).strip()
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted(buf_pages),
                    "section": section,
                }
            )
        # Overlap: carry the tail sentences forward
        tail, n = [], 0
        for s in reversed(buf):
            n += _words(s)
            tail.insert(0, s)
            if n >= overlap_words:
                break
        buf, buf_pages = tail, set()

    for p in pages:
        # Join hard-wrapped lines into paragraphs, keeping headings on their own
        lines, para = p["text"].split("\n"), []
        units = []
        for ln in lines:
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush()
                buf, buf_pages = [], set()
                section = u[1]
                continue
            for s in SENT.split(u):
                s = s.strip()
                if not s:
                    continue
                # Very long 'sentences' (bullet lists, formulas) -> hard split by words
                if _words(s) > target_words:
                    w = s.split()
                    parts = [
                        " ".join(w[i : i + target_words])
                        for i in range(0, len(w), target_words)
                    ]
                else:
                    parts = [s]
                for part in parts:
                    buf.append(part)
                    buf_pages.add(p["page"])
                    if _words(" ".join(buf)) >= target_words:
                        flush()
    flush()
    return chunks
