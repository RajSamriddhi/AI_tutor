"""Automated tests for chunker and API error handling (runs offline with FAKE_MODELS=1)."""

import os

os.environ["FAKE_MODELS"] = "1"

import pymupdf
from fastapi.testclient import TestClient
from app.chunker import chunk_pages
from app.main import app

client = TestClient(app)


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    text = (
        "11.1 Production of Sound\n"
        + "Sound is produced by vibrating objects. " * 25
        + "\n11.2 Propagation of Sound\n"
        + "Sound travels through a medium as compressions and rarefactions. " * 25
    )
    page.insert_text((72, 72), text)
    return doc.tobytes()


def test_chunker_respects_section_and_overlap():
    pages = [
        {
            "page": 1,
            "text": "11.1 Production of Sound\n" + "Vibration produces sound waves. " * 40,
        }
    ]
    chunks = chunk_pages(pages, target_words=50, overlap_words=10)
    assert len(chunks) >= 2
    assert chunks[0]["section"] == "11.1 Production of Sound"
    assert chunks[0]["pages"] == [1]


def test_upload_rejects_non_pdf_extension():
    r = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_upload_rejects_fake_pdf_magic_bytes():
    r = client.post(
        "/upload", files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")}
    )
    assert r.status_code == 400
    assert "not a real PDF" in r.json()["detail"]


def test_upload_rejects_scanned_pdf():
    doc = pymupdf.open()
    doc.new_page()  # blank page, 0 extractable chars
    r = client.post(
        "/upload", files={"file": ("blank.pdf", doc.tobytes(), "application/pdf")}
    )
    assert r.status_code == 422


def test_chat_unknown_and_invalid_topic_id():
    r1 = client.post("/chat", json={"topicId": "../../etc", "question": "What is sound?"})
    assert r1.status_code == 400

    r2 = client.post("/chat", json={"topicId": "nonexistent123", "question": "What is sound?"})
    assert r2.status_code == 404


def test_chat_validation_empty_and_too_long():
    r1 = client.post("/chat", json={"topicId": "abc123", "question": ""})
    assert r1.status_code == 422

    r2 = client.post("/chat", json={"topicId": "abc123", "question": "x" * 501})
    assert r2.status_code == 422


def test_upload_and_chat_roundtrip():
    pdf_bytes = _make_sample_pdf_bytes()
    up = client.post(
        "/upload", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")}
    )
    assert up.status_code == 200
    data = up.json()
    assert "topicId" in data
    tid = data["topicId"]

    imgs = client.get(f"/images/{tid}")
    assert imgs.status_code == 200
    assert len(imgs.json()) == 6

    ch = client.post("/chat", json={"topicId": tid, "question": "How is sound produced?"})
    assert ch.status_code == 200
    body = ch.json()
    assert "answer" in body
    assert "sources" in body
