"""Word-window chunking that keeps source/page provenance."""
from __future__ import annotations

from .config import CFG


def chunk_text(text: str, chunk_size: int = CFG.chunk_size_words,
               overlap: int = CFG.chunk_overlap_words) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size - 1))  # guarantees forward progress
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def create_financial_chunks(records: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for rec in records:
        for piece in chunk_text(rec["text"]):
            chunks.append({
                "id": len(chunks),
                "source": rec["source"],
                "page": rec["page"],
                "text": piece,
                "content_type": rec.get("content_type", "text"),
                "image_path": rec.get("image_path"),
                "sha256": rec.get("sha256"),
            })
    return chunks
