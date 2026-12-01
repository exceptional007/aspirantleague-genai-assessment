"""Recursive paragraph-aware text chunker with content hashing."""

from __future__ import annotations

import hashlib
import re

from models import LoadedDocument, TextChunk

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def compute_content_hash(text: str) -> str:
    """Compute a normalized SHA-256 hash so trivial whitespace/case differences match."""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _split_large_segment(segment: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split a segment that exceeds chunk_size."""
    if len(segment) <= chunk_size:
        return [segment]

    if not separators or separators[0] == "":
        return [segment[i : i + chunk_size] for i in range(0, len(segment), chunk_size)]

    sep = separators[0]
    parts = segment.split(sep)
    if len(parts) == 1:
        return _split_large_segment(segment, chunk_size, separators[1:])

    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = part if not current else f"{current}{sep}{part}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if len(part) > chunk_size:
                pieces.extend(_split_large_segment(part, chunk_size, separators[1:]))
                current = ""
            else:
                current = part
    if current:
        pieces.append(current)
    return pieces


def recursive_split(
    text: str,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split text into paragraph-aware chunks with character overlap."""
    if not text or not text.strip():
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    raw_pieces = _split_large_segment(text.strip(), chunk_size, SEPARATORS)
    if chunk_overlap <= 0 or len(raw_pieces) <= 1:
        return [p.strip() for p in raw_pieces if p.strip()]

    chunks: list[str] = []
    for idx, piece in enumerate(raw_pieces):
        piece = piece.strip()
        if not piece:
            continue
        if idx > 0 and chunks:
            prev = chunks[-1]
            overlap_text = prev[-chunk_overlap:].lstrip()
            # Avoid cutting mid-word at the start of overlap when possible
            space_idx = overlap_text.find(" ")
            if 0 < space_idx < len(overlap_text) - 1:
                overlap_text = overlap_text[space_idx + 1 :]
            combined = f"{overlap_text} {piece}".strip()
            if len(combined) <= chunk_size + chunk_overlap:
                chunks.append(combined)
                continue
        chunks.append(piece)
    return chunks


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Convert a LoadedDocument into a list of TextChunk objects with metadata."""
    all_chunks: list[TextChunk] = []
    chunk_idx = 0

    for page in document.pages:
        page_texts = recursive_split(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for text in page_texts:
            content_hash = compute_content_hash(text)
            chunk_id = f"{document.doc_id}_p{page.page_number}_c{chunk_idx}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    source_file=document.filename,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    text=text,
                    content_hash=content_hash,
                )
            )
            chunk_idx += 1

    return all_chunks
