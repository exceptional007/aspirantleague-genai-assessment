"""Paragraph-aware recursive text chunking and deduplication."""

from chunking.text_chunker import chunk_document, compute_content_hash, recursive_split

__all__ = ["chunk_document", "compute_content_hash", "recursive_split"]
