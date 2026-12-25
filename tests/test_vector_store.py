"""Tests for src.vector_store using TEST-ONLY fake embeddings.

IMPORTANT: Fake embeddings defined here are strictly for automated unit testing.
The real application must use src.embeddings.GeminiEmbedder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from src.text_chunker import TextChunk
from src.vector_store import VectorStore


def _make_chunk(filename: str, page_number: int, chunk_index: int, text: str) -> TextChunk:
    stem = Path(filename).stem.lower().replace(" ", "_")
    chunk_id = f"{stem}_{page_number}_{chunk_index}"
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        metadata={
            "chunk_id": chunk_id,
            "filename": filename,
            "page_number": page_number,
            "chunk_index": chunk_index,
            "token_count": len(text.split()),
        },
    )


class _TestOnlyFakeEmbedder:
    """TEST-ONLY deterministic 4D embedding stub that tracks call count."""

    def __init__(self) -> None:
        self.call_count = 0
        self.embedded_chunks_count = 0

    @staticmethod
    def vector_for(text: str) -> list[float]:
        lower = text.lower()
        # Simple orthogonal-ish topic axes strictly for deterministic test retrieval.
        return [
            1.0 if "rag" in lower or "retrieval" in lower else 0.05,
            1.0 if "chromadb" in lower or "vector" in lower else 0.05,
            1.0 if "telugu" in lower or "తెలుగు" in lower else 0.05,
            1.0 if "biology" in lower or "cell" in lower else 0.05,
        ]

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> list[list[float]]:
        self.call_count += 1
        self.embedded_chunks_count += len(chunks)
        return [self.vector_for(chunk.text) for chunk in chunks]


def test_persists_chunks_with_metadata_across_reopen(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_test_db"
    embedder = _TestOnlyFakeEmbedder()
    chunks = [
        _make_chunk("rag_notes.pdf", 1, 0, "RAG combines retrieval with generation."),
        _make_chunk("rag_notes.pdf", 2, 0, "ChromaDB stores vector embeddings locally."),
    ]

    store = VectorStore(persist_directory=db_dir, collection_name="test_persist")
    result = store.index_document("rag_notes.pdf", chunks, embedder)

    assert result["status"] == "indexed"
    assert result["embedded"] is True
    assert result["added"] == 2
    assert result["skipped"] == 0
    assert embedder.call_count == 1

    # Reopen a fresh VectorStore instance pointing at the same persistent directory.
    reopened = VectorStore(persist_directory=db_dir, collection_name="test_persist")
    assert reopened.count() == 2
    assert reopened.has_document("rag_notes.pdf") is True

    docs = reopened.list_documents()
    assert docs == [
        {
            "filename": "rag_notes.pdf",
            "chunk_count": 2,
            "page_count": 2,
            "pages": [1, 2],
            "used_ocr": False,
        }
    ]

    matches = reopened.query(embedder.vector_for("vector chromadb"), top_k=1)
    assert len(matches) == 1
    assert matches[0]["chunk_id"] == "rag_notes_2_0"
    assert matches[0]["metadata"]["filename"] == "rag_notes.pdf"
    assert matches[0]["metadata"]["page_number"] == 2
    assert matches[0]["metadata"]["chunk_id"] == "rag_notes_2_0"


def test_index_document_skips_duplicate_without_reembedding(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "chroma_dup", collection_name="test_dup")
    embedder = _TestOnlyFakeEmbedder()
    chunks = [
        _make_chunk("physics.pdf", 1, 0, "Vector magnitudes and retrieval basics."),
        _make_chunk("physics.pdf", 1, 1, "More RAG notes on page one."),
    ]

    first = store.index_document("physics.pdf", chunks, embedder)
    second = store.index_document("physics.pdf", chunks, embedder)

    assert first["status"] == "indexed"
    assert second["status"] == "skipped"
    assert second["embedded"] is False
    assert second["added"] == 0
    assert second["skipped"] == 2
    assert embedder.call_count == 1
    assert store.count() == 2


def test_add_chunks_skips_duplicate_ids_and_existing_files(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "chroma_ids", collection_name="test_ids")
    embedder = _TestOnlyFakeEmbedder()
    chunk_a = _make_chunk("notes.pdf", 1, 0, "RAG introduction.")
    chunk_b = _make_chunk("notes.pdf", 1, 1, "ChromaDB overview.")

    # Duplicate chunk_a within the same batch.
    counts1 = store.add_chunks(
        [chunk_a, chunk_a, chunk_b],
        embedder.embed_chunks([chunk_a, chunk_a, chunk_b]),
    )
    assert counts1 == {"added": 2, "skipped": 1}

    # Attempting to add again for the already-indexed file skips everything.
    counts2 = store.add_chunks(
        [chunk_a, _make_chunk("notes.pdf", 2, 0, "New page for existing file.")],
        embedder.embed_chunks([chunk_a, chunk_b]),
        skip_existing_files=True,
    )
    assert counts2 == {"added": 0, "skipped": 2}
    assert store.count() == 2


def test_list_delete_and_reset_documents(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "chroma_mgmt", collection_name="test_mgmt")
    embedder = _TestOnlyFakeEmbedder()

    bio_chunks = [_make_chunk("biology.pdf", 1, 0, "Biology studies cell structure.")]
    telugu_chunks = [
        _make_chunk("telugu_guide.pdf", 1, 0, "తెలుగు అధ్యయన సూచనలు."),
        _make_chunk("telugu_guide.pdf", 3, 0, "తెలుగు పాఠ్య వివరణ."),
    ]
    store.index_document("biology.pdf", bio_chunks, embedder)
    store.index_document("telugu_guide.pdf", telugu_chunks, embedder)

    assert [d["filename"] for d in store.list_documents()] == [
        "biology.pdf",
        "telugu_guide.pdf",
    ]
    assert store.count() == 3

    # Delete a non-existent file returns 0 cleanly.
    assert store.delete_document("missing.pdf") == 0

    # Delete one document leaves the other intact.
    deleted = store.delete_document("biology.pdf")
    assert deleted == 1
    assert store.has_document("biology.pdf") is False
    assert store.has_document("telugu_guide.pdf") is True
    assert store.count() == 2

    # Reset clears the entire index and remains usable.
    store.reset()
    assert store.count() == 0
    assert store.list_documents() == []

    # Can re-index cleanly after reset.
    reindexed = store.index_document("biology.pdf", bio_chunks, embedder)
    assert reindexed["status"] == "indexed"
    assert store.count() == 1


def test_query_with_filename_filter_handles_small_subset(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "chroma_query", collection_name="test_query")
    embedder = _TestOnlyFakeEmbedder()

    store.index_document(
        "doc_a.pdf",
        [_make_chunk("doc_a.pdf", 1, 0, "RAG retrieval concept.")],
        embedder,
    )
    store.index_document(
        "doc_b.pdf",
        [
            _make_chunk("doc_b.pdf", 1, 0, "RAG retrieval details."),
            _make_chunk("doc_b.pdf", 2, 0, "Biology cell membrane."),
        ],
        embedder,
    )

    # Request top_k=5 even though doc_a.pdf only has 1 chunk.
    filtered = store.query(embedder.vector_for("rag retrieval"), top_k=5, filename="doc_a.pdf")
    assert len(filtered) == 1
    assert filtered[0]["metadata"]["filename"] == "doc_a.pdf"

    assert store.query(embedder.vector_for("rag"), top_k=3, filename="unknown.pdf") == []


def test_validation_errors(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "chroma_val", collection_name="test_val")
    chunk = _make_chunk("sample.pdf", 1, 0, "Sample content.")

    with pytest.raises(ValueError, match="must match"):
        store.add_chunks([chunk], [])

    with pytest.raises(ValueError, match="Empty embedding vector"):
        store.add_chunks([chunk], [[]])

    with pytest.raises(ValueError, match="top_k must be a positive"):
        store.query([1.0, 0.0], top_k=0)
