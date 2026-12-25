"""Unit tests for src.language_handler, src.retriever, and src.rag_pipeline.

Uses TEST-ONLY fake embedder and generation client stubs (no live API calls).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import pytest
from google.genai import errors as genai_errors

from src.language_handler import (
    DEFAULT_NOT_FOUND_MESSAGE,
    TELUGU_NOT_FOUND_MESSAGE,
    detect_language,
    get_not_found_message,
    is_not_found_response,
)
from src.rag_pipeline import (
    GenerationError,
    RAGPipeline,
    build_system_instruction,
    parse_cited_pairs,
)
from src.retriever import DEFAULT_SIMILARITY_THRESHOLD, Retriever
from src.text_chunker import TextChunk
from src.vector_store import VectorStore


class _TestOnlyFakeEmbedder:
    """TEST-ONLY 2D embedding stub for deterministic cosine similarity tests."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> list[list[float]]:
        return [self._mapping[c.chunk_id] for c in chunks]

    def embed_query(self, question: str) -> list[float]:
        return self._mapping[question]


class _TestOnlyFakeGenClient:
    """TEST-ONLY stub for client.models.generate_content."""

    def __init__(self, reply_text: str = "", side_effects: list[Exception] | None = None) -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, object]] = []
        self._side_effects = list(side_effects or [])
        self.models = self

    def generate_content(self, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._side_effects:
            raise self._side_effects.pop(0)
        return SimpleNamespace(text=self.reply_text)


def _make_chunk(chunk_id: str, filename: str, page: int, text: str) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        metadata={
            "chunk_id": chunk_id,
            "filename": filename,
            "page_number": page,
            "chunk_index": 0,
            "token_count": len(text.split()),
        },
    )


def test_detect_language_english_telugu_and_mixed() -> None:
    assert detect_language("What is Retrieval-Augmented Generation?") == "en"
    assert detect_language("తెలుగు చంకింగ్ ఎలా పనిచేస్తుంది?") == "te"
    assert detect_language("RAG అంటే ఏమిటి?") == "te"
    assert detect_language("   ") == "en"


def test_is_not_found_response_variants() -> None:
    assert is_not_found_response("not found in your notes") is True
    assert is_not_found_response("  Not Found In Your Notes.  ") is True
    assert is_not_found_response(TELUGU_NOT_FOUND_MESSAGE) is True
    assert is_not_found_response("") is True
    assert is_not_found_response("RAG combines retrieval and generation [notes.pdf, p.1].") is False


def test_retriever_default_threshold_and_override(tmp_path: Path) -> None:
    chunks = [
        _make_chunk("doc_1_0", "doc.pdf", 1, "Chunk aligned with axis X."),
        _make_chunk("doc_2_0", "doc.pdf", 2, "Chunk tilted away from axis X."),
    ]
    embedder = _TestOnlyFakeEmbedder(
        {
            "doc_1_0": [1.0, 0.0],
            "doc_2_0": [0.5, 0.866],  # cosine similarity ~0.50 with [1, 0]
            "q": [1.0, 0.0],
        }
    )
    store = VectorStore(persist_directory=tmp_path / "db_thresh", collection_name="thresh")
    store.index_document("doc.pdf", chunks, embedder)

    retriever = Retriever(vector_store=store, embedder=embedder)
    assert retriever.similarity_threshold == DEFAULT_SIMILARITY_THRESHOLD == 0.60

    result = retriever.retrieve("q")
    assert len(result.all_candidates) == 2
    assert len(result.chunks) == 1
    assert result.chunks[0].chunk_id == "doc_1_0"
    assert result.passed_threshold is True

    # Raise threshold to 0.99? Both [1,0] vs [1,0] is 1.0, so lower to 0.40 to include both.
    relaxed = retriever.retrieve("q", similarity_threshold=0.40)
    assert len(relaxed.chunks) == 2

    # Update threshold via property setter.
    retriever.similarity_threshold = 0.80
    assert retriever.similarity_threshold == 0.80


def test_pipeline_skips_llm_when_no_chunk_passes_threshold(tmp_path: Path) -> None:
    chunk = _make_chunk("notes_1_0", "notes.pdf", 1, "RAG study material.")
    embedder = _TestOnlyFakeEmbedder(
        {
            "notes_1_0": [1.0, 0.0],
            "unrelated": [0.0, 1.0],  # cosine similarity ~0.0 < 0.60
        }
    )
    store = VectorStore(persist_directory=tmp_path / "db_skip", collection_name="skip")
    store.index_document("notes.pdf", [chunk], embedder)

    retriever = Retriever(vector_store=store, embedder=embedder, similarity_threshold=0.60)
    fake_gen = _TestOnlyFakeGenClient(reply_text="Should never be called.")
    pipeline = RAGPipeline(retriever=retriever, client=fake_gen)

    resp = pipeline.answer("unrelated")

    assert resp.answer == DEFAULT_NOT_FOUND_MESSAGE
    assert resp.used_llm is False
    assert resp.not_found is True
    assert resp.sources == []
    assert resp.model is None
    assert resp.retrieved_chunks == []
    assert len(resp.all_candidates) == 1
    assert fake_gen.calls == []


def test_pipeline_returns_grounded_answer_with_citations(tmp_path: Path) -> None:
    chunk = _make_chunk("notes_3_0", "notes.pdf", 3, "Telugu uses NFC normalization.")
    embedder = _TestOnlyFakeEmbedder(
        {
            "notes_3_0": [1.0, 0.0],
            "How is Telugu normalized?": [0.95, 0.1],
        }
    )
    store = VectorStore(persist_directory=tmp_path / "db_ok", collection_name="grounded_ok")
    store.index_document("notes.pdf", [chunk], embedder)

    retriever = Retriever(vector_store=store, embedder=embedder, similarity_threshold=0.60)
    fake_gen = _TestOnlyFakeGenClient(reply_text="Telugu uses NFC normalization [notes.pdf, p.3].")
    pipeline = RAGPipeline(retriever=retriever, model="test-model", client=fake_gen)

    resp = pipeline.answer("How is Telugu normalized?")

    assert resp.used_llm is True
    assert resp.not_found is False
    assert resp.language == "en"
    assert resp.model == "test-model"
    assert "NFC normalization" in resp.answer
    assert len(resp.sources) == 1
    assert resp.sources[0].page_number == 3

    sys_inst = fake_gen.calls[0]["config"].system_instruction
    assert "not found in your notes" in sys_inst
    assert "ONLY" in sys_inst


def test_pipeline_handles_llm_not_found_on_related_unanswered_question(tmp_path: Path) -> None:
    chunk = _make_chunk("notes_2_0", "notes.pdf", 2, "ChromaDB is a local vector store.")
    embedder = _TestOnlyFakeEmbedder(
        {
            "notes_2_0": [1.0, 0.0],
            "What port does ChromaDB server use by default?": [0.90, 0.15],
        }
    )
    store = VectorStore(persist_directory=tmp_path / "db_unans", collection_name="unans")
    store.index_document("notes.pdf", [chunk], embedder)

    retriever = Retriever(vector_store=store, embedder=embedder, similarity_threshold=0.60)
    fake_gen = _TestOnlyFakeGenClient(reply_text="not found in your notes")
    pipeline = RAGPipeline(retriever=retriever, model="test-model", client=fake_gen)

    resp = pipeline.answer("What port does ChromaDB server use by default?")

    assert resp.used_llm is True
    assert resp.not_found is True
    assert resp.answer == "not found in your notes"
    assert resp.sources == []


def test_pipeline_retries_rate_limit_and_stops_on_bad_request(tmp_path: Path) -> None:
    chunk = _make_chunk("notes_1_0", "notes.pdf", 1, "RAG notes.")
    embedder = _TestOnlyFakeEmbedder({"notes_1_0": [1.0, 0.0], "q": [1.0, 0.0]})
    store = VectorStore(persist_directory=tmp_path / "db_retry", collection_name="retry")
    store.index_document("notes.pdf", [chunk], embedder)
    retriever = Retriever(vector_store=store, embedder=embedder)

    rate_limit = genai_errors.APIError(
        code=429,
        response_json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "Rate limit"}},
    )
    sleeps: list[float] = []
    gen_ok = _TestOnlyFakeGenClient(reply_text="Grounded answer.", side_effects=[rate_limit])
    pipeline = RAGPipeline(retriever=retriever, client=gen_ok, max_retries=2, sleep_fn=sleeps.append)

    resp = pipeline.answer("q")
    assert resp.answer == "Grounded answer."
    assert len(gen_ok.calls) == 2
    assert len(sleeps) == 1

    bad_req = genai_errors.APIError(
        code=400,
        response_json={"error": {"status": "INVALID_ARGUMENT", "message": "Bad request"}},
    )
    gen_bad = _TestOnlyFakeGenClient(side_effects=[bad_req])
    sleeps_bad: list[float] = []
    pipeline_bad = RAGPipeline(
        retriever=retriever,
        client=gen_bad,
        max_retries=2,
        sleep_fn=sleeps_bad.append,
    )
    with pytest.raises(GenerationError):
        pipeline_bad.answer("q")
    assert len(gen_bad.calls) == 1
    assert sleeps_bad == []


def test_system_instruction_requests_telugu_for_telugu_queries() -> None:
    inst = build_system_instruction("te")
    assert "Telugu" in inst
    assert TELUGU_NOT_FOUND_MESSAGE in inst
    assert "different item" in inst


def test_telugu_question_returns_telugu_refusal_below_threshold(tmp_path: Path) -> None:
    chunk = _make_chunk("notes_1_0", "notes.pdf", 1, "RAG study material.")
    embedder = _TestOnlyFakeEmbedder(
        {
            "notes_1_0": [1.0, 0.0],
            "ఫ్రాన్స్ రాజధాని ఏది?": [0.0, 1.0],
        }
    )
    store = VectorStore(persist_directory=tmp_path / "db_te_skip", collection_name="te_skip")
    store.index_document("notes.pdf", [chunk], embedder)
    fake_gen = _TestOnlyFakeGenClient(reply_text="Should never be called.")
    pipeline = RAGPipeline(
        retriever=Retriever(store, embedder, similarity_threshold=0.60),
        client=fake_gen,
    )

    resp = pipeline.answer("ఫ్రాన్స్ రాజధాని ఏది?")
    assert resp.language == "te"
    assert resp.answer == TELUGU_NOT_FOUND_MESSAGE == get_not_found_message("te")
    assert resp.used_llm is False
    assert resp.not_found is True
    assert fake_gen.calls == []


def test_pipeline_separates_cited_and_other_retrieved_sources(tmp_path: Path) -> None:
    chunks = [
        _make_chunk("doc_1_0", "doc.pdf", 1, "Page one background."),
        _make_chunk("doc_2_0", "doc.pdf", 2, "Page two exact answer."),
        _make_chunk("doc_3_0", "doc.pdf", 3, "Page three extra context."),
    ]
    embedder = _TestOnlyFakeEmbedder(
        {
            "doc_1_0": [0.85, 0.52],
            "doc_2_0": [1.0, 0.0],
            "doc_3_0": [0.90, 0.43],
            "Exact question?": [1.0, 0.0],
        }
    )
    store = VectorStore(persist_directory=tmp_path / "db_cite_split", collection_name="cite_split")
    store.index_document("doc.pdf", chunks, embedder)
    fake_gen = _TestOnlyFakeGenClient(
        reply_text="Here is the exact fact [doc.pdf, p. 2]."
    )
    pipeline = RAGPipeline(
        retriever=Retriever(store, embedder, similarity_threshold=0.60),
        model="test-model",
        client=fake_gen,
    )

    resp = pipeline.answer("Exact question?")
    assert [c.page_number for c in resp.cited_chunks] == [2]
    assert sorted(c.page_number for c in resp.other_chunks) == [1, 3]
    assert len(resp.sources) == 3

    assert parse_cited_pairs("See [doc.pdf, p. 2] and [doc.pdf, pp. 1, 3].", ["doc.pdf"]) == {
        ("doc.pdf", 1),
        ("doc.pdf", 2),
        ("doc.pdf", 3),
    }


def test_validation_errors(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "db_val", collection_name="val")
    embedder = _TestOnlyFakeEmbedder({})

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        Retriever(store, embedder, similarity_threshold=1.5)

    retriever = Retriever(store, embedder)
    with pytest.raises(ValueError, match="cannot be empty"):
        retriever.retrieve("   ")
