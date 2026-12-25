"""Unit tests for src.embeddings (key validation, batching, task types, retries).

Uses TEST-ONLY mock client stubs; does not make live Gemini API requests.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from src.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    EmbeddingError,
    GeminiEmbedder,
    MissingAPIKeyError,
    get_gemini_api_key,
)
from src.text_chunker import TextChunk


class _FakeModelsAPI:
    """TEST-ONLY stub for client.models.embed_content."""

    def __init__(self, side_effects: list[Exception] | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._side_effects = list(side_effects or [])

    def embed_content(self, model: str, contents: list[str], config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._side_effects:
            err = self._side_effects.pop(0)
            raise err
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(i + 1), 0.5]) for i in range(len(contents))]
        )


def _make_fake_client(side_effects: list[Exception] | None = None) -> SimpleNamespace:
    return SimpleNamespace(models=_FakeModelsAPI(side_effects=side_effects))


def test_missing_or_placeholder_api_key_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.embeddings.load_dotenv", lambda override=False: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY is missing"):
        get_gemini_api_key()

    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    with pytest.raises(MissingAPIKeyError, match="placeholder"):
        get_gemini_api_key()


def test_embed_chunks_batches_with_document_task_type() -> None:
    client = _make_fake_client()
    embedder = GeminiEmbedder(client=client, batch_size=2)
    chunks = [
        TextChunk(
            chunk_id=f"doc_1_{i}",
            text=f"Study chunk number {i}",
            metadata={"filename": "doc.pdf", "page_number": 1, "chunk_id": f"doc_1_{i}"},
        )
        for i in range(5)
    ]

    vectors = embedder.embed_chunks(chunks)

    assert len(vectors) == 5
    assert len(client.models.calls) == 3  # batches of 2, 2, 1
    for call in client.models.calls:
        assert call["model"] == DEFAULT_EMBEDDING_MODEL
        assert call["config"].task_type == TASK_TYPE_DOCUMENT


def test_embed_query_uses_retrieval_query_task_type() -> None:
    client = _make_fake_client()
    embedder = GeminiEmbedder(client=client)

    vector = embedder.embed_query("What is Retrieval-Augmented Generation?")

    assert len(vector) == 2
    assert len(client.models.calls) == 1
    call = client.models.calls[0]
    assert call["config"].task_type == TASK_TYPE_QUERY


def test_retries_with_backoff_on_rate_limit_and_connection_errors() -> None:
    rate_limit = genai_errors.APIError(
        code=429,
        response_json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}},
    )
    conn_err = ConnectionError("Temporary network drop")
    client = _make_fake_client(side_effects=[rate_limit, conn_err])
    sleeps: list[float] = []

    embedder = GeminiEmbedder(
        client=client,
        max_retries=3,
        initial_backoff=1.0,
        max_backoff=10.0,
        sleep_fn=sleeps.append,
    )

    vector = embedder.embed_query("Explain cosine similarity.")

    assert len(vector) == 2
    assert len(client.models.calls) == 3  # 2 failures + 1 success
    assert len(sleeps) == 2
    assert all(delay > 0 for delay in sleeps)


def test_does_not_retry_non_retryable_client_error() -> None:
    bad_request = genai_errors.APIError(
        code=400,
        response_json={"error": {"status": "INVALID_ARGUMENT", "message": "Bad input"}},
    )
    client = _make_fake_client(side_effects=[bad_request])
    sleeps: list[float] = []

    embedder = GeminiEmbedder(client=client, max_retries=3, sleep_fn=sleeps.append)

    with pytest.raises(EmbeddingError, match="Failed to generate embeddings"):
        embedder.embed_query("Test query")

    assert len(client.models.calls) == 1
    assert sleeps == []
