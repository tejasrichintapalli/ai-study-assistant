"""Semantic retriever with configurable cosine similarity threshold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from src.vector_store import VectorStore

DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = 0.60


class QueryEmbedder(Protocol):
    """Protocol implemented by query embedding providers (e.g. GeminiEmbedder)."""

    def embed_query(self, question: str) -> list[float]:
        ...


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved chunk with normalized source fields and similarity score."""

    chunk_id: str
    text: str
    filename: str
    page_number: int
    similarity: float
    distance: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RetrievalResult:
    """Output of a retrieval call, including both filtered and raw candidates."""

    query: str
    chunks: list[RetrievedChunk]
    all_candidates: list[RetrievedChunk]
    threshold: float
    best_similarity: float | None

    @property
    def passed_threshold(self) -> bool:
        return bool(self.chunks)


def _validate_threshold(threshold: float) -> float:
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"similarity_threshold must be between 0.0 and 1.0, got {threshold}.")
    return value


class Retriever:
    """Retrieves relevant chunks from VectorStore using a similarity threshold."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: QueryEmbedder,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self._similarity_threshold = _validate_threshold(similarity_threshold)

    @property
    def similarity_threshold(self) -> float:
        return self._similarity_threshold

    @similarity_threshold.setter
    def similarity_threshold(self, value: float) -> None:
        self._similarity_threshold = _validate_threshold(value)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filename: str | None = None,
    ) -> RetrievalResult:
        """Embed query, fetch top_k matches, and keep only those >= threshold."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query text cannot be empty.")

        effective_top_k = self.top_k if top_k is None else top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        effective_threshold = (
            self._similarity_threshold
            if similarity_threshold is None
            else _validate_threshold(similarity_threshold)
        )

        if self.vector_store.count() == 0:
            return RetrievalResult(
                query=cleaned_query,
                chunks=[],
                all_candidates=[],
                threshold=effective_threshold,
                best_similarity=None,
            )

        query_vec = self.embedder.embed_query(cleaned_query)
        raw_matches = self.vector_store.query(
            query_embedding=query_vec,
            top_k=effective_top_k,
            filename=filename,
        )

        candidates: list[RetrievedChunk] = []
        for match in raw_matches:
            meta = dict(match.get("metadata") or {})
            candidates.append(
                RetrievedChunk(
                    chunk_id=str(match["chunk_id"]),
                    text=str(match["text"]),
                    filename=str(meta.get("filename", "unknown")),
                    page_number=int(meta.get("page_number", 0)),
                    similarity=float(match["similarity"]),
                    distance=float(match["distance"]),
                    metadata=meta,
                )
            )

        candidates.sort(key=lambda item: item.similarity, reverse=True)
        filtered = [c for c in candidates if c.similarity >= effective_threshold]
        best_similarity = candidates[0].similarity if candidates else None

        return RetrievalResult(
            query=cleaned_query,
            chunks=filtered,
            all_candidates=candidates,
            threshold=effective_threshold,
            best_similarity=best_similarity,
        )
