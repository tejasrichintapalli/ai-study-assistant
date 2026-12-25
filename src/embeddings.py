"""Gemini embeddings client using the official google-genai SDK."""

from __future__ import annotations

import os
import random
import time
from typing import Callable, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.text_chunker import TextChunk

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_RETRIES = 4
DEFAULT_INITIAL_BACKOFF_SECONDS = 1.0
DEFAULT_MAX_BACKOFF_SECONDS = 30.0

TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY = "RETRIEVAL_QUERY"

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "replace_with_your_api_key",
}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRYABLE_STATUS_NAMES = {
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
}


class EmbeddingError(Exception):
    """Base exception for embedding generation failures."""


class MissingAPIKeyError(EmbeddingError, ValueError):
    """Raised when GEMINI_API_KEY is missing or still set to a placeholder."""


def get_gemini_api_key(api_key: str | None = None) -> str:
    """Resolve GEMINI_API_KEY from an argument, environment, or .env file."""
    load_dotenv(override=False)
    resolved = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()

    if resolved.lower() in _PLACEHOLDER_KEYS:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is missing or still set to a placeholder. "
            "Please add your real API key to the .env file "
            "(GEMINI_API_KEY=your_actual_key) or set the GEMINI_API_KEY "
            "environment variable."
        )
    return resolved


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for rate-limit, transient server, and connection errors."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in _RETRYABLE_STATUS_CODES:
            return True
        status = str(getattr(exc, "status", "") or "").upper()
        if status in _RETRYABLE_STATUS_NAMES:
            return True
        return False

    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True

    # Handle httpx/urllib3 transport errors without requiring a hard import.
    exc_module = type(exc).__module__
    exc_name = type(exc).__name__
    if exc_module.startswith("httpx") and exc_name in {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "NetworkError",
        "TimeoutException",
        "TransportError",
    }:
        return True

    return False


class GeminiEmbedder:
    """Generates document and query embeddings with batching, retries, and backoff."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        initial_backoff: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
        max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
        output_dimensionality: int | None = None,
        client: genai.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if initial_backoff <= 0 or max_backoff < initial_backoff:
            raise ValueError("Invalid backoff configuration.")
        if output_dimensionality is not None and output_dimensionality <= 0:
            raise ValueError("output_dimensionality must be a positive integer.")

        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.output_dimensionality = output_dimensionality
        self._sleep_fn = sleep_fn

        if client is not None:
            self._client = client
        else:
            resolved_key = get_gemini_api_key(api_key)
            self._client = genai.Client(api_key=resolved_key)

    def _compute_backoff(self, attempt: int) -> float:
        base_delay = min(self.max_backoff, self.initial_backoff * (2 ** attempt))
        # Apply gentle jitter to avoid synchronized retries.
        return base_delay * (0.5 + 0.5 * random.random())

    def _embed_batch_with_retry(
        self,
        batch: Sequence[str],
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        config_kwargs: dict[str, object] = {"task_type": task_type}
        if self.output_dimensionality is not None:
            config_kwargs["output_dimensionality"] = self.output_dimensionality
        if title and len(batch) == 1:
            config_kwargs["title"] = title

        config = types.EmbedContentConfig(**config_kwargs)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=list(batch),
                    config=config,
                )
                embeddings_obj = getattr(response, "embeddings", None)
                if not embeddings_obj or len(embeddings_obj) != len(batch):
                    got = 0 if not embeddings_obj else len(embeddings_obj)
                    raise EmbeddingError(
                        f"Expected {len(batch)} embedding(s) from '{self.model}', got {got}."
                    )

                vectors: list[list[float]] = []
                for emb in embeddings_obj:
                    values = list(emb.values) if getattr(emb, "values", None) is not None else []
                    if not values:
                        raise EmbeddingError(
                            f"Model '{self.model}' returned an empty embedding vector."
                        )
                    vectors.append([float(v) for v in values])
                return vectors

            except EmbeddingError:
                raise
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_error(exc) or attempt >= self.max_retries:
                    raise EmbeddingError(
                        f"Failed to generate embeddings with '{self.model}' "
                        f"(attempt {attempt + 1}/{self.max_retries + 1}): {exc}"
                    ) from exc

                delay = self._compute_backoff(attempt)
                self._sleep_fn(delay)

        raise EmbeddingError(
            f"Failed to generate embeddings after {self.max_retries + 1} attempts: {last_exc}"
        )

    def embed_texts(
        self,
        texts: Sequence[str],
        task_type: str = TASK_TYPE_DOCUMENT,
        title: str | None = None,
    ) -> list[list[float]]:
        """Embed a sequence of texts in batches using the specified task type."""
        if not texts:
            return []

        cleaned_texts = [t.strip() for t in texts]
        if any(not t for t in cleaned_texts):
            raise ValueError("Cannot embed empty or whitespace-only text.")

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[start : start + self.batch_size]
            batch_title = title if len(batch) == 1 else None
            vectors = self._embed_batch_with_retry(
                batch=batch,
                task_type=task_type,
                title=batch_title,
            )
            all_vectors.extend(vectors)
        return all_vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document texts with task_type=RETRIEVAL_DOCUMENT."""
        return self.embed_texts(texts, task_type=TASK_TYPE_DOCUMENT)

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> list[list[float]]:
        """Embed TextChunk objects in batches with task_type=RETRIEVAL_DOCUMENT."""
        if not chunks:
            return []
        return self.embed_documents([chunk.text for chunk in chunks])

    def embed_query(self, question: str) -> list[float]:
        """Embed a user question with task_type=RETRIEVAL_QUERY."""
        if not question or not question.strip():
            raise ValueError("Question text cannot be empty.")
        return self.embed_texts([question.strip()], task_type=TASK_TYPE_QUERY)[0]
