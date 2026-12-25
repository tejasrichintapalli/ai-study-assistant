"""Persistent ChromaDB vector store for indexed PDF chunks."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol, Sequence

import chromadb

from src.text_chunker import TextChunk

DEFAULT_CHROMA_DIR = Path("data/chroma_db")
DEFAULT_COLLECTION_NAME = "study_assistant_chunks"


class ChunkEmbedder(Protocol):
    """Protocol implemented by embedding providers (e.g. GeminiEmbedder)."""

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> list[list[float]]:
        ...


def _normalize_filename(filename: str) -> str:
    name = Path(filename).name.strip()
    if not name:
        raise ValueError("filename cannot be empty.")
    return name


def _build_chunk_metadata(chunk: TextChunk) -> dict[str, str | int | float | bool]:
    raw = chunk.metadata
    filename = _normalize_filename(str(raw["filename"]))
    page_number = int(raw["page_number"])
    metadata: dict[str, str | int | float | bool] = {
        "filename": filename,
        "page_number": page_number,
        "chunk_id": chunk.chunk_id,
    }
    if "chunk_index" in raw:
        metadata["chunk_index"] = int(raw["chunk_index"])
    if "token_count" in raw:
        metadata["token_count"] = int(raw["token_count"])
    if "extraction_method" in raw:
        metadata["extraction_method"] = str(raw["extraction_method"])
    return metadata


class VectorStore:
    """Wrapper around a persistent ChromaDB collection with duplicate protection."""

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return the total number of stored chunks."""
        return self._collection.count()

    def has_document(self, filename: str) -> bool:
        """Return True if at least one chunk for filename is already indexed."""
        safe_name = _normalize_filename(filename)
        result = self._collection.get(
            where={"filename": safe_name},
            include=[],
            limit=1,
        )
        return bool(result.get("ids"))

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
        skip_existing_files: bool = True,
    ) -> dict[str, int]:
        """Store precomputed chunk embeddings while skipping duplicates."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Number of chunks ({len(chunks)}) must match number of embeddings ({len(embeddings)})."
            )
        if not chunks:
            return {"added": 0, "skipped": 0}

        indexed_files_cache: dict[str, bool] = {}
        ids_to_check = list(dict.fromkeys(chunk.chunk_id for chunk in chunks))
        existing_ids = set(self._collection.get(ids=ids_to_check, include=[]).get("ids", []))

        new_ids: list[str] = []
        new_embeddings: list[list[float]] = []
        new_documents: list[str] = []
        new_metadatas: list[dict[str, str | int | float | bool]] = []
        seen_in_batch: set[str] = set()
        skipped = 0

        for chunk, embedding in zip(chunks, embeddings):
            vector = [float(v) for v in embedding]
            if not vector:
                raise ValueError(f"Empty embedding vector provided for chunk '{chunk.chunk_id}'.")

            filename = _normalize_filename(str(chunk.metadata["filename"]))

            if skip_existing_files:
                if filename not in indexed_files_cache:
                    indexed_files_cache[filename] = self.has_document(filename)
                if indexed_files_cache[filename]:
                    skipped += 1
                    continue

            if chunk.chunk_id in existing_ids or chunk.chunk_id in seen_in_batch:
                skipped += 1
                continue

            seen_in_batch.add(chunk.chunk_id)
            new_ids.append(chunk.chunk_id)
            new_embeddings.append(vector)
            new_documents.append(chunk.text)
            new_metadatas.append(_build_chunk_metadata(chunk))

        if new_ids:
            self._collection.add(
                ids=new_ids,
                embeddings=new_embeddings,
                documents=new_documents,
                metadatas=new_metadatas,
            )

        return {"added": len(new_ids), "skipped": skipped}

    def index_document(
        self,
        filename: str,
        chunks: Sequence[TextChunk],
        embedder: ChunkEmbedder,
    ) -> dict[str, Any]:
        """Embed and index a document's chunks only if it is not already stored.

        Avoids re-embedding duplicate files by checking the vector store before
        invoking the embedding provider.
        """
        safe_name = _normalize_filename(filename)

        if self.has_document(safe_name):
            return {
                "filename": safe_name,
                "status": "skipped",
                "embedded": False,
                "added": 0,
                "skipped": len(chunks),
            }

        if not chunks:
            return {
                "filename": safe_name,
                "status": "empty",
                "embedded": False,
                "added": 0,
                "skipped": 0,
            }

        vectors = embedder.embed_chunks(chunks)
        counts = self.add_chunks(chunks, vectors, skip_existing_files=False)
        return {
            "filename": safe_name,
            "status": "indexed",
            "embedded": True,
            "added": counts["added"],
            "skipped": counts["skipped"],
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary records for all indexed documents, sorted by filename."""
        result = self._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []

        chunk_counts: dict[str, int] = defaultdict(int)
        page_sets: dict[str, set[int]] = defaultdict(set)
        ocr_flags: dict[str, bool] = defaultdict(bool)

        for meta in metadatas:
            if not meta or "filename" not in meta:
                continue
            fname = str(meta["filename"])
            chunk_counts[fname] += 1
            if "page_number" in meta:
                page_sets[fname].add(int(meta["page_number"]))
            if meta.get("extraction_method") == "gemini_ocr":
                ocr_flags[fname] = True

        documents: list[dict[str, Any]] = []
        for fname in sorted(chunk_counts):
            pages = sorted(page_sets[fname])
            documents.append(
                {
                    "filename": fname,
                    "chunk_count": chunk_counts[fname],
                    "page_count": len(pages),
                    "pages": pages,
                    "used_ocr": ocr_flags[fname],
                }
            )
        return documents

    def delete_document(self, filename: str) -> int:
        """Delete all stored chunks belonging to filename and return count deleted."""
        safe_name = _normalize_filename(filename)
        existing = self._collection.get(where={"filename": safe_name}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        return len(ids)

    def reset(self) -> None:
        """Delete all documents and recreate an empty collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        filename: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the top_k most similar chunks for a query embedding."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        total = self.count()
        if total == 0:
            return []

        where_filter: dict[str, str] | None = None
        available = total
        if filename is not None:
            safe_name = _normalize_filename(filename)
            where_filter = {"filename": safe_name}
            matched = self._collection.get(where=where_filter, include=[])
            available = len(matched.get("ids") or [])
            if available == 0:
                return []

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [[float(v) for v in query_embedding]],
            "n_results": min(top_k, available),
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter

        result = self._collection.query(**query_kwargs)
        ids_list = (result.get("ids") or [[]])[0]
        docs_list = (result.get("documents") or [[]])[0]
        metas_list = (result.get("metadatas") or [[]])[0]
        dists_list = (result.get("distances") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for chunk_id, doc, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            distance = float(dist)
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                    "distance": distance,
                    "similarity": 1.0 - distance,
                }
            )
        return matches
