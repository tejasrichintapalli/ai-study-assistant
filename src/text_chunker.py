"""Token-aware, Unicode- and Telugu-safe text chunking for RAG pipelines."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import tiktoken

from src.pdf_processor import PDFPage

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_ENCODING = "cl100k_base"

# Telugu virama (halant) and Indic/Unicode joiner codepoints used to keep syllables intact.
_TELUGU_VIRAMA = "\u0c4d"
_JOINERS = {"\u200c", "\u200d"}  # ZWNJ, ZWJ

# Split while retaining delimiters so spacing and punctuation remain intact.
_PARAGRAPH_SPLIT_RE = re.compile(r"(\n{2,})")
_LINE_SPLIT_RE = re.compile(r"(\n)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥;])\s+")
_WORD_SPLIT_RE = re.compile(r"(\s+)")


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of text with deterministic ID and source metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str = DEFAULT_ENCODING) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING) -> int:
    """Return the exact token count of text using tiktoken."""
    if not text:
        return 0
    return len(_get_encoding(encoding_name).encode(text, disallowed_special=()))


def make_chunk_id(filename: str, page_number: int, chunk_index: int) -> str:
    """Create a deterministic, ASCII-safe chunk ID (filename_page_chunkindex)."""
    if page_number < 1:
        raise ValueError("page_number must be >= 1.")
    if chunk_index < 0:
        raise ValueError("chunk_index must be >= 0.")

    raw_stem = Path(filename).stem
    ascii_stem = re.sub(r"[^a-zA-Z0-9]+", "_", raw_stem).strip("_").lower()

    is_pure_ascii_alnum = raw_stem.isascii() and bool(ascii_stem)
    if is_pure_ascii_alnum:
        safe_stem = ascii_stem
    else:
        digest = hashlib.sha1(raw_stem.encode("utf-8")).hexdigest()[:8]
        safe_stem = f"{ascii_stem}_{digest}" if ascii_stem else f"doc_{digest}"

    return f"{safe_stem}_{page_number}_{chunk_index}"


def split_grapheme_clusters(text: str) -> list[str]:
    """Split text into Unicode/Telugu-safe grapheme clusters.

    Keeps base consonants attached to combining marks (matras, anusvara, visarga),
    virama/halant conjuncts (e.g. 'క్' + 'ష'), and ZWNJ/ZWJ joiners so Telugu
    aksharalu are never broken apart during fallback splitting.
    """
    if not text:
        return []

    clusters: list[str] = []
    current = text[0]

    for ch in text[1:]:
        category = unicodedata.category(ch)
        prev_char = current[-1]

        should_attach = (
            category in ("Mn", "Mc", "Me")
            or ch in _JOINERS
            or prev_char in _JOINERS
            or prev_char == _TELUGU_VIRAMA
        )

        if should_attach:
            current += ch
        else:
            clusters.append(current)
            current = ch

    clusters.append(current)
    return clusters


def _split_oversized_unit(unit: str, max_tokens: int, encoding_name: str) -> list[str]:
    """Recursively split a segment that exceeds max_tokens on safe boundaries."""
    if count_tokens(unit, encoding_name) <= max_tokens:
        return [unit]

    # Try progressively finer natural boundaries before grapheme-cluster fallback.
    for pattern in (_PARAGRAPH_SPLIT_RE, _LINE_SPLIT_RE):
        parts = [p for p in pattern.split(unit) if p]
        if len(parts) > 1:
            result: list[str] = []
            for part in parts:
                result.extend(_split_oversized_unit(part, max_tokens, encoding_name))
            return result

    sentence_parts = [p for p in _SENTENCE_SPLIT_RE.split(unit) if p]
    if len(sentence_parts) > 1:
        result = []
        for idx, part in enumerate(sentence_parts):
            piece = part if idx == 0 else " " + part
            result.extend(_split_oversized_unit(piece, max_tokens, encoding_name))
        return result

    word_parts = [p for p in _WORD_SPLIT_RE.split(unit) if p]
    if len(word_parts) > 1:
        result = []
        for part in word_parts:
            result.extend(_split_oversized_unit(part, max_tokens, encoding_name))
        return result

    # Final fallback: group intact Telugu/Unicode grapheme clusters up to max_tokens.
    clusters = split_grapheme_clusters(unit)
    grouped: list[str] = []
    buffer = ""
    buffer_tokens = 0

    for cluster in clusters:
        cluster_tokens = count_tokens(cluster, encoding_name)
        if buffer and buffer_tokens + cluster_tokens > max_tokens:
            # Verify actual merged token count before flushing.
            if count_tokens(buffer + cluster, encoding_name) > max_tokens:
                grouped.append(buffer)
                buffer = cluster
                buffer_tokens = cluster_tokens
                continue
        buffer += cluster
        buffer_tokens += cluster_tokens

    if buffer:
        grouped.append(buffer)

    return grouped


def _tokenize_to_atomic_units(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str,
) -> list[tuple[str, int]]:
    """Convert text into safe atomic (segment, token_count) pairs.

    Splits on paragraph, line, and sentence boundaries whenever a unit exceeds
    chunk_overlap (or chunk_size) so both chunking and overlap stay accurate.
    """
    raw_units: list[str] = []
    paragraphs = _PARAGRAPH_SPLIT_RE.split(text)
    target_granularity = min(chunk_size, max(chunk_overlap, 16)) if chunk_overlap > 0 else chunk_size

    for para in paragraphs:
        if not para:
            continue
        if count_tokens(para, encoding_name) <= target_granularity:
            raw_units.append(para)
            continue

        raw_units.extend(_split_oversized_unit(para, target_granularity, encoding_name))

    return [(unit, count_tokens(unit, encoding_name)) for unit in raw_units]


def chunk_text(
    text: str,
    filename: str,
    page_number: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[TextChunk]:
    """Split text into overlapping token-bounded chunks without breaking Unicode/Telugu.

    Overlap is computed backwards over whole atomic segments (paragraphs, sentences,
    words, or intact Telugu grapheme clusters), so chunks never contain broken UTF-8
    bytes or orphaned combining marks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
    if page_number < 1:
        raise ValueError("page_number must be >= 1.")

    normalized = unicodedata.normalize("NFC", text).strip()
    if not normalized:
        return []

    units = _tokenize_to_atomic_units(
        normalized,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        encoding_name=encoding_name,
    )
    chunks: list[TextChunk] = []

    start_idx = 0
    chunk_index = 0
    total_units = len(units)

    while start_idx < total_units:
        # Skip leading whitespace-only segments for clean chunk starts.
        while start_idx < total_units and not units[start_idx][0].strip():
            start_idx += 1
        if start_idx >= total_units:
            break

        end_idx = start_idx
        current_text = ""
        approx_tokens = 0

        while end_idx < total_units:
            seg_text, seg_tokens = units[end_idx]
            if end_idx == start_idx:
                current_text = seg_text
                approx_tokens = seg_tokens
                end_idx += 1
                continue

            candidate_approx = approx_tokens + seg_tokens
            if candidate_approx > chunk_size:
                # Re-check with exact BPE count since merged tokens can shrink slightly.
                candidate_text = current_text + seg_text
                exact_tokens = count_tokens(candidate_text, encoding_name)
                if exact_tokens > chunk_size:
                    break
                current_text = candidate_text
                approx_tokens = exact_tokens
            else:
                current_text += seg_text
                approx_tokens = candidate_approx
            end_idx += 1

        chunk_body = current_text.strip()
        if chunk_body:
            # Verify final token count is accurate after trimming outer whitespace.
            actual_token_count = count_tokens(chunk_body, encoding_name)
            cid = make_chunk_id(filename, page_number, chunk_index)
            chunks.append(
                TextChunk(
                    chunk_id=cid,
                    text=chunk_body,
                    metadata={
                        "chunk_id": cid,
                        "filename": Path(filename).name,
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "token_count": actual_token_count,
                    },
                )
            )
            chunk_index += 1

        if end_idx >= total_units:
            break

        if chunk_overlap == 0:
            start_idx = end_idx
            continue

        # Walk backwards across intact units to build the target overlap.
        overlap_tokens = 0
        next_start = end_idx
        while next_start > start_idx + 1:
            candidate_idx = next_start - 1
            seg_text, seg_tokens = units[candidate_idx]
            if overlap_tokens + seg_tokens > chunk_overlap and overlap_tokens > 0:
                break
            overlap_tokens += seg_tokens
            next_start = candidate_idx
            if overlap_tokens >= chunk_overlap:
                break

        # Guarantee forward progress even if a single unit is very large.
        start_idx = max(next_start, start_idx + 1)

    return chunks


def chunk_pages(
    pages: Sequence[PDFPage],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[TextChunk]:
    """Chunk a sequence of extracted PDFPage objects, preserving page metadata."""
    all_chunks: list[TextChunk] = []
    for page in pages:
        if not page.text or not page.text.strip():
            continue
        page_chunks = chunk_text(
            text=page.text,
            filename=page.filename,
            page_number=page.page_number,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        )
        extraction_method = getattr(page, "extraction_method", "pymupdf")
        for chunk in page_chunks:
            chunk.metadata["extraction_method"] = extraction_method
        all_chunks.extend(page_chunks)
    return all_chunks
