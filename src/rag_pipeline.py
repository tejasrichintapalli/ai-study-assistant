"""Grounded RAG pipeline with threshold gating and Gemini generation."""

from __future__ import annotations

import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.embeddings import _is_retryable_error, get_gemini_api_key
from src.language_handler import (
    DEFAULT_NOT_FOUND_MESSAGE,
    detect_language,
    get_not_found_message,
    is_not_found_response,
    language_display_name,
)
from src.retriever import RetrievalResult, RetrievedChunk, Retriever

DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_RETRIES = 3
DEFAULT_INITIAL_BACKOFF_SECONDS = 1.0
DEFAULT_MAX_BACKOFF_SECONDS = 20.0

# Matches inline bracketed citations like [doc.pdf, p.3], [doc.pdf, p. 2], [doc.pdf, pp. 1, 3].
_INLINE_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_PAGE_NUM_RE = re.compile(r"\bpp?\.\s*(\d+(?:\s*(?:,|&|and|-)\s*\d+)*)", re.IGNORECASE)


class GenerationError(Exception):
    """Raised when Gemini fails to generate a grounded answer."""


@dataclass(frozen=True)
class SourceCitation:
    """Source citation pointing back to a retrieved PDF page/chunk."""

    chunk_id: str
    filename: str
    page_number: int
    similarity: float
    extraction_method: str = "pymupdf"


@dataclass(frozen=True)
class RAGResponse:
    """Complete result returned by the RAG pipeline for a user question."""

    query: str
    answer: str
    language: str
    sources: list[SourceCitation]
    retrieved_chunks: list[RetrievedChunk]
    all_candidates: list[RetrievedChunk]
    used_llm: bool
    not_found: bool
    similarity_threshold: float
    best_similarity: float | None
    model: str | None
    cited_sources: list[SourceCitation] = field(default_factory=list)
    other_sources: list[SourceCitation] = field(default_factory=list)
    cited_chunks: list[RetrievedChunk] = field(default_factory=list)
    other_chunks: list[RetrievedChunk] = field(default_factory=list)
    ocr_used: bool = False


def build_system_instruction(
    language_code: str,
    not_found_message: str | None = None,
) -> str:
    """Create a strict grounding system instruction for the generation model."""
    target_language = language_display_name(language_code)
    refusal = (
        not_found_message.strip()
        if not_found_message and not_found_message.strip()
        else get_not_found_message(language_code)
    )
    return (
        "You are a strict AI Study Assistant. Answer the student's question using ONLY "
        "the provided study note excerpts.\n"
        "Rules:\n"
        "1. Rely strictly on facts explicitly stated in the provided excerpts. "
        "Do NOT use outside knowledge, assumptions, or extrapolations.\n"
        "2. Do NOT transfer or assign a date, century, number, author, or property from "
        "one item to a different item mentioned nearby in the same paragraph. "
        "If the question asks for a specific detail (such as a date or century) about "
        "item A, and the excerpts only state that detail for item B, explicitly state "
        "that the notes do not give that detail for item A (you may mention what the "
        "excerpts separately state for item B, keeping the two facts clearly distinct).\n"
        "3. If the provided excerpts do NOT directly contain the answer—even if they "
        f"discuss a related topic—reply with EXACTLY: {refusal}\n"
        "   Do not add any extra words, explanations, apologies, or citations when "
        "returning that message.\n"
        f"4. If the answer IS clearly stated in the excerpts, respond clearly and concisely "
        f"in {target_language} (preserving technical terms when helpful) and cite the "
        "supporting source(s) inline as [filename, p.X]. Place each unique [filename, p.X] "
        "citation at most ONCE per sentence (at the end of the sentence or clause it supports); "
        "never repeat the same citation multiple times inside the same sentence."
    )


def _normalize_citation_key(content: str) -> str:
    """Normalize an inline citation body for duplicate detection within a sentence."""
    collapsed = re.sub(r"\s+", " ", content.strip().lower())
    match = re.match(r"^(.*?),\s*pp?\.\s*(\d+(?:\s*(?:,|&|and|-)\s*\d+)*)$", collapsed)
    if match:
        fname = match.group(1).strip()
        pages = ",".join(re.findall(r"\d+", match.group(2)))
        return f"{fname}|p:{pages}"
    return collapsed


def _deduplicate_single_sentence(sentence: str) -> str:
    """Keep only the last occurrence of each identical inline citation in a sentence."""
    matches = list(_INLINE_BRACKET_RE.finditer(sentence))
    if len(matches) <= 1:
        return sentence

    # Mark earlier duplicate bracketed citations (keep the rightmost occurrence in the sentence).
    seen_keys: set[str] = set()
    remove_spans: list[tuple[int, int]] = []
    for match in reversed(matches):
        content = match.group(1)
        if not _PAGE_NUM_RE.search(content):
            continue
        key = _normalize_citation_key(content)
        if key in seen_keys:
            remove_spans.append((match.start(), match.end()))
        else:
            seen_keys.add(key)

    if not remove_spans:
        return sentence

    result = sentence
    for start, end in remove_spans:
        # Also trim a single leading space before the dropped citation if present.
        trim_start = start - 1 if (start > 0 and result[start - 1] == " ") else start
        result = result[:trim_start] + result[end:]

    # Clean up any leftover spacing glitches before punctuation or double spaces.
    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"\s+([,.;:!?।॥])", r"\1", result)
    return result


def deduplicate_sentence_citations(answer: str) -> str:
    """Remove repeated identical inline citations within the same sentence.

    Preserves distinct citations inside the same sentence and preserves identical
    citations that appear in separate sentences. Safely ignores dots inside
    bracketed citations (e.g. '.pdf', 'p.1') and decimal numbers (e.g. '8.2').
    """
    if not answer or "[" not in answer:
        return answer

    lines_out: list[str] = []
    for line in answer.split("\n"):
        if "[" not in line:
            lines_out.append(line)
            continue

        # Split line into sentence segments without breaking inside [...] or numbers/abbrevs.
        segments: list[str] = []
        buf_start = 0
        bracket_depth = 0
        length = len(line)
        i = 0
        while i < length:
            ch = line[i]
            if ch == "[":
                bracket_depth += 1
            elif ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
            elif bracket_depth == 0 and ch in ".!?।॥":
                prev_char = line[i - 1] if i > 0 else ""
                next_char = line[i + 1] if i + 1 < length else ""
                is_decimal = ch == "." and prev_char.isdigit() and next_char.isdigit()
                prefix_lower = line[max(0, i - 4) : i + 1].lower()
                is_abbrev = ch == "." and (
                    prefix_lower.endswith((" p.", " pp.", "e.g.", "i.e.", "vs.", "mr.", "ms.", "dr."))
                )
                is_sentence_end = (
                    not is_decimal
                    and not is_abbrev
                    and (i + 1 == length or next_char.isspace())
                )
                if is_sentence_end:
                    end_pos = i + 1
                    while end_pos < length and line[end_pos].isspace():
                        end_pos += 1
                    segments.append(line[buf_start:end_pos])
                    buf_start = end_pos
                    i = end_pos
                    continue
            i += 1
        if buf_start < length:
            segments.append(line[buf_start:])

        cleaned_segments = [_deduplicate_single_sentence(seg) for seg in segments]
        lines_out.append("".join(cleaned_segments))

    return "\n".join(lines_out)


def parse_cited_pairs(
    answer: str,
    known_filenames: Sequence[str],
) -> set[tuple[str, int]]:
    """Extract (filename, page_number) pairs referenced inline inside [..] citations."""
    cited: set[tuple[str, int]] = set()
    if not answer or not known_filenames:
        return cited

    lower_map = {name.lower(): name for name in known_filenames}
    for bracket_match in _INLINE_BRACKET_RE.finditer(answer):
        content = bracket_match.group(1)
        content_lower = content.lower()
        matched_files = [orig for low, orig in lower_map.items() if low in content_lower]
        if not matched_files:
            continue

        for page_match in _PAGE_NUM_RE.finditer(content):
            pages_str = page_match.group(1)
            for num_str in re.findall(r"\d+", pages_str):
                page_num = int(num_str)
                for fname in matched_files:
                    cited.add((fname, page_num))
    return cited


def split_cited_and_other_chunks(
    answer: str,
    chunks: Sequence[RetrievedChunk],
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    """Separate retrieved chunks into inline-cited vs. other retrieved passages."""
    if not chunks:
        return [], []

    known_files = sorted({c.filename for c in chunks})
    cited_pairs = parse_cited_pairs(answer, known_files)

    cited_chunks: list[RetrievedChunk] = []
    other_chunks: list[RetrievedChunk] = []
    for chunk in chunks:
        if (chunk.filename, chunk.page_number) in cited_pairs:
            cited_chunks.append(chunk)
        else:
            other_chunks.append(chunk)

    return cited_chunks, other_chunks


def format_context_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks and the user question into a grounded prompt."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"[Source {idx}: {chunk.filename}, p.{chunk.page_number} "
            f"(chunk {chunk.chunk_id}, similarity {chunk.similarity:.3f})]"
        )
        sections.append(f"{header}\n{chunk.text}")

    context_block = "\n\n---\n\n".join(sections)
    return (
        f"Study Note Excerpts:\n\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def _resolve_generation_model(model: str | None) -> str:
    load_dotenv(override=False)
    if model and model.strip():
        return model.strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_GENERATION_MODEL


def _build_citations(chunks: Sequence[RetrievedChunk]) -> list[SourceCitation]:
    return [
        SourceCitation(
            chunk_id=chunk.chunk_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
            similarity=chunk.similarity,
            extraction_method=str(chunk.metadata.get("extraction_method", "pymupdf")),
        )
        for chunk in chunks
    ]


class RAGPipeline:
    """End-to-end retrieval + threshold gate + grounded Gemini answer generation."""

    def __init__(
        self,
        retriever: Retriever,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        not_found_message: str | None = None,
        client: Any | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        initial_backoff: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
        max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0.")
        if not_found_message is not None and not not_found_message.strip():
            raise ValueError("not_found_message cannot be empty.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if initial_backoff <= 0 or max_backoff < initial_backoff:
            raise ValueError("Invalid backoff configuration.")

        self.retriever = retriever
        self.model = _resolve_generation_model(model)
        self.temperature = temperature
        self.not_found_message = not_found_message.strip() if not_found_message else None
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self._api_key = api_key
        self._client = client
        self._sleep_fn = sleep_fn

    def _refusal_for(self, language_code: str) -> str:
        if self.not_found_message is not None:
            return self.not_found_message
        return get_not_found_message(language_code)

    def _get_client(self) -> Any:
        if self._client is None:
            resolved_key = get_gemini_api_key(self._api_key)
            self._client = genai.Client(api_key=resolved_key)
        return self._client

    def _compute_backoff(self, attempt: int) -> float:
        base_delay = min(self.max_backoff, self.initial_backoff * (2 ** attempt))
        return base_delay * (0.5 + 0.5 * random.random())

    def _generate_with_retry(self, prompt: str, system_instruction: str) -> str:
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.temperature,
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise GenerationError(
                        f"Model '{self.model}' returned an empty response."
                    )
                return text
            except GenerationError:
                raise
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_error(exc) or attempt >= self.max_retries:
                    raise GenerationError(
                        f"Failed to generate answer with '{self.model}' "
                        f"(attempt {attempt + 1}/{self.max_retries + 1}): {exc}"
                    ) from exc

                delay = self._compute_backoff(attempt)
                self._sleep_fn(delay)

        raise GenerationError(
            f"Failed to generate answer after {self.max_retries + 1} attempts: {last_exc}"
        )

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filename: str | None = None,
    ) -> RAGResponse:
        """Answer a question strictly from retrieved notes, skipping LLM below threshold."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Question text cannot be empty.")

        language = detect_language(cleaned_query)
        refusal_message = self._refusal_for(language)
        retrieval: RetrievalResult = self.retriever.retrieve(
            query=cleaned_query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            filename=filename,
        )

        # Gate: skip generation model completely when no chunk passes threshold.
        if not retrieval.passed_threshold:
            return RAGResponse(
                query=cleaned_query,
                answer=refusal_message,
                language=language,
                sources=[],
                retrieved_chunks=[],
                all_candidates=retrieval.all_candidates,
                used_llm=False,
                not_found=True,
                similarity_threshold=retrieval.threshold,
                best_similarity=retrieval.best_similarity,
                model=None,
                cited_sources=[],
                other_sources=[],
                cited_chunks=[],
                other_chunks=[],
                ocr_used=False,
            )

        system_instruction = build_system_instruction(
            language_code=language,
            not_found_message=refusal_message,
        )
        prompt = format_context_prompt(cleaned_query, retrieval.chunks)
        raw_answer = self._generate_with_retry(prompt=prompt, system_instruction=system_instruction)

        if is_not_found_response(raw_answer, refusal_message):
            ocr_used = any(
                c.metadata.get("extraction_method") == "gemini_ocr"
                for c in retrieval.chunks
            )
            return RAGResponse(
                query=cleaned_query,
                answer=refusal_message,
                language=language,
                sources=[],
                retrieved_chunks=retrieval.chunks,
                all_candidates=retrieval.all_candidates,
                used_llm=True,
                not_found=True,
                similarity_threshold=retrieval.threshold,
                best_similarity=retrieval.best_similarity,
                model=self.model,
                cited_sources=[],
                other_sources=_build_citations(retrieval.chunks),
                cited_chunks=[],
                other_chunks=list(retrieval.chunks),
                ocr_used=ocr_used,
            )

        cleaned_answer = deduplicate_sentence_citations(raw_answer)
        cited_chunks, other_chunks = split_cited_and_other_chunks(cleaned_answer, retrieval.chunks)
        ocr_used = any(
            c.metadata.get("extraction_method") == "gemini_ocr"
            for c in retrieval.chunks
        )
        return RAGResponse(
            query=cleaned_query,
            answer=cleaned_answer,
            language=language,
            sources=_build_citations(retrieval.chunks),
            retrieved_chunks=retrieval.chunks,
            all_candidates=retrieval.all_candidates,
            used_llm=True,
            not_found=False,
            similarity_threshold=retrieval.threshold,
            best_similarity=retrieval.best_similarity,
            model=self.model,
            cited_sources=_build_citations(cited_chunks),
            other_sources=_build_citations(other_chunks),
            cited_chunks=cited_chunks,
            other_chunks=other_chunks,
            ocr_used=ocr_used,
        )
