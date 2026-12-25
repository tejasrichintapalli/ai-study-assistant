"""PDF validation and page-by-page text extraction using PyMuPDF."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable

import pymupdf

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
PDF_MAGIC_BYTES = b"%PDF-"
SCANNED_MIN_CHARS_PER_PAGE = 20
DEFAULT_OCR_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OCR_DPI = 200
DEFAULT_OCR_CACHE_DIR = Path("data/ocr_cache")

# Repeated identical Telugu dependent marks (anusvara, visarga, matras, virama)
# indicate broken HarfBuzz/Chromium print-to-PDF glyph extraction.
_TELUGU_DUP_MARK_RE = re.compile(r"([\u0c01-\u0c03\u0c3e-\u0c4d])\1")
_TELUGU_CHAR_RE = re.compile(r"[\u0c00-\u0c7f]")
_TELUGU_LEADING_MARK_LINE_RE = re.compile(r"(?m)^[\u0c01-\u0c03\u0c3e-\u0c4d]")

_OCR_PROMPT = (
    "Transcribe ALL visible text on this PDF page image verbatim into clean Unicode.\n"
    "Rules:\n"
    "1. Preserve exact Telugu spelling, dependent vowel signs (matras), anusvara, "
    "conjuncts (ottulu), English text, numbers, URLs, and citation markers like [1].\n"
    "2. Keep natural reading order: place headings above their paragraphs and group "
    "sidebar/infobox tables cleanly on separate lines.\n"
    "3. Do NOT summarize, translate, correct factual content, invent missing words, "
    "or add any commentary or markdown code fences.\n"
    "4. Output plain text only."
)


class PDFProcessingError(Exception):
    """Base exception for PDF validation and extraction failures."""


class PDFValidationError(PDFProcessingError):
    """Raised when a file fails type, existence, or size validation."""


class EmptyPDFError(PDFProcessingError):
    """Raised when a PDF file is 0 bytes, has no pages, or has no text."""


class CorruptedPDFError(PDFProcessingError):
    """Raised when a PDF file cannot be opened or is corrupted/encrypted."""


class ScannedPDFError(PDFProcessingError):
    """Raised when a PDF appears to contain only scanned images without text."""


@dataclass(frozen=True)
class PDFPage:
    """Extracted content and metadata for a single PDF page."""

    filename: str
    page_number: int
    text: str
    char_count: int
    has_images: bool
    extraction_method: str = "pymupdf"
    from_cache: bool = False


def compute_pdf_hash(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw PDF bytes."""
    return hashlib.sha256(data).hexdigest()


def _ocr_cache_path(cache_dir: str | Path, pdf_hash: str, dpi: int) -> Path:
    return Path(cache_dir) / f"{pdf_hash[:16]}_dpi{dpi}.json"


def _load_ocr_cache(cache_path: Path | None) -> dict[int, dict[str, Any]]:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        raw_pages = payload.get("pages") or {}
        return {int(k): v for k, v in raw_pages.items() if isinstance(v, dict) and "text" in v}
    except Exception:
        return {}


def _save_ocr_cache(
    cache_path: Path | None,
    pdf_hash: str,
    filename: str,
    dpi: int,
    pages_map: dict[int, dict[str, Any]],
) -> None:
    if cache_path is None or not pages_map:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pdf_hash": pdf_hash,
            "filename": filename,
            "dpi": dpi,
            "pages": {str(k): v for k, v in sorted(pages_map.items())},
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        # Cache write failure should not block PDF extraction.
        pass


def delete_ocr_cache_for_filename(cache_dir: str | Path | None, filename: str) -> int:
    """Delete cached OCR JSON entries matching filename inside cache_dir only."""
    if cache_dir is None:
        return 0
    root = Path(cache_dir)
    if not root.exists():
        return 0

    target = Path(filename).name
    removed = 0
    for entry in root.glob("*.json"):
        try:
            payload = json.loads(entry.read_text(encoding="utf-8"))
            if Path(str(payload.get("filename", ""))).name == target:
                entry.unlink()
                removed += 1
        except Exception:
            continue
    return removed


def clear_ocr_cache(cache_dir: str | Path | None) -> int:
    """Delete all cached OCR JSON files inside cache_dir."""
    if cache_dir is None:
        return 0
    root = Path(cache_dir)
    if not root.exists():
        return 0

    removed = 0
    for entry in root.glob("*.json"):
        try:
            entry.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def detect_garbled_telugu(text: str) -> bool:
    """Return True if Telugu text shows signs of broken PDF text-layer extraction.

    Detects duplicate identical Telugu vowel signs/anusvaras/viramas (e.g. 'ాా',
    'ంం', 'ీీ') and lines starting with orphaned Telugu combining marks, which
    commonly occur when Chromium/Edge prints Telugu web pages to PDF.
    """
    if not text:
        return False

    telugu_chars = _TELUGU_CHAR_RE.findall(text)
    if len(telugu_chars) < 20:
        return False

    dup_marks = len(_TELUGU_DUP_MARK_RE.findall(text))
    leading_mark_lines = len(_TELUGU_LEADING_MARK_LINE_RE.findall(text))
    if dup_marks >= 2 or leading_mark_lines >= 2:
        return True

    # Fragmented words split across many short lines (typical Chromium Telugu print output).
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(non_empty_lines) >= 20:
        single_token_lines = sum(1 for line in non_empty_lines if len(line.split()) == 1)
        if (single_token_lines / len(non_empty_lines)) >= 0.45:
            return True

    return False


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def ocr_page_with_gemini(
    image_bytes: bytes,
    page_number: int,
    model: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
    max_retries: int = 3,
    initial_backoff: float = 1.0,
    max_backoff: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Transcribe a rendered PDF page PNG image using Gemini Vision OCR."""
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    from src.embeddings import _is_retryable_error, get_gemini_api_key

    load_dotenv(override=False)
    resolved_model = (model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_OCR_MODEL
    ocr_client = client if client is not None else genai.Client(api_key=get_gemini_api_key(api_key))

    image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/png")
    config = types.GenerateContentConfig(temperature=0.0)

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = ocr_client.models.generate_content(
                model=resolved_model,
                contents=[image_part, _OCR_PROMPT],
                config=config,
            )
            raw_text = _strip_code_fences(getattr(response, "text", None) or "")
            return normalize_extracted_text(raw_text)
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_error(exc) or attempt >= max_retries:
                raise PDFProcessingError(
                    f"Gemini Vision OCR failed on page {page_number} using '{resolved_model}' "
                    f"(attempt {attempt + 1}/{max_retries + 1}): {exc}"
                ) from exc
            delay = min(max_backoff, initial_backoff * (2 ** attempt)) * (0.5 + 0.5 * random.random())
            sleep_fn(delay)

    raise PDFProcessingError(
        f"Gemini Vision OCR failed on page {page_number} after {max_retries + 1} attempts: {last_exc}"
    )


def normalize_extracted_text(text: str) -> str:
    """Normalize line endings and Unicode safely while preserving Indic joiners."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = unicodedata.normalize("NFC", cleaned)
    lines = [line.rstrip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_pdf_path(
    file_path: str | Path,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> Path:
    """Validate that a filesystem path points to a readable, size-compliant PDF."""
    path = Path(file_path)

    if not path.exists():
        raise PDFValidationError(f"PDF file not found: '{path}'.")

    if not path.is_file():
        raise PDFValidationError(f"Expected a PDF file, but got a directory or non-file: '{path}'.")

    if path.suffix.lower() != ".pdf":
        raise PDFValidationError(
            f"Invalid file type '{path.suffix or '(no extension)'}' for '{path.name}'. "
            "Only .pdf files are supported."
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise EmptyPDFError(
            f"The PDF file '{path.name}' is empty (0 bytes) and cannot be processed."
        )

    if size_bytes > max_size_bytes:
        actual_mb = size_bytes / (1024 * 1024)
        limit_mb = max_size_bytes / (1024 * 1024)
        raise PDFValidationError(
            f"The PDF file '{path.name}' is too large ({actual_mb:.2f} MB). "
            f"Maximum allowed file size is {limit_mb:.0f} MB."
        )

    return path


def validate_pdf_bytes(
    data: bytes,
    filename: str,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> None:
    """Validate raw PDF bytes and filename before extraction."""
    safe_name = Path(filename).name
    if Path(safe_name).suffix.lower() != ".pdf":
        raise PDFValidationError(
            f"Invalid file type '{Path(safe_name).suffix or '(no extension)'}' for '{safe_name}'. "
            "Only .pdf files are supported."
        )

    size_bytes = len(data)
    if size_bytes == 0:
        raise EmptyPDFError(
            f"The PDF file '{safe_name}' is empty (0 bytes) and cannot be processed."
        )

    if size_bytes > max_size_bytes:
        actual_mb = size_bytes / (1024 * 1024)
        limit_mb = max_size_bytes / (1024 * 1024)
        raise PDFValidationError(
            f"The PDF file '{safe_name}' is too large ({actual_mb:.2f} MB). "
            f"Maximum allowed file size is {limit_mb:.0f} MB."
        )


def _extract_from_document(
    doc: pymupdf.Document,
    filename: str,
    scanned_min_chars_per_page: int = SCANNED_MIN_CHARS_PER_PAGE,
    use_ocr: bool = False,
    auto_ocr: bool = False,
    ocr_only_if_needed: bool = False,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_model: str | None = None,
    ocr_api_key: str | None = None,
    ocr_client: Any | None = None,
    ocr_fn: Callable[[bytes, int], str] | None = None,
    pdf_hash: str | None = None,
    ocr_cache_dir: str | Path | None = DEFAULT_OCR_CACHE_DIR,
) -> list[PDFPage]:
    """Extract text page by page from an open PyMuPDF document.

    OCR modes:
    - use_ocr=True (force OCR): runs Gemini Vision OCR on all pages (or only
      scanned/garbled pages when ocr_only_if_needed=True).
    - auto_ocr=True: runs PyMuPDF first and triggers Gemini Vision OCR only on
      pages detected as garbled Telugu (or scanned image pages).
    - Both off: PyMuPDF only.

    OCR results are cached per PDF SHA-256 hash and DPI inside ocr_cache_dir so
    re-processing the same PDF does not make duplicate Vision OCR calls.
    """
    if doc.needs_pass:
        raise CorruptedPDFError(
            f"The PDF file '{filename}' is password-protected or encrypted. "
            "Please provide an unlocked PDF."
        )

    if doc.page_count == 0:
        raise EmptyPDFError(
            f"The PDF file '{filename}' contains no pages."
        )

    cache_path = (
        _ocr_cache_path(ocr_cache_dir, pdf_hash, ocr_dpi)
        if (ocr_cache_dir is not None and pdf_hash)
        else None
    )
    cached_pages = _load_ocr_cache(cache_path) if (use_ocr or auto_ocr) else {}
    cache_dirty = False
    ocr_enabled = use_ocr or auto_ocr
    only_needed = auto_ocr and not use_ocr or ocr_only_if_needed

    pages: list[PDFPage] = []
    total_non_ws_chars = 0
    pages_with_images = 0

    for page_index in range(doc.page_count):
        page_number = page_index + 1
        page = doc.load_page(page_index)
        raw_text = page.get_text("text") or ""
        normalized_text = normalize_extracted_text(raw_text)
        has_images = bool(page.get_images(full=True))
        method = "pymupdf"
        from_cache = False

        is_garbled = detect_garbled_telugu(normalized_text)
        is_scanned_page = has_images and len("".join(normalized_text.split())) < scanned_min_chars_per_page
        should_run_ocr = ocr_enabled and (
            not only_needed
            or is_garbled
            or (use_ocr and is_scanned_page)
        )

        if should_run_ocr:
            if page_number in cached_pages:
                normalized_text = normalize_extracted_text(str(cached_pages[page_number]["text"]))
                method = "gemini_ocr"
                from_cache = True
            else:
                image_bytes = page.get_pixmap(dpi=ocr_dpi).tobytes("png")
                if ocr_fn is not None:
                    ocr_text = normalize_extracted_text(ocr_fn(image_bytes, page_number))
                else:
                    ocr_text = ocr_page_with_gemini(
                        image_bytes=image_bytes,
                        page_number=page_number,
                        model=ocr_model,
                        api_key=ocr_api_key,
                        client=ocr_client,
                    )
                normalized_text = ocr_text
                method = "gemini_ocr"
                cached_pages[page_number] = {
                    "text": ocr_text,
                    "model": (ocr_model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_OCR_MODEL,
                }
                cache_dirty = True

        non_ws_count = len("".join(normalized_text.split()))
        total_non_ws_chars += non_ws_count
        if has_images:
            pages_with_images += 1

        pages.append(
            PDFPage(
                filename=filename,
                page_number=page_number,
                text=normalized_text,
                char_count=len(normalized_text),
                has_images=has_images,
                extraction_method=method,
                from_cache=from_cache,
            )
        )

    if cache_dirty:
        _save_ocr_cache(cache_path, pdf_hash=pdf_hash or "", filename=filename, dpi=ocr_dpi, pages_map=cached_pages)

    avg_non_ws_chars = total_non_ws_chars / doc.page_count
    all_pages_have_images = pages_with_images == doc.page_count

    if not use_ocr and total_non_ws_chars == 0 and pages_with_images > 0:
        raise ScannedPDFError(
            f"The PDF file '{filename}' appears to be a scanned document "
            f"(images detected on {pages_with_images} of {doc.page_count} page(s), "
            "with no extractable text). Please enable Gemini Vision OCR or run OCR before uploading."
        )

    if not use_ocr and all_pages_have_images and avg_non_ws_chars < scanned_min_chars_per_page:
        raise ScannedPDFError(
            f"The PDF file '{filename}' appears to be a scanned document "
            f"(only ~{avg_non_ws_chars:.1f} characters per page with images on every page). "
            "Please enable Gemini Vision OCR or run OCR before uploading."
        )

    if total_non_ws_chars == 0:
        raise EmptyPDFError(
            f"The PDF file '{filename}' contains no extractable text "
            f"({doc.page_count} blank page(s))."
        )

    return pages


def extract_pdf_pages(
    file_path: str | Path,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
    scanned_min_chars_per_page: int = SCANNED_MIN_CHARS_PER_PAGE,
    use_ocr: bool = False,
    auto_ocr: bool = False,
    ocr_only_if_needed: bool = False,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_model: str | None = None,
    ocr_api_key: str | None = None,
    ocr_client: Any | None = None,
    ocr_fn: Callable[[bytes, int], str] | None = None,
    ocr_cache_dir: str | Path | None = DEFAULT_OCR_CACHE_DIR,
) -> list[PDFPage]:
    """Validate a PDF file on disk and extract text page by page."""
    path = validate_pdf_path(file_path, max_size_bytes=max_size_bytes)
    filename = path.name
    raw_bytes = path.read_bytes()

    if not raw_bytes.startswith(PDF_MAGIC_BYTES):
        raise CorruptedPDFError(
            f"The file '{filename}' does not have a valid PDF header and may be corrupted "
            "or not a real PDF file."
        )

    pdf_hash = compute_pdf_hash(raw_bytes) if (use_ocr or auto_ocr) else None
    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
            return _extract_from_document(
                doc,
                filename=filename,
                scanned_min_chars_per_page=scanned_min_chars_per_page,
                use_ocr=use_ocr,
                auto_ocr=auto_ocr,
                ocr_only_if_needed=ocr_only_if_needed,
                ocr_dpi=ocr_dpi,
                ocr_model=ocr_model,
                ocr_api_key=ocr_api_key,
                ocr_client=ocr_client,
                ocr_fn=ocr_fn,
                pdf_hash=pdf_hash,
                ocr_cache_dir=ocr_cache_dir,
            )
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise CorruptedPDFError(
            f"The PDF file '{filename}' is corrupted or unreadable: {exc}"
        ) from exc


def extract_pdf_bytes(
    data: bytes,
    filename: str,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
    scanned_min_chars_per_page: int = SCANNED_MIN_CHARS_PER_PAGE,
    use_ocr: bool = False,
    auto_ocr: bool = False,
    ocr_only_if_needed: bool = False,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_model: str | None = None,
    ocr_api_key: str | None = None,
    ocr_client: Any | None = None,
    ocr_fn: Callable[[bytes, int], str] | None = None,
    ocr_cache_dir: str | Path | None = DEFAULT_OCR_CACHE_DIR,
) -> list[PDFPage]:
    """Validate raw PDF bytes (e.g. from an upload) and extract text page by page."""
    safe_name = Path(filename).name
    validate_pdf_bytes(data, filename=safe_name, max_size_bytes=max_size_bytes)

    if not data.startswith(PDF_MAGIC_BYTES):
        raise CorruptedPDFError(
            f"The file '{safe_name}' does not have a valid PDF header and may be corrupted "
            "or not a real PDF file."
        )

    pdf_hash = compute_pdf_hash(data) if (use_ocr or auto_ocr) else None
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return _extract_from_document(
                doc,
                filename=safe_name,
                scanned_min_chars_per_page=scanned_min_chars_per_page,
                use_ocr=use_ocr,
                auto_ocr=auto_ocr,
                ocr_only_if_needed=ocr_only_if_needed,
                ocr_dpi=ocr_dpi,
                ocr_model=ocr_model,
                ocr_api_key=ocr_api_key,
                ocr_client=ocr_client,
                ocr_fn=ocr_fn,
                pdf_hash=pdf_hash,
                ocr_cache_dir=ocr_cache_dir,
            )
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise CorruptedPDFError(
            f"The PDF file '{safe_name}' is corrupted or unreadable: {exc}"
        ) from exc


def extract_pdf_stream(
    stream: BinaryIO,
    filename: str,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
    scanned_min_chars_per_page: int = SCANNED_MIN_CHARS_PER_PAGE,
    use_ocr: bool = False,
    auto_ocr: bool = False,
    ocr_only_if_needed: bool = False,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_model: str | None = None,
    ocr_api_key: str | None = None,
    ocr_client: Any | None = None,
    ocr_fn: Callable[[bytes, int], str] | None = None,
    ocr_cache_dir: str | Path | None = DEFAULT_OCR_CACHE_DIR,
) -> list[PDFPage]:
    """Read a binary stream and extract PDF pages."""
    data = stream.read()
    return extract_pdf_bytes(
        data,
        filename=filename,
        max_size_bytes=max_size_bytes,
        scanned_min_chars_per_page=scanned_min_chars_per_page,
        use_ocr=use_ocr,
        auto_ocr=auto_ocr,
        ocr_only_if_needed=ocr_only_if_needed,
        ocr_dpi=ocr_dpi,
        ocr_model=ocr_model,
        ocr_api_key=ocr_api_key,
        ocr_client=ocr_client,
        ocr_fn=ocr_fn,
        ocr_cache_dir=ocr_cache_dir,
    )
