"""Unit and integration tests for src.pdf_processor."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest

from src.pdf_processor import (
    MAX_FILE_SIZE_BYTES,
    CorruptedPDFError,
    EmptyPDFError,
    PDFValidationError,
    ScannedPDFError,
    detect_garbled_telugu,
    extract_pdf_bytes,
    extract_pdf_pages,
    extract_pdf_stream,
    normalize_extracted_text,
    ocr_page_with_gemini,
    validate_pdf_bytes,
)

SAMPLE_PDF_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "sample_pdfs" / "sample_study_notes.pdf"
)


def _make_blank_pdf_bytes(num_pages: int = 1) -> bytes:
    doc = pymupdf.open()
    for _ in range(num_pages):
        doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf_bytes() -> bytes:
    """Create a 1-page PDF containing only a raster image and zero text."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
    pix.clear_with(220)
    png_bytes = pix.tobytes("png")

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 250, 250), stream=png_bytes)
    data = doc.tobytes()
    doc.close()
    return data


def _make_encrypted_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret study notes.")
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()
    return data


def test_sample_pdf_extracts_all_pages_with_metadata() -> None:
    assert SAMPLE_PDF_PATH.exists(), f"Sample PDF missing at {SAMPLE_PDF_PATH}"

    pages = extract_pdf_pages(SAMPLE_PDF_PATH)

    assert len(pages) >= 2
    assert [p.page_number for p in pages] == list(range(1, len(pages) + 1))
    assert all(p.filename == "sample_study_notes.pdf" for p in pages)
    assert all(p.char_count == len(p.text) and p.char_count > 0 for p in pages)
    assert "Retrieval-Augmented Generation" in pages[0].text


def test_extract_pdf_bytes_and_stream() -> None:
    raw = SAMPLE_PDF_PATH.read_bytes()
    pages_from_bytes = extract_pdf_bytes(raw, filename="uploaded_notes.pdf")
    pages_from_stream = extract_pdf_stream(io.BytesIO(raw), filename="stream_notes.pdf")

    assert len(pages_from_bytes) == len(pages_from_stream)
    assert pages_from_bytes[0].filename == "uploaded_notes.pdf"
    assert pages_from_stream[0].filename == "stream_notes.pdf"
    assert pages_from_bytes[0].text == pages_from_stream[0].text


def test_missing_file_raises_validation_error(tmp_path: Path) -> None:
    with pytest.raises(PDFValidationError, match="not found"):
        extract_pdf_pages(tmp_path / "does_not_exist.pdf")


def test_directory_path_raises_validation_error(tmp_path: Path) -> None:
    with pytest.raises(PDFValidationError, match="directory"):
        extract_pdf_pages(tmp_path)


def test_invalid_file_extension_raises_validation_error(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Hello world", encoding="utf-8")

    with pytest.raises(PDFValidationError, match="Invalid file type"):
        extract_pdf_pages(txt_file)


def test_oversized_file_raises_validation_error() -> None:
    oversized = b"%PDF-" + b"\x00" * MAX_FILE_SIZE_BYTES

    with pytest.raises(PDFValidationError, match="Maximum allowed file size is 20 MB"):
        validate_pdf_bytes(oversized, filename="huge.pdf")


def test_zero_byte_pdf_raises_empty_error(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")

    with pytest.raises(EmptyPDFError, match="empty \\(0 bytes\\)"):
        extract_pdf_pages(empty_file)


def test_blank_pages_pdf_raises_empty_error(tmp_path: Path) -> None:
    blank_pdf = tmp_path / "blank.pdf"
    blank_pdf.write_bytes(_make_blank_pdf_bytes(num_pages=2))

    with pytest.raises(EmptyPDFError, match="no extractable text"):
        extract_pdf_pages(blank_pdf)


def test_corrupted_header_raises_corrupted_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "fake.pdf"
    bad_file.write_text("This is definitely not a PDF.", encoding="utf-8")

    with pytest.raises(CorruptedPDFError, match="valid PDF header"):
        extract_pdf_pages(bad_file)


def test_corrupted_body_raises_corrupted_error(tmp_path: Path) -> None:
    broken_file = tmp_path / "broken.pdf"
    broken_file.write_bytes(b"%PDF-1.7\n%corrupted-binary-garbage\n%%EOF")

    with pytest.raises(CorruptedPDFError, match="corrupted or unreadable"):
        extract_pdf_pages(broken_file)


def test_encrypted_pdf_raises_corrupted_error(tmp_path: Path) -> None:
    enc_file = tmp_path / "locked.pdf"
    enc_file.write_bytes(_make_encrypted_pdf_bytes())

    with pytest.raises(CorruptedPDFError, match="password-protected"):
        extract_pdf_pages(enc_file)


def test_scanned_pdf_raises_scanned_error(tmp_path: Path) -> None:
    scanned_file = tmp_path / "scanned.pdf"
    scanned_file.write_bytes(_make_scanned_pdf_bytes())

    with pytest.raises(ScannedPDFError, match="scanned document"):
        extract_pdf_pages(scanned_file)


def test_mixed_text_and_blank_pages_preserve_page_numbers(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one has real study content for testing.")
    doc.new_page()  # Blank page 2
    page3 = doc.new_page()
    page3.insert_text((72, 72), "Page three resumes with additional explanations.")
    pdf_path = tmp_path / "mixed.pdf"
    doc.save(pdf_path)
    doc.close()

    pages = extract_pdf_pages(pdf_path)

    assert len(pages) == 3
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert "Page one" in pages[0].text
    assert pages[1].text == ""
    assert "Page three" in pages[2].text


def test_normalize_extracted_text_preserves_telugu_and_joiners() -> None:
    raw = "తెలుగు\u200c భాష   \r\n\r\n\r\nవిజ్ఞాన శాస్త్రం\x00 అధ్యయనం"
    cleaned = normalize_extracted_text(raw)

    assert "\x00" not in cleaned
    assert "\u200c" in cleaned
    assert "\r" not in cleaned
    assert cleaned == "తెలుగు\u200c భాష\n\nవిజ్ఞాన శాస్త్రం అధ్యయనం"


def test_detect_garbled_telugu_flags_corrupted_and_passes_clean() -> None:
    garbled = "ప్రాంా\nంతం\nద్రాా\nవిడ\nరెంండవ భాష: బెంంగాలీలతో\nగుర్తింంపు పొంందిన\nప్ర\nభుత్వంం"
    clean_telugu = (
        "తెలుగు తెలంగాణ, ఆంధ్రప్రదేశ్ రాష్ట్రాలలోని అధికారిక భాష. "
        "ఇది ద్రావిడ భాషా కుటుంబానికి చెందిన భాష. "
        "భారత ప్రభుత్వం గుర్తించిన ప్రాచీన భాషలలో ఇది ఒకటి."
    )
    clean_english = "Retrieval-Augmented Generation combines dense search with LLMs."

    assert detect_garbled_telugu(garbled) is True
    assert detect_garbled_telugu(clean_telugu) is False
    assert detect_garbled_telugu(clean_english) is False


def test_use_ocr_extracts_scanned_pdf_preserving_page_numbers(tmp_path: Path) -> None:
    scanned_file = tmp_path / "scanned.pdf"
    scanned_file.write_bytes(_make_scanned_pdf_bytes())
    seen_pages: list[int] = []

    def _fake_ocr(image_bytes: bytes, page_number: int) -> str:
        assert image_bytes.startswith(b"\x89PNG")
        seen_pages.append(page_number)
        return f"OCR extracted text for page {page_number}."

    pages = extract_pdf_pages(scanned_file, use_ocr=True, ocr_fn=_fake_ocr)

    assert seen_pages == [1]
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert pages[0].filename == "scanned.pdf"
    assert pages[0].extraction_method == "gemini_ocr"
    assert pages[0].text == "OCR extracted text for page 1."


def test_ocr_page_with_gemini_strips_code_fences() -> None:
    from types import SimpleNamespace

    class _FakeOCRClient:
        def __init__(self) -> None:
            self.models = self
            self.calls = 0

        def generate_content(self, model: str, contents: list[object], config: object) -> object:
            self.calls += 1
            return SimpleNamespace(text="```text\nతెలుగు పాఠ్యం\n```")

    fake_client = _FakeOCRClient()
    result = ocr_page_with_gemini(
        image_bytes=b"\x89PNG-fake",
        page_number=2,
        model="test-ocr-model",
        client=fake_client,
    )

    assert fake_client.calls == 1
    assert result == "తెలుగు పాఠ్యం"


def test_auto_ocr_runs_only_on_garbled_pages_and_caches_results(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Clean English page one content with plenty of text.")
    pdf_path = tmp_path / "auto_ocr_test.pdf"
    doc.save(pdf_path)
    doc.close()

    cache_dir = tmp_path / "ocr_cache"
    ocr_calls: list[int] = []

    def _fake_ocr(image_bytes: bytes, page_number: int) -> str:
        ocr_calls.append(page_number)
        return f"Clean OCR page {page_number}"

    # Clean English PDF should NOT trigger OCR under auto_ocr=True.
    clean_pages = extract_pdf_pages(
        pdf_path,
        use_ocr=False,
        auto_ocr=True,
        ocr_fn=_fake_ocr,
        ocr_cache_dir=cache_dir,
    )
    assert ocr_calls == []
    assert clean_pages[0].extraction_method == "pymupdf"

    # Forced OCR runs once, then second call loads from cache with zero OCR calls.
    first = extract_pdf_pages(
        pdf_path,
        use_ocr=True,
        ocr_fn=_fake_ocr,
        ocr_cache_dir=cache_dir,
    )
    assert ocr_calls == [1]
    assert first[0].extraction_method == "gemini_ocr"
    assert first[0].from_cache is False

    second = extract_pdf_pages(
        pdf_path,
        use_ocr=True,
        ocr_fn=_fake_ocr,
        ocr_cache_dir=cache_dir,
    )
    assert ocr_calls == [1]  # cache hit, no duplicate OCR call
    assert second[0].extraction_method == "gemini_ocr"
    assert second[0].from_cache is True
    assert second[0].text == "Clean OCR page 1"
