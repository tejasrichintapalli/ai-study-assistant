"""Unit and integration tests for src.text_chunker."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from src.pdf_processor import PDFPage, extract_pdf_pages
from src.text_chunker import (
    chunk_pages,
    chunk_text,
    count_tokens,
    make_chunk_id,
    split_grapheme_clusters,
)

SAMPLE_PDF_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "sample_pdfs" / "sample_study_notes.pdf"
)

_TELUGU_VIRAMA = "\u0c4d"
_JOINERS = {"\u200c", "\u200d"}


def _build_english_study_text() -> str:
    paragraph = (
        "Retrieval-Augmented Generation combines dense vector search with large language "
        "models to ground responses in verified study material. First, PDF documents are "
        "extracted page by page while retaining filename and page metadata. Next, the "
        "cleaned text is split into overlapping chunks so concepts spanning a boundary "
        "remain discoverable during similarity search. Finally, retrieved passages are "
        "provided to the generator to produce accurate, citation-backed answers. "
    )
    return "\n\n".join(paragraph.strip() for _ in range(25))


def _build_telugu_study_text() -> str:
    paragraph = (
        "కృత్రిమ మేధస్సు మరియు యంత్ర అభ్యాసం ఆధునిక విజ్ఞాన శాస్త్రంలో కీలక పాత్ర "
        "పోషిస్తున్నాయి. విద్యార్థులు పెద్ద పెద్ద పాఠ్యపుస్తకాలను సులభంగా అర్థం చేసుకోవడానికి "
        "రిట్రీవల్ ఆగ్మెంటెడ్ జనరేషన్ విధానం ఎంతో ఉపయోగపడుతుంది. ఈ పద్ధతిలో ముందుగా "
        "పీడీఎఫ్ ఫైళ్ల నుండి పాఠ్యాన్ని పేజీ వారీగా సేకరిస్తారు. ఆ తరువాత ఆ పాఠ్యాన్ని "
        "చిన్న భాగాలుగా విభజించి వెక్టర్ డేటాబేస్‌లో నిల్వ చేస్తారు. విద్యార్థి ప్రశ్న అడిగినప్పుడు "
        "సంబంధిత భాగాలను వెతికి ఖచ్చితమైన సమాధానాన్ని అందిస్తారు."
    )
    return "\n\n".join(paragraph for _ in range(8))


def _assert_no_broken_unicode(text: str) -> None:
    assert "\ufffd" not in text
    assert text == unicodedata.normalize("NFC", text)
    # Valid UTF-8 round-trip.
    assert text.encode("utf-8").decode("utf-8") == text
    # Must not start with a combining mark or joiner.
    first_char = text[0]
    assert unicodedata.category(first_char) not in ("Mn", "Mc", "Me")
    assert first_char not in _JOINERS
    # Must not end with a dangling Telugu virama (halant).
    assert text[-1] != _TELUGU_VIRAMA


def test_make_chunk_id_is_deterministic_and_safe() -> None:
    cid1 = make_chunk_id("My Study Notes (v1).pdf", 2, 0)
    cid2 = make_chunk_id("folder/My Study Notes (v1).pdf", 2, 0)
    cid3 = make_chunk_id("My Study Notes (v1).pdf", 2, 1)

    assert cid1 == "my_study_notes_v1_2_0"
    assert cid1 == cid2
    assert cid3 == "my_study_notes_v1_2_1"


def test_make_chunk_id_handles_telugu_filename() -> None:
    cid_a = make_chunk_id("తెలుగు_నోట్స్.pdf", 1, 0)
    cid_b = make_chunk_id("సైన్స్_నోట్స్.pdf", 1, 0)

    assert cid_a.isascii()
    assert cid_b.isascii()
    assert cid_a != cid_b
    assert cid_a.endswith("_1_0")


def test_english_chunking_respects_size_overlap_and_metadata() -> None:
    text = _build_english_study_text()
    total_tokens = count_tokens(text)
    assert total_tokens > 1200

    chunks = chunk_text(
        text,
        filename="biology_notes.pdf",
        page_number=3,
        chunk_size=500,
        chunk_overlap=100,
    )

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"biology_notes_3_{idx}"
        assert chunk.metadata["filename"] == "biology_notes.pdf"
        assert chunk.metadata["page_number"] == 3
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["chunk_id"] == chunk.chunk_id
        assert chunk.metadata["token_count"] == count_tokens(chunk.text)
        assert chunk.metadata["token_count"] <= 500

    # Non-final chunks should be near the 500-token target.
    for chunk in chunks[:-1]:
        assert 380 <= chunk.metadata["token_count"] <= 500

    # Check real overlap between consecutive chunks (~100 tokens).
    overlap_found = False
    first_words = chunks[0].text.split()
    for tail_len in range(len(first_words), 0, -1):
        suffix = " ".join(first_words[-tail_len:])
        if chunks[1].text.startswith(suffix):
            overlap_tokens = count_tokens(suffix)
            assert 50 <= overlap_tokens <= 130
            overlap_found = True
            break
    assert overlap_found, "Expected non-empty overlap between consecutive English chunks."


def test_telugu_text_chunking_is_unicode_and_grapheme_safe() -> None:
    text = _build_telugu_study_text()
    total_tokens = count_tokens(text)
    assert total_tokens > 1000

    chunks = chunk_text(
        text,
        filename="తెలుగు_నోట్స్.pdf",
        page_number=1,
        chunk_size=500,
        chunk_overlap=100,
    )

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        _assert_no_broken_unicode(chunk.text)
        assert chunk.metadata["filename"] == "తెలుగు_నోట్స్.pdf"
        assert chunk.metadata["page_number"] == 1
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["token_count"] <= 500
        assert chunk.chunk_id.isascii()

    # Ensure consecutive Telugu chunks share intact overlapping text.
    first_words = chunks[0].text.split()
    shared_suffix = None
    for tail_len in range(len(first_words), 0, -1):
        candidate = " ".join(first_words[-tail_len:])
        if chunks[1].text.startswith(candidate):
            shared_suffix = candidate
            break
    assert shared_suffix is not None, "Expected overlapping Telugu text between chunks."
    _assert_no_broken_unicode(shared_suffix)
    assert count_tokens(shared_suffix) >= 30


def test_unbroken_telugu_string_splits_on_grapheme_boundaries() -> None:
    # A single unbroken Telugu string exceeding 500 tokens (forces grapheme fallback).
    unit_word = "విజ్ఞానశాస్త్రము"
    clusters = split_grapheme_clusters(unit_word)
    # Combining marks and virama conjuncts must stay attached to their base letters.
    assert "".join(clusters) == unit_word
    for cluster in clusters:
        _assert_no_broken_unicode(cluster)

    giant_word = unit_word * 80
    assert count_tokens(giant_word) > 500

    chunks = chunk_text(
        giant_word,
        filename="continuous_telugu.pdf",
        page_number=1,
        chunk_size=500,
        chunk_overlap=100,
    )

    assert len(chunks) >= 2
    for chunk in chunks:
        _assert_no_broken_unicode(chunk.text)
        assert chunk.metadata["token_count"] <= 500


def test_chunk_pages_skips_blank_pages_and_chunks_sample_pdf() -> None:
    pages = extract_pdf_pages(SAMPLE_PDF_PATH)
    pages_with_blank = [
        pages[0],
        PDFPage(filename=pages[0].filename, page_number=99, text="   \n  ", char_count=0, has_images=False),
        *pages[1:],
    ]

    chunks = chunk_pages(pages_with_blank, chunk_size=500, chunk_overlap=100)

    assert len(chunks) >= len(pages)
    page_numbers = {c.metadata["page_number"] for c in chunks}
    assert 99 not in page_numbers
    assert {p.page_number for p in pages}.issubset(page_numbers)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_text("   \n\n  ", filename="empty.pdf", page_number=1) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "page_number"),
    [
        (0, 0, 1),
        (100, -1, 1),
        (100, 100, 1),
        (100, 120, 1),
        (100, 10, 0),
    ],
)
def test_invalid_parameters_raise_value_error(
    chunk_size: int,
    chunk_overlap: int,
    page_number: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_text(
            "Valid text.",
            filename="test.pdf",
            page_number=page_number,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
