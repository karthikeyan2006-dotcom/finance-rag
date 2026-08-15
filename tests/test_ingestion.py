"""
Tests for PDF extraction, page-aware chunking, and deterministic chunk IDs.
These do NOT require Ollama -- run them any time with:
    pytest tests/test_ingestion.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from ingest import extract_pages, chunk_document, deterministic_chunk_id


@pytest.fixture
def sample_pdfs():
    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        pytest.skip("No PDFs found in data/ -- add PDFs before running this test")
    return pdfs


def test_pdf_extraction_returns_pages(sample_pdfs):
    pages = extract_pages(sample_pdfs[0])
    assert len(pages) > 0
    assert all("page" in p and "text" in p for p in pages)
    assert pages[0]["page"] == 1  # 1-indexed


def test_extraction_gets_nonempty_text(sample_pdfs):
    """At least one page across all PDFs should have real text (not scanned images)."""
    found_text = False
    for pdf in sample_pdfs:
        pages = extract_pages(pdf)
        if any(len(p["text"].strip()) > 50 for p in pages):
            found_text = True
            break
    assert found_text, "No extractable text found -- check for scanned/image PDFs"


def test_chunking_respects_size_bounds(sample_pdfs):
    chunks = chunk_document(sample_pdfs[0])
    assert len(chunks) > 0
    # allow slight overshoot since the splitter breaks on separators, not mid-word
    for c in chunks:
        assert len(c["text"]) <= config.CHUNK_SIZE + 200


def test_chunk_metadata_present(sample_pdfs):
    chunks = chunk_document(sample_pdfs[0])
    for c in chunks:
        assert c["metadata"]["source"] == sample_pdfs[0].name
        assert c["metadata"]["page"] >= 1
        assert c["metadata"]["chunk_id"] == c["id"]


def test_deterministic_chunk_ids_are_stable():
    id1 = deterministic_chunk_id("test.pdf", 1, "some chunk text")
    id2 = deterministic_chunk_id("test.pdf", 1, "some chunk text")
    assert id1 == id2


def test_deterministic_chunk_ids_differ_by_input():
    id1 = deterministic_chunk_id("test.pdf", 1, "chunk A")
    id2 = deterministic_chunk_id("test.pdf", 1, "chunk B")
    id3 = deterministic_chunk_id("test.pdf", 2, "chunk A")
    assert id1 != id2
    assert id1 != id3


def test_reindexing_produces_same_ids(sample_pdfs):
    """Chunking the same file twice must produce identical IDs (no duplicate vectors)."""
    chunks1 = chunk_document(sample_pdfs[0])
    chunks2 = chunk_document(sample_pdfs[0])
    ids1 = [c["id"] for c in chunks1]
    ids2 = [c["id"] for c in chunks2]
    assert ids1 == ids2


def test_all_pdfs_produce_chunks(sample_pdfs):
    for pdf in sample_pdfs:
        chunks = chunk_document(pdf)
        assert len(chunks) > 0, f"{pdf.name} produced zero chunks"
