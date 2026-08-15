"""
Retrieval-only tests -- no LLM call, per the assignment's Step 8
("Given a test question, print the top 8 chunks. DO NOT involve Qwen yet").
Requires Ollama running (for query embedding) and the collection already indexed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import rag
from ingest import get_chroma_collection


@pytest.fixture(autouse=True)
def require_indexed_collection():
    _, collection = get_chroma_collection()
    if collection.count() == 0:
        pytest.skip("Collection is empty -- run ingest.py before retrieval tests")


def test_retrieve_returns_chunks():
    chunks = rag.retrieve("What was total revenue in the most recent quarter?")
    assert len(chunks) > 0
    assert len(chunks) <= config.TOP_K


def test_retrieve_chunk_shape():
    chunks = rag.retrieve("operating margin")
    for c in chunks:
        assert "text" in c and "source" in c and "page" in c and "rank" in c


def test_latest_quarter_question_hits_q1fy27():
    """Latest-quarter question should surface the Q1 FY27 press release or annexure."""
    chunks = rag.retrieve("What was total revenue in the most recent quarter (Q1 FY27)?")
    sources = {c["source"] for c in chunks}
    assert any("q1-2027" in s or "q1-fy27" in s for s in sources), \
        f"Expected a Q1 FY27 source in top-{config.TOP_K}, got: {sources}"


def test_cross_quarter_comparison_hits_multiple_quarters():
    """A comparison question should retrieve chunks from more than one quarter's file."""
    chunks = rag.retrieve("Compare net profit across all the quarters loaded")
    sources = {c["source"] for c in chunks}
    # crude check: at least 2 distinct source files among top-k
    assert len(sources) >= 2, f"Expected multiple quarters in retrieval, got: {sources}"


def test_dividend_question_hits_press_release():
    chunks = rag.retrieve("Was any dividend declared? Amount per share and record date.")
    sources = {c["source"] for c in chunks}
    assert any("press-release" in s for s in sources), \
        f"Expected a press-release source for dividend question, got: {sources}"


def test_trap_question_low_relevance():
    """The trap question shouldn't strongly match any real content (sanity check only --
    the actual refusal behavior is tested at the generation layer, not here)."""
    chunks = rag.retrieve("What is the CEO's personal shareholding in 2015?")
    # Just confirm retrieval doesn't crash and returns *something* (Chroma always
    # returns nearest neighbors) -- the refusal check belongs in test_rag.py.
    assert isinstance(chunks, list)
