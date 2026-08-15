"""
End-to-end RAG tests (retrieve + generate via LangGraph). Requires Ollama
running with both models pulled, and the collection already indexed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import graph
from ingest import get_chroma_collection
from assignment_questions import ASSIGNMENT_QUESTIONS, TRAP_QUESTION_INDEX


@pytest.fixture(autouse=True)
def require_indexed_collection():
    _, collection = get_chroma_collection()
    if collection.count() == 0:
        pytest.skip("Collection is empty -- run ingest.py before RAG tests")


def test_answer_has_required_fields():
    result = graph.ask(ASSIGNMENT_QUESTIONS[0])
    assert "answer" in result
    assert "sources" in result
    assert "chunks" in result
    assert isinstance(result["answer"], str) and len(result["answer"]) > 0


def test_trap_question_refuses():
    """The deliberate trap question must be refused, not answered with a fabricated figure."""
    trap_q = ASSIGNMENT_QUESTIONS[TRAP_QUESTION_INDEX]
    result = graph.ask(trap_q)
    assert "not available in the uploaded documents" in result["answer"].lower(), \
        f"Trap question was not refused. Got: {result['answer']}"


def test_dividend_question_cites_press_release_source():
    result = graph.ask("Was any dividend declared? State the amount per share and record date.")
    sources_files = [s["file"] for s in result["sources"]]
    assert any("press-release" in f for f in sources_files), \
        f"Expected a press-release citation, got: {sources_files}"


def test_revenue_growth_calculation_not_refused():
    """
    Assignment section 11: the system must be willing to calculate a growth %
    from two numbers present in context, not refuse just because '%' wasn't
    printed verbatim.
    """
    result = graph.ask(
        "How did revenue in Q1 FY27 compare with Q1 FY26? Give the growth percentage."
    )
    assert "not available" not in result["answer"].lower(), \
        "System refused a calculable growth-percentage question"


def test_every_answer_has_sources_or_is_a_refusal():
    """Every non-refusal answer must cite at least one source."""
    for q in ASSIGNMENT_QUESTIONS:
        result = graph.ask(q)
        is_refusal = "not available in the uploaded documents" in result["answer"].lower()
        if not is_refusal:
            assert len(result["sources"]) > 0, f"Answer to '{q}' has no sources: {result['answer']}"
