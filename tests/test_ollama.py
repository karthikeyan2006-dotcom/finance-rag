"""
Tests for Ollama connectivity, model presence, and embedding generation.
Run: pytest tests/test_ollama.py -v
Requires: ollama serve running, both models pulled.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import ollama_client
from ollama_client import OllamaError


def test_ollama_reachable():
    """Ollama server must be running at OLLAMA_BASE_URL."""
    assert ollama_client.check_ollama_reachable() is True


def test_llm_model_installed():
    assert ollama_client.check_model_exists(config.LLM_MODEL) is True


def test_embedding_model_installed():
    assert ollama_client.check_model_exists(config.EMBEDDING_MODEL) is True


def test_embedding_generation():
    dim = ollama_client.test_embedding()
    assert dim > 0, "Embedding model returned an empty vector"


def test_embedding_dimension_consistent():
    """Two calls to the same model should return same-length vectors."""
    vecs = ollama_client.get_embeddings(["revenue growth", "operating margin"])
    assert len(vecs) == 2
    assert len(vecs[0]) == len(vecs[1])
    assert len(vecs[0]) > 0


def test_generation_basic():
    """Sanity check that the LLM responds to a trivial prompt."""
    answer, elapsed = ollama_client.generate(
        prompt="Reply with exactly the word: OK",
        system="You are a test assistant. Follow instructions exactly.",
        max_tokens=10,
    )
    assert isinstance(answer, str)
    assert len(answer) > 0
    assert elapsed < config.LLM_TIMEOUT_SECONDS
