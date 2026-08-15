"""
Central configuration for the Finance RAG system.
All tunable values live here so behavior can be changed without touching
the pipeline code itself.
"""
import os
from pathlib import Path

# --- Paths -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "quarterly_reports"

# --- Ollama --------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embeddinggemma")

# --- Chunking ------------------------------------------------------------
# Assignment 1 PDF specifies 800-1200 chars / 100-200 overlap.
# We use the upper end of both ranges: financial tables are dense and a
# larger chunk keeps a whole table together; PDF section 10 (Rules & hints)
# explicitly recommends ~1200 chars for this reason.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# --- Retrieval -------------------------------------------------------------
TOP_K = 8

# --- Generation ------------------------------------------------------------
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 400
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "300"))
LLM_KEEP_ALIVE = os.getenv("LLM_KEEP_ALIVE", "10m")
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "4096"))
# Trim each retrieved chunk before sending to the LLM. Full chunks stay in
# ChromaDB for retrieval quality; only the prompt is shortened so CPU inference
# with llama3.2:3b finishes within the timeout on a laptop.
MAX_CHUNK_CHARS_IN_PROMPT = int(os.getenv("MAX_CHUNK_CHARS_IN_PROMPT", "750"))

# --- System prompt -----------------------------------------------------
SYSTEM_PROMPT = """You are a financial research assistant helping an analyst read \
quarterly results for Infosys Limited. Answer ONLY using the CONTEXT provided below. \
Do not use outside knowledge. Do not invent numbers, dates, page numbers, or \
management statements that are not present in the context.

You MAY perform simple arithmetic (growth %, differences, averages, trends) \
ONLY when every input value needed for the calculation is present in the \
context. When you do a calculation, show it briefly, e.g. (120-100)/100*100 = 20%.

If the requested information is not present in the context, reply exactly:
"The information is not available in the uploaded documents."

Do not apologize, do not speculate, and do not answer partially with a guess \
dressed up as a fact. Cite which document/page each fact comes from inline is \
not required in the answer body -- sources are shown separately by the app.
"""

# --- Company context (informational; not injected into the LLM prompt) ---
COMPANY_NAME = "Infosys Limited"
QUARTERS_COVERED = ["Q2 FY26 (Sep 2025)", "Q3 FY26 (Dec 2025)", "Q4/FY26 (Mar 2026)", "Q1 FY27 (Jun 2026)"]
