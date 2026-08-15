# Finance RAG — Infosys Quarterly Reports

A local, no-API-key RAG system for answering questions about Infosys Limited's
quarterly financial results, built for Assignment 1 ("Build a RAG System for
Quarterly Financial Reports").

## 1. Company and documents

**Company:** Infosys Limited (NSE, BSE, NYSE: INFY)

**Quarters loaded (4 consecutive quarters):**

| Quarter | Period | Files |
|---|---|---|
| Q2 FY26 | Jul–Sep 2025 | `q2-2026.pdf` (Additional Information annexure), `q2-fy26-press-release.pdf` |
| Q3 FY26 | Oct–Dec 2025 | `q3-2026.pdf`, `q3-fy26-press-release.pdf` |
| Q4 / FY26 | Jan–Mar 2026 | `additional-information-2025-26.pdf`, `q4-fy26-press-release.pdf` |
| Q1 FY27 | Apr–Jun 2026 | `q1-2027.pdf`, `q1-fy27-press-release.pdf` |

Each quarter has **two source documents**:
- An **"Additional Information" annexure** (official Infosys investor-relations
  PDF): ratio analysis, P&L, balance sheet, shareholder/ADS data.
- A **press-release companion PDF**: management commentary (CEO/CFO quotes),
  dividend declarations and record dates, FY guidance, and risk-factor /
  forward-looking-statement language, sourced and paraphrased from Infosys's
  actual quarterly press releases (infosys.com and SEC Form 6-K filings) and
  regenerated as page-addressable PDFs so the system can cite them like any
  other source.

**Known limitation (honest note, per assignment requirement):** the press-release
companion PDFs do not include a detailed, quantified segment/geography revenue
breakdown — Infosys publishes that in a separate "Fact Sheet" document not
included here. Question 5 (fastest-growing segment/geography) will get a
partial, qualitative answer (e.g. "Financial Services, Communications, and
Manufacturing grew well; Europe grew on the geography side") rather than a
precise percentage, because that number simply isn't in the indexed documents.
This is the system working correctly — it does not fabricate a percentage that
isn't there.

## 2. Architecture

```
PDF (data/*.pdf)
  -> pypdf page-by-page extraction (ingest.py: extract_pages)
  -> RecursiveCharacterTextSplitter, page-aware (ingest.py: chunk_document)
  -> Ollama EmbeddingGemma embeddings (ollama_client.py: get_embeddings)
  -> persistent ChromaDB collection (ingest.py: get_chroma_collection)
  -> LangGraph: retrieve -> validate -> generate (graph.py)
  -> Ollama Llama 3.2 3B generation, temperature=0 (ollama_client.py: generate)
  -> answer + sources (rag.py: format_sources)
  -> Streamlit UI (app.py)
```

LangGraph workflow is deliberately a simple deterministic pipeline, not an
agent:

```
START -> retrieve -> validate -> generate -> END
```

`validate` is a small refusal-shortcut node: if retrieval returns zero chunks,
the graph skips the (slow, CPU-bound) LLM call entirely and returns the exact
refusal string directly. No agents, no tool-calling loops, no reranking, no
hybrid search — matching the assignment's "keep it simple" rule.

## 3. Local model substitution (instructor-approved)

The assignment PDF specifies OpenAI GPT-4o and `text-embedding-3-small`. Per
explicit instructor permission, this project instead runs entirely on local
Ollama models:

- **LLM:** Llama 3.2 3B (`llama3.2:3b`) — a 3B-parameter model chosen for practicality
  on a CPU-only laptop (Intel i5-1334U, 16GB RAM, integrated graphics). It is
  **not** the same model as GPT-4o and will not match its reasoning quality;
  it is used here specifically because it runs locally without an API key and
  is small enough to stay responsive on this hardware.
- **Embeddings:** EmbeddingGemma (`embeddinggemma`) via Ollama's `/api/embed`
  endpoint. Not the same model as `text-embedding-3-small`.

No OpenAI API key is used or required anywhere in this project.

## 4. Chunking

`chunk_size = 1200`, `chunk_overlap = 200` (config.py).

The assignment allows 800–1200 / 100–200. We use the upper end of both ranges
because financial statement tables lose their row/column alignment when
converted to plain text (a known PDF-extraction limitation the assignment PDF
itself calls out); a larger chunk size is more likely to keep an entire table
inside a single chunk, improving retrieval and answer quality for numeric
questions.

Chunking is **page-aware**: each PDF page's text is extracted and split
independently, so a chunk can never claim a page number it didn't come from.

Chunk IDs are **deterministic**: `SHA256(filename + page_number + chunk_text)`.
Re-running `ingest.py` on the same files never creates duplicate vectors —
verified in `tests/test_ingestion.py::test_reindexing_produces_same_ids`.

## 5. Retrieval

`TOP_K = 8`, chosen per the assignment's own hint that low top-k values can
miss a quarter in cross-quarter questions. The Streamlit UI has a **"Show
retrieved chunks"** panel (rank, filename, page, chunk text) on every answer,
so a bad answer can always be traced back to retrieval vs. generation.

## 6. Honest refusal and calculations

The system prompt (`config.SYSTEM_PROMPT`) instructs the model to answer only
from retrieved context and to reply exactly `"The information is not available
in the uploaded documents."` when the answer isn't present — this exact string
is checked in `tests/test_rag.py::test_trap_question_refuses`.

The prompt explicitly permits simple arithmetic (growth %, differences,
averages) when every required input number is present in the retrieved
context, so the system doesn't over-refuse a calculable growth-percentage
question (`tests/test_rag.py::test_revenue_growth_calculation_not_refused`).

## 7. Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Ollama setup

```powershell
ollama serve
ollama pull llama3.2:3b
ollama pull embeddinggemma
```

### Index the documents

```powershell
python ingest.py
```

### Run the app

```powershell
streamlit run app.py
```

## 8. Testing

```powershell
# No Ollama needed:
pytest tests/test_ingestion.py -v

# Requires Ollama running + models pulled:
pytest tests/test_ollama.py -v
pytest tests/test_retrieval.py -v      # requires ingest.py already run
pytest tests/test_rag.py -v            # requires ingest.py already run

# All ten assignment questions, with timing and sources:
python run_test_questions.py --chunks --save results.json
```

### Persistence test procedure

```powershell
python ingest.py                          # note the reported chunk count
python tests/test_persistence.py --check   # confirms the count in this process
# close the terminal entirely, open a NEW one, do NOT run ingest.py again
python tests/test_persistence.py --check   # should report the SAME count
```

## 9. Ten assignment questions and answers

**These were NOT run against Ollama** — see Section 11 (What was and wasn't
tested in this environment). Run `python run_test_questions.py --save
results.json` locally and paste the output here before submission, per the
assignment's README requirement. `assignment_questions.py` contains the exact
ten questions, adapted to Infosys and the four loaded quarters, including the
deliberate trap question (`"What is the CEO's personal shareholding in 2015?"`).

## 10. Project structure

```
finance-rag/
├── app.py                    # Streamlit UI
├── config.py                 # all tunables in one place
├── ingest.py                 # extraction, chunking, embedding, Chroma indexing
├── graph.py                  # LangGraph: retrieve -> validate -> generate
├── rag.py                    # retrieval + prompt construction (no LangGraph dep)
├── ollama_client.py          # Ollama HTTP wrapper with clear error messages
├── assignment_questions.py   # the ten test questions
├── run_test_questions.py     # runs all ten, prints answers/sources/timing
├── data/                     # the 8 PDFs (4 quarters x 2 documents each)
├── chroma_db/                # persisted vector store (gitignored)
├── tests/
│   ├── test_ollama.py        # connection, model presence, embedding generation
│   ├── test_ingestion.py     # PDF extraction, chunking, deterministic IDs
│   ├── test_retrieval.py     # retrieval-only, no LLM call
│   ├── test_rag.py           # end-to-end, including trap-question refusal
│   └── test_persistence.py   # documented two-process persistence check
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 11. What was and wasn't tested in this environment

This project was built and partially tested in a sandboxed container **without
Ollama installed and without network access to ollama.com or a local Ollama
server**. Being transparent about exactly what was and wasn't verified:

**Actually run and verified, on the real 8 PDFs:**
- PDF extraction (`extract_pages`) — 43 pages across 8 files ✓
- Page-aware chunking (`chunk_document`) — 87 chunks total ✓
- Deterministic chunk IDs (stable across re-runs, differ correctly by input) ✓
- All 8 `tests/test_ingestion.py` tests pass ✓
- ChromaDB persistence mechanism — verified with a two-process simulation
  (insert in process 1, read in a fresh process 2, count and data matched) ✓
- Ollama error handling — confirmed `ollama_client.py` produces the exact
  documented error message (`Cannot connect to Ollama at ... / Fix: ollama
  serve`) when no server is reachable, rather than hanging ✓

**NOT run in this environment (no Ollama available) — must be verified on
your machine before submission:**
- `ollama pull llama3.2:3b` / `ollama pull embeddinggemma` actually succeeding
- Real embedding generation and vector dimension
- Real Llama 3.2 generation quality, latency, and CPU load on your specific laptop
- The full `ingest.py` run against live Ollama (embedding step)
- `run_test_questions.py` output for all ten assignment questions
- The trap-question refusal test (`test_rag.py::test_trap_question_refuses`)
  against the real model
- Streamlit end-to-end (`streamlit run app.py`) with a live backend

**Before you submit:** run `python ollama_client.py` first — it runs all four
health checks (server reachable, both models installed, test embedding) and
tells you exactly what's missing if anything fails. Then run `python
ingest.py`, then `python run_test_questions.py --chunks --save results.json`,
and paste the real results into Section 9 above. Do not submit this README's
placeholder claims as if they were verified against your live model — verify
them and update this section honestly, per the assignment's own instruction
("Do not claim 'all tests passed' unless you actually ran them").

## 12. Known limitations

- Segment/geography growth data is qualitative, not fully quantified (see
  Section 1).
- Risk/headwinds answers draw mostly from standard "safe harbor" legal
  boilerplate rather than a narrative risk discussion, because that's how
  Infosys structures its press releases.
- Llama 3.2 3B is a much smaller model than GPT-4o; expect more literal, less
  fluent answers, and occasional need to rephrase a question if the first
  answer is too terse.
- CPU-only inference on a laptop will be noticeably slower than a cloud
  GPT-4o call — budget several seconds to tens of seconds per generation
  depending on hardware load.
