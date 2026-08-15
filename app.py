"""
Streamlit UI for the Finance RAG system.

Layout: two clearly separated tabs -- Indexing and Question Answering --
per the assignment's UI requirement. Every long-running step reports
progress; nothing spins forever without feedback.
"""
import time
from pathlib import Path

import streamlit as st

import config
import graph
import ingest
from ingest import get_chroma_collection
from ollama_client import OllamaError, full_health_check

st.set_page_config(page_title="Finance RAG — Infosys Quarterly Reports", layout="wide")

st.title("Finance RAG — Infosys Quarterly Reports")
st.caption("Local RAG system built on Ollama (Llama 3.2 3B + EmbeddingGemma), ChromaDB, and LangGraph.")

# ---------------------------------------------------------------------------
# Sidebar: system / model info + Ollama health
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("System information")
    st.write(f"**LLM:** {config.LLM_MODEL} (Ollama, temperature={config.LLM_TEMPERATURE})")
    st.write(f"**Embeddings:** {config.EMBEDDING_MODEL} (Ollama)")
    st.write(f"**Vector DB:** ChromaDB, persisted at `{config.CHROMA_DIR}`")
    st.write(f"**Chunking:** {config.CHUNK_SIZE} chars, {config.CHUNK_OVERLAP} overlap")
    st.write(f"**Top-K retrieval:** {config.TOP_K}")

    st.divider()
    st.subheader("Ollama status")
    if st.button("Run health check"):
        with st.spinner("Checking Ollama..."):
            checks = full_health_check()
        for label, ok, detail in checks:
            if ok:
                st.success(f"{label} {f'({detail})' if detail else ''}")
            else:
                st.error(f"{label}")
                st.code(detail)

    st.divider()
    try:
        _, collection = get_chroma_collection()
        st.metric("Indexed chunks", collection.count())
    except Exception:
        st.info("ChromaDB not yet initialized.")

tab_index, tab_ask = st.tabs(["📥 Indexing", "❓ Question Answering"])

# ---------------------------------------------------------------------------
# INDEXING TAB
# ---------------------------------------------------------------------------
with tab_index:
    st.header("Index documents")

    uploaded_files = st.file_uploader(
        "Upload PDF quarterly reports", type="pdf", accept_multiple_files=True
    )
    if uploaded_files:
        config.DATA_DIR.mkdir(exist_ok=True)
        for f in uploaded_files:
            dest = config.DATA_DIR / f.name
            with open(dest, "wb") as out:
                out.write(f.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to {config.DATA_DIR}")

    existing_pdfs = sorted(config.DATA_DIR.glob("*.pdf")) if config.DATA_DIR.exists() else []
    st.write(f"**Files currently in `data/`:** {len(existing_pdfs)}")
    if existing_pdfs:
        st.write(", ".join(p.name for p in existing_pdfs))

    col1, col2 = st.columns(2)
    with col1:
        index_clicked = st.button("Index Documents", type="primary", disabled=not existing_pdfs)
    with col2:
        rebuild_clicked = st.button("Clear / Rebuild Index", help="Deletes the existing collection and re-indexes everything from scratch.")

    if index_clicked or rebuild_clicked:
        progress_area = st.empty()
        log_lines = []

        def progress_callback(stage, detail):
            log_lines.append(f"**{stage}:** {detail}")
            progress_area.markdown("\n\n".join(log_lines[-8:]))  # show last 8 lines

        try:
            with st.spinner("Indexing... this can take a while on CPU, especially the embedding step."):
                summary = ingest.index_directory(
                    rebuild=rebuild_clicked,
                    progress_callback=progress_callback,
                )
            st.success(
                f"{summary['files']} files processed, {summary['chunks_new']} new chunks stored "
                f"({summary['chunks_skipped']} already indexed, {summary['collection_count']} total in collection)."
            )
        except OllamaError as e:
            st.error("OLLAMA ERROR")
            st.code(str(e))
        except Exception as e:
            st.error(f"Indexing failed: {e}")

# ---------------------------------------------------------------------------
# QUESTION ANSWERING TAB
# ---------------------------------------------------------------------------
with tab_ask:
    st.header("Ask a question")

    try:
        _, collection = get_chroma_collection()
        chunk_count = collection.count()
    except Exception:
        chunk_count = 0

    if chunk_count == 0:
        st.warning("No documents indexed yet. Go to the Indexing tab first.")
    else:
        st.caption(f"{chunk_count} chunks indexed and searchable.")

    question = st.text_input("Question", placeholder="e.g. What was total revenue in the most recent quarter?")
    ask_clicked = st.button("Ask", type="primary", disabled=chunk_count == 0)

    if ask_clicked and question.strip():
        try:
            with st.spinner("Retrieving relevant chunks and generating an answer... (CPU inference can take 1–3 minutes)"):
                t0 = time.time()
                result = graph.ask(question)
                total_time = time.time() - t0

            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Sources")
            if result["sources"]:
                for s in result["sources"]:
                    st.write(f"- **{s['file']}** — Page {s['page']}")
            else:
                st.write("(none — no relevant chunks were retrieved)")

            timing_col1, timing_col2, timing_col3 = st.columns(3)
            timing_col1.metric("Retrieval", f"{result['retrieval_time']:.2f}s")
            timing_col2.metric("Generation", f"{result['generation_time']:.2f}s")
            timing_col3.metric("Total", f"{total_time:.2f}s")

            with st.expander(f"🔍 Show retrieved chunks ({len(result['chunks'])})"):
                for c in result["chunks"]:
                    st.markdown(f"**[{c['rank']}] {c['source']} — Page {c['page']}** (distance: {c['distance']:.3f})")
                    st.text(c["text"])
                    st.divider()

        except OllamaError as e:
            st.error("OLLAMA ERROR")
            st.code(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {e}")

    st.divider()
    st.subheader("Run all ten assignment questions")
    if st.button("Run all", disabled=chunk_count == 0):
        from assignment_questions import ASSIGNMENT_QUESTIONS, TRAP_QUESTION_INDEX
        for i, q in enumerate(ASSIGNMENT_QUESTIONS, start=1):
            is_trap = (i - 1) == TRAP_QUESTION_INDEX
            with st.expander(f"Q{i}{' (trap)' if is_trap else ''}: {q}", expanded=False):
                try:
                    with st.spinner("Running..."):
                        result = graph.ask(q)
                    st.write(result["answer"])
                    for s in result["sources"]:
                        st.caption(f"{s['file']} — Page {s['page']}")
                except OllamaError as e:
                    st.error(str(e))
