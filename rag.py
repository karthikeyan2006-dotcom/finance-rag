"""
Retrieval + prompt construction. This module has no LangGraph dependency --
graph.py wires these functions into nodes. Kept separate so retrieval can be
tested and debugged on its own (assignment section 8: "print the top 8 chunks
... DO NOT involve Qwen yet").
"""
import config
import ollama_client
from ingest import get_chroma_collection


def embed_query(question: str) -> list[float]:
    vectors = ollama_client.get_embeddings([question])
    return vectors[0]


def retrieve(question: str, top_k: int = None) -> list[dict]:
    """
    Retrieve the top_k most relevant chunks for a question.
    Returns a list of dicts: rank, text, source, page, distance.
    """
    top_k = top_k or config.TOP_K
    _, collection = get_chroma_collection()
    if collection.count() == 0:
        return []

    query_vector = embed_query(question)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
    )

    chunks = []
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        chunks.append({
            "rank": rank,
            "id": cid,
            "text": doc,
            "source": meta.get("source"),
            "page": meta.get("page"),
            "distance": dist,
        })
    return chunks


def _truncate_for_prompt(text: str, max_chars: int = None) -> str:
    max_chars = max_chars or config.MAX_CHUNK_CHARS_IN_PROMPT
    text = text.strip()
    if len(text) <= max_chars:
        return text
    trimmed = text[:max_chars].rsplit(" ", 1)[0]
    return f"{trimmed}..."


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Assemble the grounded prompt from retrieved chunks."""
    if not chunks:
        context_block = "(no relevant chunks were retrieved)"
    else:
        parts = []
        for c in chunks:
            chunk_text = _truncate_for_prompt(c["text"])
            parts.append(f"[Source: {c['source']}, Page {c['page']}]\n{chunk_text}")
        context_block = "\n\n---\n\n".join(parts)

    prompt = f"""CONTEXT:
{context_block}

QUESTION:
{question}

Answer the question using only the CONTEXT above. If the answer is not in the \
context, reply exactly: "The information is not available in the uploaded documents."
"""
    return prompt


def format_sources(chunks: list[dict]) -> list[dict]:
    """De-duplicated, sorted list of {source, page} actually used for the answer."""
    seen = set()
    sources = []
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"file": c["source"], "page": c["page"]})
    sources.sort(key=lambda s: (s["file"], s["page"]))
    return sources


def answer_question(question: str, top_k: int = None) -> dict:
    """
    Full retrieve -> generate flow, without LangGraph (used by graph.py's nodes
    and directly by tests). Returns answer, sources, retrieved chunks, timings.
    """
    import time

    t0 = time.time()
    chunks = retrieve(question, top_k=top_k)
    retrieval_time = time.time() - t0

    if not chunks:
        return {
            "answer": "The information is not available in the uploaded documents.",
            "sources": [],
            "chunks": [],
            "retrieval_time": retrieval_time,
            "generation_time": 0.0,
        }

    prompt = build_prompt(question, chunks)
    answer_text, generation_time = ollama_client.generate(
        prompt=prompt,
        system=config.SYSTEM_PROMPT,
    )

    return {
        "answer": answer_text,
        "sources": format_sources(chunks),
        "chunks": chunks,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
    }
