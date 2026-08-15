"""
Ingestion pipeline: PDF -> page-aware text -> chunks -> Ollama embeddings ->
persistent ChromaDB.

Run standalone:
    python ingest.py                 # index everything in data/
    python ingest.py --rebuild       # wipe and re-index from scratch
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config
import ollama_client
from ollama_client import OllamaError


def extract_pages(pdf_path: Path) -> list[dict]:
    """Return [{'page': 1, 'text': '...'}, ...] for a PDF, 1-indexed pages."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page": i + 1, "text": text})
    return pages


def deterministic_chunk_id(filename: str, page: int, chunk_text: str) -> str:
    """SHA256(filename + page + text) so re-indexing never duplicates vectors."""
    h = hashlib.sha256()
    h.update(filename.encode("utf-8"))
    h.update(str(page).encode("utf-8"))
    h.update(chunk_text.encode("utf-8"))
    return h.hexdigest()


def chunk_document(pdf_path: Path) -> list[dict]:
    """
    Page-aware chunking: split each page's text independently so a chunk
    never spans two pages and can never be mislabeled with the wrong page
    number. Returns a list of dicts with text + metadata, ready for Chroma.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    filename = pdf_path.name
    chunks = []
    for page_data in extract_pages(pdf_path):
        page_num = page_data["page"]
        text = page_data["text"].strip()
        if not text:
            continue  # skip blank pages rather than indexing empty chunks
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if not piece:
                continue
            chunk_id = deterministic_chunk_id(filename, page_num, piece)
            chunks.append({
                "id": chunk_id,
                "text": piece,
                "metadata": {
                    "source": filename,
                    "page": page_num,
                    "chunk_id": chunk_id,
                },
            })
    return chunks


def get_chroma_collection(persist_directory: str = None):
    persist_directory = persist_directory or str(config.CHROMA_DIR)
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_or_create_collection(name=config.COLLECTION_NAME)
    return client, collection


def index_directory(data_dir: Path = None, rebuild: bool = False, progress_callback=None):
    """
    Index every PDF in data_dir into the persistent Chroma collection.
    progress_callback(stage:str, detail:str) is called for UI progress, if given.
    Returns a summary dict: files, pages, chunks_total, chunks_new, chunks_skipped.
    """
    data_dir = data_dir or config.DATA_DIR
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in {data_dir}")

    def report(stage, detail=""):
        if progress_callback:
            progress_callback(stage, detail)
        else:
            print(f"[{stage}] {detail}")

    # Startup checks before doing any real work -- fail fast with a clear message.
    report("Ollama check", "verifying server + embedding model...")
    ollama_client.check_ollama_reachable()
    ollama_client.check_model_exists(config.EMBEDDING_MODEL)
    ollama_client.test_embedding()
    report("Ollama check", "OK")

    client, collection = get_chroma_collection()
    if rebuild:
        report("ChromaDB", "rebuild requested -- deleting existing collection")
        client.delete_collection(config.COLLECTION_NAME)
        collection = client.get_or_create_collection(name=config.COLLECTION_NAME)

    total_pages = 0
    all_chunks = []
    for pdf_path in pdf_files:
        report("PDF extraction", pdf_path.name)
        pages = extract_pages(pdf_path)
        total_pages += len(pages)
        report("Chunking", f"{pdf_path.name}: {len(pages)} pages")
        chunks = chunk_document(pdf_path)
        all_chunks.extend(chunks)
        report("Chunking", f"{pdf_path.name}: {len(chunks)} chunks")

    # Deduplicate against what's already in the collection (deterministic IDs
    # make this exact, not heuristic).
    existing_ids = set(collection.get(include=[])["ids"]) if collection.count() > 0 else set()
    new_chunks = [c for c in all_chunks if c["id"] not in existing_ids]
    skipped = len(all_chunks) - len(new_chunks)

    if new_chunks:
        report("Embedding", f"generating embeddings for {len(new_chunks)} new chunks (this may take a while on CPU)")
        texts = [c["text"] for c in new_chunks]
        t0 = time.time()
        vectors = ollama_client.get_embeddings(texts)
        report("Embedding", f"done in {time.time() - t0:.1f}s")

        report("ChromaDB", f"inserting {len(new_chunks)} chunks")
        collection.add(
            ids=[c["id"] for c in new_chunks],
            embeddings=vectors,
            documents=[c["text"] for c in new_chunks],
            metadatas=[c["metadata"] for c in new_chunks],
        )
    else:
        report("ChromaDB", "no new chunks -- all already indexed")

    summary = {
        "files": len(pdf_files),
        "pages": total_pages,
        "chunks_total": len(all_chunks),
        "chunks_new": len(new_chunks),
        "chunks_skipped": skipped,
        "collection_count": collection.count(),
    }
    report("Done", str(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="wipe and re-index from scratch")
    parser.add_argument("--dry-run", action="store_true", help="extract + chunk only, skip Ollama/Chroma (for testing without Ollama installed)")
    args = parser.parse_args()

    if args.dry_run:
        pdf_files = sorted(config.DATA_DIR.glob("*.pdf"))
        if not pdf_files:
            print(f"No PDFs found in {config.DATA_DIR}")
            sys.exit(1)
        print(f"Found {len(pdf_files)} PDF(s) in {config.DATA_DIR}\n")
        total_pages = 0
        total_chunks = 0
        for pdf_path in pdf_files:
            pages = extract_pages(pdf_path)
            chunks = chunk_document(pdf_path)
            total_pages += len(pages)
            total_chunks += len(chunks)
            print(f"{pdf_path.name}")
            print(f"  pages:  {len(pages)}")
            print(f"  chunks: {len(chunks)}")
            if chunks:
                sample = chunks[0]
                print(f"  sample metadata: {sample['metadata']}")
                print(f"  sample text (first 150 chars): {sample['text'][:150]!r}")
            print()
        print(f"TOTAL: {len(pdf_files)} files, {total_pages} pages, {total_chunks} chunks")
    else:
        try:
            summary = index_directory(rebuild=args.rebuild)
            print("\nIndexing complete:")
            for k, v in summary.items():
                print(f"  {k}: {v}")
        except OllamaError as e:
            print(f"\nOLLAMA ERROR\n\n{e}")
            sys.exit(1)
