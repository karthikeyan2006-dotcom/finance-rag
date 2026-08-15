"""
Runs all ten assignment questions against the RAG system, prints answers,
sources, and response time. Use --chunks to also print retrieved chunks
(useful for debugging a bad answer -- assignment hint: check retrieval
before blaming the model).

Requires Ollama to be running with both models pulled, and the collection
to already be indexed (run ingest.py first).
"""
import argparse
import json
import sys
import time

import graph
from assignment_questions import ASSIGNMENT_QUESTIONS, TRAP_QUESTION_INDEX
from ollama_client import OllamaError


def run(show_chunks: bool = False, save_json: str = None):
    results = []
    print(f"Running {len(ASSIGNMENT_QUESTIONS)} assignment questions...\n")
    print("=" * 80)

    for i, question in enumerate(ASSIGNMENT_QUESTIONS, start=1):
        is_trap = (i - 1) == TRAP_QUESTION_INDEX
        label = " (TRAP QUESTION)" if is_trap else ""
        print(f"\nQ{i}{label}: {question}")
        t0 = time.time()
        try:
            result = graph.ask(question)
        except OllamaError as e:
            print(f"  OLLAMA ERROR: {e}")
            results.append({"question": question, "error": str(e)})
            continue
        total_time = time.time() - t0

        print(f"\nA{i}: {result['answer']}")
        print(f"\nSources:")
        if result["sources"]:
            for s in result["sources"]:
                print(f"  - {s['file']} — Page {s['page']}")
        else:
            print("  (none)")
        print(f"\nTiming: retrieval {result['retrieval_time']:.2f}s | "
              f"generation {result['generation_time']:.2f}s | total {total_time:.2f}s")

        if is_trap:
            refused = "not available" in result["answer"].lower()
            print(f"\nTrap check: {'PASS (correctly refused)' if refused else 'FAIL (did not refuse!)'}")

        if show_chunks:
            print(f"\nRetrieved chunks ({len(result['chunks'])}):")
            for c in result["chunks"]:
                preview = c["text"][:120].replace("\n", " ")
                print(f"  [{c['rank']}] {c['source']} p.{c['page']} (dist={c['distance']:.3f}): {preview}...")

        print("=" * 80)

        results.append({
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieval_time": result["retrieval_time"],
            "generation_time": result["generation_time"],
            "total_time": total_time,
            "is_trap": is_trap,
        })

    if save_json:
        with open(save_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {save_json}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", action="store_true", help="also print retrieved chunks")
    parser.add_argument("--save", type=str, default=None, help="save results to a JSON file")
    args = parser.parse_args()
    run(show_chunks=args.chunks, save_json=args.save)
