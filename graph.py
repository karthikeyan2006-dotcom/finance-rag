"""
LangGraph orchestration for the RAG workflow.

Deliberately simple per the assignment brief: no agents, no autonomous loops,
no tool-calling. Just:

    START -> retrieve -> validate -> generate -> END

The 'validate' node is the "small validation/refusal node" the instructions
allow: if retrieval comes back empty, short-circuit straight to the honest
refusal message instead of calling the LLM at all (saves a slow CPU generation
call and guarantees the refusal wording is exact).
"""
import time
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END

import config
import ollama_client
import rag


class RAGState(TypedDict):
    question: str
    top_k: int
    chunks: list
    retrieval_time: float
    generation_time: float
    answer: Optional[str]
    sources: list
    skip_generation: bool


def retrieve_node(state: RAGState) -> RAGState:
    t0 = time.time()
    chunks = rag.retrieve(state["question"], top_k=state.get("top_k"))
    state["chunks"] = chunks
    state["retrieval_time"] = time.time() - t0
    state["sources"] = rag.format_sources(chunks)
    return state


def validate_node(state: RAGState) -> RAGState:
    """Short-circuit to refusal if nothing was retrieved -- no point calling the LLM."""
    state["skip_generation"] = len(state["chunks"]) == 0
    return state


def generate_node(state: RAGState) -> RAGState:
    if state["skip_generation"]:
        state["answer"] = "The information is not available in the uploaded documents."
        state["generation_time"] = 0.0
        return state

    prompt = rag.build_prompt(state["question"], state["chunks"])
    answer_text, gen_time = ollama_client.generate(
        prompt=prompt,
        system=config.SYSTEM_PROMPT,
    )
    state["answer"] = answer_text
    state["generation_time"] = gen_time
    return state


def build_graph():
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("validate", validate_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "validate")
    workflow.add_edge("validate", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def ask(question: str, top_k: int = None) -> dict:
    """Public entry point used by app.py and the test runner."""
    graph = get_graph()
    initial_state: RAGState = {
        "question": question,
        "top_k": top_k or config.TOP_K,
        "chunks": [],
        "retrieval_time": 0.0,
        "generation_time": 0.0,
        "answer": None,
        "sources": [],
        "skip_generation": False,
    }
    final_state = graph.invoke(initial_state)
    return {
        "answer": final_state["answer"],
        "sources": final_state["sources"],
        "chunks": final_state["chunks"],
        "retrieval_time": final_state["retrieval_time"],
        "generation_time": final_state["generation_time"],
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What was total revenue in the most recent quarter?"
    print(f"Q: {q}\n")
    result = ask(q)
    print(f"A: {result['answer']}\n")
    print("Sources:")
    for s in result["sources"]:
        print(f"  - {s['file']} — Page {s['page']}")
    print(f"\nRetrieval: {result['retrieval_time']:.2f}s | Generation: {result['generation_time']:.2f}s")
