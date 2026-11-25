"""Trivial RAG stub used by the example config so the eval harness can be
smoke-tested without wiring a real retriever/generator."""


def answer_query(query: str) -> dict:
    return {
        "answer": "I don't know.",
        "retrieved": [],
    }
