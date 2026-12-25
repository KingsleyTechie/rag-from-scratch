"""The RAG pipeline: load, chunk, index, retrieve, generate."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from .generators import ExtractiveGenerator, LLMGenerator
from .retrievers import RETRIEVERS
from .text import Chunk, chunk_text, load_documents


@dataclass
class Answer:
    question: str
    answer: str
    sources: list

    def __str__(self):
        lines = [self.answer, "", "Sources:"]
        lines += [f"  [{i}] {c.source} (score {s:.3f})" for i, (c, s) in enumerate(self.sources, 1)]
        return "\n".join(lines)


class RAGPipeline:
    def __init__(self, retriever="hybrid", generator=None, chunk_words=120, top_k=4):
        self.retriever = RETRIEVERS[retriever]() if isinstance(retriever, str) else retriever
        self.generator = generator or ExtractiveGenerator()
        self.chunk_words = chunk_words
        self.top_k = top_k
        self.chunks: list[Chunk] = []

    def add_texts(self, docs: list[tuple[str, str]]):
        for source, text in docs:
            self.chunks.extend(chunk_text(text, source, self.chunk_words, start_id=len(self.chunks)))
        self.retriever.index(self.chunks)
        return self

    def add_folder(self, folder):
        return self.add_texts(load_documents(folder))

    def retrieve(self, question, k=None):
        return self.retriever.search(question, k or self.top_k)

    def ask(self, question, k=None) -> Answer:
        results = self.retrieve(question, k)
        return Answer(question, self.generator.generate(question, results), results)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "RAGPipeline":
        with open(path, "rb") as f:
            return pickle.load(f)


def evaluate_retrieval(pipeline: RAGPipeline, qa_pairs, k=3) -> dict:
    """qa_pairs: list of (question, expected_source). Returns recall@k and MRR."""
    hits, rr = 0, 0.0
    for question, expected in qa_pairs:
        sources = [c.source for c, _ in pipeline.retrieve(question, k)]
        if expected in sources:
            hits += 1
            rr += 1 / (sources.index(expected) + 1)
    n = len(qa_pairs)
    return {f"recall@{k}": hits / n, "mrr": rr / n}


__all__ = ["RAGPipeline", "Answer", "evaluate_retrieval", "LLMGenerator", "ExtractiveGenerator", "Path"]
