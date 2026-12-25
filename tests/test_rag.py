from pathlib import Path

import pytest

from rag import BM25Retriever, HybridRetriever, RAGPipeline, TfidfRetriever, evaluate_retrieval
from rag.__main__ import main
from rag.generators import LLMGenerator
from rag.text import chunk_text, tokenize

DOCS = Path(__file__).resolve().parent.parent / "docs"

QA = [
    ("How many days of paid annual leave do staff get?", "employee_handbook.md"),
    ("How long is the probation period?", "employee_handbook.md"),
    ("Can drivers work remotely?", "employee_handbook.md"),
    ("What happens after two failed delivery attempts?", "delivery_operations.md"),
    ("When are vehicles inspected?", "delivery_operations.md"),
    ("How are fragile parcels handled?", "delivery_operations.md"),
    ("How long do refunds take?", "customer_support.md"),
    ("What does a tracking code start with?", "customer_support.md"),
    ("When is a complaint escalated?", "customer_support.md"),
]


def test_tokenize_and_stem():
    assert tokenize("The drivers are delivering parcels") == ["driver", "deliver", "parcel"]


def test_chunking_respects_size():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_text(text, "x", max_words=30)
    assert len(chunks) > 5
    assert all(len(c.text.split()) <= 40 for c in chunks)


@pytest.mark.parametrize("retriever", [BM25Retriever(), TfidfRetriever(), HybridRetriever()])
def test_retrieval_quality(retriever):
    rag = RAGPipeline(retriever, chunk_words=60).add_folder(DOCS)
    scores = evaluate_retrieval(rag, QA, k=3)
    assert scores["recall@3"] >= 0.88


def test_extractive_answers():
    rag = RAGPipeline("hybrid", chunk_words=60).add_folder(DOCS)
    assert "20 working days" in rag.ask("How many days of paid annual leave do staff get?").answer
    assert "BPL" in rag.ask("What does the tracking code start with?").answer


def test_save_and_load(tmp_path):
    rag = RAGPipeline("bm25").add_folder(DOCS)
    rag.save(tmp_path / "index.pkl")
    loaded = RAGPipeline.load(tmp_path / "index.pkl")
    assert len(loaded.chunks) == len(rag.chunks)


def test_llm_prompt_contains_context():
    rag = RAGPipeline("bm25").add_folder(DOCS)
    results = rag.retrieve("refund")
    messages = LLMGenerator(api_key="x").build_messages("How do refunds work?", results)
    assert "[1]" in messages[1]["content"] and "refund" in messages[1]["content"].lower()


def test_cli(capsys):
    assert main(["ask", str(DOCS), "What are the support hours?"]) == 0
    assert "7:00 am" in capsys.readouterr().out
