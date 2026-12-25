"""Retrieval augmented generation from scratch, with zero dependencies."""

from .generators import ExtractiveGenerator, LLMGenerator
from .pipeline import Answer, RAGPipeline, evaluate_retrieval
from .retrievers import BM25Retriever, HybridRetriever, TfidfRetriever

__all__ = ["RAGPipeline", "Answer", "evaluate_retrieval", "BM25Retriever", "TfidfRetriever",
           "HybridRetriever", "ExtractiveGenerator", "LLMGenerator"]
__version__ = "1.0.0"
