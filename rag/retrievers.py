"""BM25, TF IDF and hybrid retrieval, written from scratch."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .text import Chunk, tokenize


class BM25Retriever:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def index(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        self.postings = defaultdict(list)
        for i, tf in enumerate(self.tf):
            for term in tf:
                self.postings[term].append(i)
        return self

    def scores(self, query: str) -> dict[int, float]:
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings[term]:
                f = self.tf[i][term]
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * f * (self.k1 + 1) / denom
        return scores

    def search(self, query: str, k=5) -> list[tuple[Chunk, float]]:
        ranked = sorted(self.scores(query).items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(self.chunks[i], s) for i, s in ranked]


class TfidfRetriever:
    """Cosine similarity over sublinear TF IDF vectors, including word bigrams."""

    @staticmethod
    def _terms(text):
        tokens = tokenize(text)
        return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]

    def index(self, chunks: list[Chunk]):
        self.chunks = chunks
        term_lists = [self._terms(c.text) for c in chunks]
        df = Counter()
        for terms in term_lists:
            df.update(set(terms))
        n = len(chunks)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vectors = [self._vector(terms) for terms in term_lists]
        return self

    def _vector(self, terms):
        tf = Counter(terms)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k=5):
        q = self._vector(self._terms(query))
        sims = []
        for i, vec in enumerate(self.vectors):
            s = sum(w * vec.get(t, 0.0) for t, w in q.items())
            if s > 0:
                sims.append((i, s))
        sims.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[i], s) for i, s in sims[:k]]


class HybridRetriever:
    """Reciprocal rank fusion of BM25 and TF IDF results."""

    def __init__(self, rrf_k=60):
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever()
        self.tfidf = TfidfRetriever()

    def index(self, chunks):
        self.chunks = chunks
        self.bm25.index(chunks)
        self.tfidf.index(chunks)
        return self

    def search(self, query, k=5):
        fused = defaultdict(float)
        for retriever in (self.bm25, self.tfidf):
            for rank, (chunk, _) in enumerate(retriever.search(query, k=k * 3)):
                fused[chunk.id] += 1 / (self.rrf_k + rank + 1)
        by_id = {c.id: c for c in self.chunks}
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(by_id[i], s) for i, s in ranked]


RETRIEVERS = {"bm25": BM25Retriever, "tfidf": TfidfRetriever, "hybrid": HybridRetriever}
