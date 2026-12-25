"""Answer generation.

ExtractiveGenerator works offline: it picks the sentences from the retrieved
chunks that best match the question. LLMGenerator sends the retrieved context
to any OpenAI compatible chat endpoint (OpenAI, Groq, Together, a local Ollama
server and so on) using only the standard library.
"""

from __future__ import annotations

import json
import os
import urllib.request

from .text import split_sentences, tokenize

PROMPT = """Answer the question using only the context below. If the answer is not in the context,
say you do not know. Cite sources in square brackets like [1].

Context:
{context}

Question: {question}
Answer:"""


def format_context(results) -> str:
    return "\n\n".join(f"[{i}] ({chunk.source}) {chunk.text}" for i, (chunk, _) in enumerate(results, 1))


class ExtractiveGenerator:
    def __init__(self, max_sentences=2):
        self.max_sentences = max_sentences

    def generate(self, question: str, results) -> str:
        if not results:
            return "I could not find anything relevant in the documents."
        q = set(tokenize(question))
        candidates = []
        for rank, (chunk, _) in enumerate(results, 1):
            for pos, sent in enumerate(split_sentences(chunk.text)):
                tokens = tokenize(sent)
                if not tokens:
                    continue
                overlap = len(q & set(tokens))
                score = overlap / (len(q) or 1) + 0.15 / rank - 0.01 * pos
                candidates.append((score, rank, sent))
        candidates.sort(key=lambda c: c[0], reverse=True)
        best = [c for c in candidates[: self.max_sentences] if c[0] > 0.1]
        if not best:
            return "I could not find a clear answer in the documents."
        return " ".join(f"{sent} [{rank}]" for _, rank, sent in best)


class LLMGenerator:
    def __init__(self, model=None, base_url=None, api_key=None, temperature=0.0, timeout=60):
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.temperature = temperature
        self.timeout = timeout

    def build_messages(self, question, results):
        return [
            {"role": "system", "content": "You are a precise assistant that answers from provided context."},
            {"role": "user", "content": PROMPT.format(context=format_context(results), question=question)},
        ]

    def generate(self, question: str, results) -> str:
        body = json.dumps({"model": self.model, "messages": self.build_messages(question, results),
                           "temperature": self.temperature}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()
