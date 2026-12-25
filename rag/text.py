"""Tokenisation, document loading and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most my
myself no nor not now of off on once only or other our ours ourselves out over own same she should so
some such than that the their theirs them themselves then there these they this those through to too
under until up very was we were what when where which while who whom why will with you your yours
yourself yourselves would also may must shall
""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def stem(word: str) -> str:
    """A tiny suffix stripper, good enough for retrieval."""
    for suffix in ("ingly", "edly", "ing", "ies", "ied", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return word[: -len(suffix)] + "y"
            return word[: -len(suffix)]
    return word


def tokenize(text: str, remove_stopwords=True) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in SENT_RE.split(text) if s.strip()]


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def chunk_text(text: str, source: str, max_words=120, overlap_sentences=1, start_id=0) -> list[Chunk]:
    """Group sentences into chunks of about max_words, overlapping by whole sentences."""
    chunks, current, count = [], [], 0
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    heading = ""
    def flush():
        if current:
            body = " ".join(current)
            text_out = f"{heading}: {body}" if heading else body
            chunks.append(Chunk(start_id + len(chunks), text_out, source, {"section": heading}))

    for para in paragraphs:
        if para.lstrip().startswith("#"):
            flush()  # a new section always starts a new chunk
            current, count = [], 0
            heading = para.strip().lstrip("#").strip()
            continue
        for sent in split_sentences(para):
            words = len(sent.split())
            if current and count + words > max_words:
                flush()
                current = current[-overlap_sentences:] if overlap_sentences else []
                count = sum(len(s.split()) for s in current)
            current.append(sent)
            count += words
    flush()
    return chunks


def load_documents(folder: str | Path, patterns=("*.txt", "*.md")) -> list[tuple[str, str]]:
    folder = Path(folder)
    docs = []
    for pattern in patterns:
        for path in sorted(folder.rglob(pattern)):
            docs.append((str(path.relative_to(folder)), path.read_text(encoding="utf-8", errors="ignore")))
    return docs
