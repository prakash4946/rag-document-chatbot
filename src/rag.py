"""Retrieval-augmented generation pipeline, grounded and extractive.

Pipeline: sentence-aware chunking with overlap -> TF-IDF vector store
(cosine search; a hashing-embedding store is also provided) ->
extractive answer composition that quotes retrieved sentences and
cites chunk ids.  No LLM is called in the demo: an optional LLM
interface is defined and clearly labelled as unused, and every answer
sentence is copied verbatim from a retrieved chunk so grounding can be
verified mechanically.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"[^.!?]+[.!?]")
MAX_DIM = 8192
MAX_K = 100
MAX_DOCUMENT_CHARS = 200_000
MAX_CHUNKS = 10_000
MAX_QUERY_CHARS = 10_000


def _validate_dim(dim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or not 1 <= dim <= MAX_DIM:
        raise ValueError(f"dim must be an int in [1, {MAX_DIM}]")
    return dim


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an int in [1, {MAX_K}]")
    return k


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be a string of at most {MAX_QUERY_CHARS} chars")
    return query


def _validate_chunks(chunks: list) -> list:
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"too many chunks (limit {MAX_CHUNKS})")
    for c in chunks:
        if len(c.text) > MAX_DOCUMENT_CHARS:
            raise ValueError(f"chunk text too large (limit {MAX_DOCUMENT_CHARS} chars)")
    return chunks


STOPWORDS = set(
    "a an the is are was were do does did how what when where who which "
    "many much can should must of to in for on at by with from".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def chunk_document(doc_id: str, text: str, max_sentences: int = 2,
                   overlap: int = 1) -> list[Chunk]:
    """Split a document into overlapping sentence-window chunks."""
    if not isinstance(text, str) or len(text) > MAX_DOCUMENT_CHARS:
        raise ValueError(
            f"document must be a string of at most {MAX_DOCUMENT_CHARS} chars")
    if isinstance(max_sentences, bool) or not isinstance(max_sentences, int) \
            or not 1 <= max_sentences <= 100:
        raise ValueError("max_sentences must be an int in [1, 100]")
    if isinstance(overlap, bool) or not isinstance(overlap, int) \
            or not 0 <= overlap < max_sentences:
        raise ValueError("overlap must be an int in [0, max_sentences)")
    sentences = [s.strip() for s in _SENTENCE.findall(text) if s.strip()]
    if not sentences:
        return [Chunk(f"{doc_id}#0", doc_id, text.strip())]
    chunks, step = [], max(1, max_sentences - overlap)
    for start in range(0, len(sentences), step):
        window = sentences[start:start + max_sentences]
        chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, " ".join(window)))
        if start + max_sentences >= len(sentences):
            break
    return chunks


class TfidfVectorStore:
    """In-memory TF-IDF store with cosine similarity search."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = _validate_chunks(list(chunks))
        docs = [content_tokens(c.text) for c in chunks]
        self.vocab = sorted({t for d in docs for t in d})
        self.index = {t: i for i, t in enumerate(self.vocab)}
        df = np.zeros(len(self.vocab))
        for d in docs:
            for t in set(d):
                df[self.index[t]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1.0
        self.matrix = np.vstack([self._vectorise(d) for d in docs]) \
            if docs else np.zeros((0, len(self.vocab)))

    def _vectorise(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab))
        for term, count in Counter(tokens).items():
            if term in self.index:
                vec[self.index[term]] = (1 + math.log(count)) * self.idf[self.index[term]]
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        k = _validate_k(k)
        _validate_query(query)
        if not self.chunks:
            return []
        q = self._vectorise(content_tokens(query))
        if not np.any(q):
            return []
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order
                if scores[i] > 0]


class HashingVectorStore:
    """Alternative store: signed feature-hashing embeddings, cosine search.

    Included to show the embedding-store interface without downloading
    a neural embedding model; hashing embeddings capture lexical
    overlap only and are weaker than TF-IDF here.
    """

    def __init__(self, chunks: list[Chunk], dim: int = 256):
        self.chunks = _validate_chunks(list(chunks))
        self.dim = _validate_dim(dim)
        self.matrix = (np.vstack([self._embed(c.text) for c in self.chunks])
                       if self.chunks else np.zeros((0, self.dim)))

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim)
        for term in content_tokens(text):
            digest = hashlib.md5(term.encode(), usedforsecurity=False).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            vec[bucket] += 1.0 if digest[4] % 2 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        k = _validate_k(k)
        _validate_query(query)
        if not self.chunks:
            return []
        q = self._embed(query)
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order
                if scores[i] > 0]


class OptionalLLMInterface:
    """Interface for an optional LLM generation step.

    NOT USED in the demo and no LLM is called anywhere in this
    project.  A real deployment could pass retrieved chunks plus the
    question to an LLM here; answers in this repo are extractive so
    that grounding is verifiable.
    """

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        raise NotImplementedError(
            "No LLM configured; demo answers are extractive by design.")


class RagChatbot:
    def __init__(self, documents, store_cls=TfidfVectorStore,
                 min_score: float = 0.05):
        documents = list(documents)
        if len(documents) > MAX_CHUNKS:
            raise ValueError(f"too many documents (limit {MAX_CHUNKS})")
        if not math.isfinite(min_score) or not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be finite and in [0, 1]")
        self.chunks: list[Chunk] = []
        for doc in documents:
            self.chunks.extend(chunk_document(doc.doc_id, doc.text))
            if len(self.chunks) > MAX_CHUNKS:
                raise ValueError(f"too many chunks (limit {MAX_CHUNKS})")
        self.store = store_cls(self.chunks)
        self.min_score = min_score
        self.llm = OptionalLLMInterface()  # labelled unused; never called

    def answer(self, question: str, k: int = 3) -> dict:
        k = _validate_k(k)
        _validate_query(question)
        hits = self.store.search(question, k=k)
        if not hits or hits[0][1] < self.min_score:
            return {"answer": "I don't have information about that in the "
                              "provided documents.",
                    "citations": [], "retrieved": [], "grounded": True}
        q_terms = set(content_tokens(question))
        # Pick the single most question-relevant sentence from the top
        # chunks, quoted verbatim with its chunk citation.
        best_sentence, best_chunk, best_overlap = "", None, -1
        for chunk, _score in hits:
            for sentence in _SENTENCE.findall(chunk.text):
                sentence = sentence.strip()
                overlap = len(q_terms & set(content_tokens(sentence)))
                if overlap > best_overlap:
                    best_sentence, best_chunk, best_overlap = sentence, chunk, overlap
        return {
            "answer": f"{best_sentence} [{best_chunk.chunk_id}]",
            "citations": [best_chunk.chunk_id],
            "retrieved": [{"chunk_id": c.chunk_id, "doc_id": c.doc_id,
                           "score": round(s, 4)} for c, s in hits],
            "grounded": best_sentence in best_chunk.text,
        }
