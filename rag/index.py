"""Load the committed RAG index and provide BM25 / vector / RRF retrieval."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

logger = logging.getLogger("rag.index")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "many",
    "may",
    "might",
    "of",
    "on",
    "or",
    "our",
    "shall",
    "should",
    "that",
    "the",
    "their",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
}


def stem(token: str) -> str:
    token = token.lower().strip()
    if not token or token in _STOPWORDS:
        return ""
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 4 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [
        stem(match.group(0))
        for match in _TOKEN_RE.finditer((text or "").lower())
        if stem(match.group(0))
    ]


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    source: str
    page: int
    section: str
    kind: str
    header: str
    content: str
    text: str
    word_count: int

    @property
    def citation_label(self) -> str:
        return f"{self.source}, p.{self.page}, {self.section}"


class BM25:
    """Small, dependency-free BM25Okapi implementation."""

    def __init__(
        self,
        documents: Sequence[Sequence[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = [list(document) for document in documents]
        self.k1 = k1
        self.b = b
        self.doc_count = len(self.documents)
        self.doc_lengths = [len(document) for document in self.documents]
        self.avg_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )
        self.term_frequencies = [Counter(document) for document in self.documents]
        document_frequency: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        self.idf = {
            term: math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def scores(self, query_tokens: Sequence[str]) -> list[float]:
        if not query_tokens or not self.doc_count:
            return [0.0] * self.doc_count
        scores: list[float] = []
        for index, frequencies in enumerate(self.term_frequencies):
            length = self.doc_lengths[index] or 1
            score = 0.0
            for term in query_tokens:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                numerator = frequency * (self.k1 + 1.0)
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / (self.avg_length or 1.0)
                )
                score += self.idf.get(term, 0.0) * numerator / denominator
            scores.append(score)
        return scores

    def ranking(self, query: str, top_k: int = 20) -> list[int]:
        query_tokens = tokenize(query)
        scores = self.scores(query_tokens)
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        return [index for index in order[:top_k] if scores[index] > 0]


@dataclass
class RagIndex:
    chunks: list[Chunk]
    vectors: np.ndarray
    manifest: dict[str, Any]
    bm25: BM25

    @property
    def chunk_hash(self) -> str:
        return str(self.manifest.get("chunk_hash", ""))

    @classmethod
    def load(cls, index_dir: Path) -> "RagIndex":
        chunks_path = index_dir / "chunks.json"
        vectors_path = index_dir / "vectors.npy"
        manifest_path = index_dir / "manifest.json"
        missing = [
            str(path)
            for path in (chunks_path, vectors_path, manifest_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(f"RAG index is missing: {', '.join(missing)}")

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                id=str(item["id"]),
                document_id=str(item["document_id"]),
                source=str(item["source"]),
                page=int(item["page"]),
                section=str(item["section"]),
                kind=str(item["kind"]),
                header=str(item["header"]),
                content=str(item["content"]),
                text=str(item["text"]),
                word_count=int(item["word_count"]),
            )
            for item in raw_chunks
        ]
        vectors = np.load(vectors_path, allow_pickle=False)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(
                f"vector shape {vectors.shape} does not match {len(chunks)} chunks"
            )
        if vectors.shape[1] != int(manifest.get("embedding_dim", vectors.shape[1])):
            raise ValueError("vector dimension does not match manifest")
        if not np.isfinite(vectors).all():
            raise ValueError("index contains non-finite vectors")
        # The ingest step normalises vectors, but re-normalise defensively so a
        # hand-edited vectors.npy cannot silently break cosine similarity.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = (vectors / norms).astype(np.float32)
        bm25 = BM25([tokenize(chunk.text) for chunk in chunks])
        logger.info(
            "loaded RAG index: %s chunks, %s dims, hash=%s",
            len(chunks),
            vectors.shape[1],
            str(manifest.get("chunk_hash", ""))[:12],
        )
        return cls(chunks=chunks, vectors=vectors, manifest=manifest, bm25=bm25)

    def vector_scores(self, query_vector: Sequence[float]) -> np.ndarray:
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"query vector has {vector.shape[0]} dims, index expects "
                f"{self.vectors.shape[1]}"
            )
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return self.vectors @ (vector / norm)

    def vector_ranking(self, query_vector: Sequence[float], top_k: int = 20) -> list[int]:
        scores = self.vector_scores(query_vector)
        order = np.argsort(-scores)[:top_k]
        return [int(index) for index in order]

    def bm25_ranking(self, query: str, top_k: int = 20) -> list[int]:
        return self.bm25.ranking(query, top_k=top_k)

    @staticmethod
    def rrf_fuse(rankings: Iterable[Sequence[int]], top_k: int, k: int = 60) -> list[int]:
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, index in enumerate(ranking, start=1):
                scores[int(index)] = scores.get(int(index), 0.0) + 1.0 / (k + rank)
        order = sorted(scores, key=lambda index: scores[index], reverse=True)
        return order[:top_k]

    def pages(self, indices: Iterable[int]) -> set[int]:
        return {self.chunks[index].page for index in indices}

    def by_indices(self, indices: Iterable[int]) -> list[Chunk]:
        return [self.chunks[index] for index in indices]
