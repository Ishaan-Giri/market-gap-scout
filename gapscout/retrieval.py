"""Hybrid retrieval: BM25 and dense vectors, rank fusion, cross-encoder rerank."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Chunk, Document

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# The library default of 256 passages at once needs several GB of memory.
EMBED_BATCH = 16


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_document(doc: Document, size: int = 120, overlap: int = 30) -> list[Chunk]:
    words = doc.text.split()
    chunks = []
    for i, start in enumerate(range(0, max(len(words), 1), size - overlap)):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append(Chunk(id=f"{doc.id}-{i}", competitor=doc.competitor,
                            source=doc.source, url=doc.url, text=" ".join(piece)))
        if start + size >= len(words):
            break
    return chunks


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over the rankings."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


class Models:
    """Loads the two ONNX models on first use (no PyTorch needed)."""

    def __init__(self, cache_dir):
        self.cache_dir = str(cache_dir)
        self._embedder = None
        self._reranker = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._embedder is None:
            from fastembed import TextEmbedding
            self._embedder = TextEmbedding(EMBED_MODEL, cache_dir=self.cache_dir)
        vectors = np.array(list(self._embedder.embed(texts, batch_size=EMBED_BATCH)),
                           dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=self.cache_dir)
        return list(self._reranker.rerank(query, texts))


class HybridIndex:
    def __init__(self, chunks: list[Chunk], models):
        self.chunks = chunks
        self.models = models
        if chunks:
            self.bm25 = BM25Okapi([tokenize(c.text) or [""] for c in chunks])
            self.vectors = models.embed([c.text for c in chunks])

    def _bm25_rank(self, query: str) -> list[int]:
        terms = tokenize(query)
        scores = self.bm25.get_scores(terms)
        wanted = set(terms)
        hits = [i for i, c in enumerate(self.chunks) if wanted & set(tokenize(c.text))]
        return sorted(hits, key=lambda i: -scores[i])

    def _dense_rank(self, query: str) -> list[int]:
        similarity = self.vectors @ self.models.embed([query])[0]
        return [int(i) for i in np.argsort(-similarity, kind="stable")]

    def search(self, query: str, k: int = 5, mode: str = "rerank", pool: int = 20) -> list[Chunk]:
        """mode: bm25, dense, hybrid (fused) or rerank (fused then reranked)."""
        if not self.chunks:
            return []
        if mode == "bm25":
            order = self._bm25_rank(query)
        elif mode == "dense":
            order = self._dense_rank(query)
        else:
            order = rrf([self._bm25_rank(query)[:pool], self._dense_rank(query)[:pool]])
        if mode == "rerank":
            candidates = order[:pool]
            scores = self.models.rerank(query, [self.chunks[i].text for i in candidates])
            order = [i for _, i in sorted(zip(scores, candidates), key=lambda p: -p[0])]
        return [self.chunks[i] for i in order[:k]]
