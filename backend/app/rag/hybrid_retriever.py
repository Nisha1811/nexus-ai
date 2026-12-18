"""Hybrid RAG engine: Dense TF-IDF/Cosine + Sparse BM25 + Reciprocal Rank Fusion + Reranking."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import numpy as np
from rank_bm25 import BM25Okapi

from app.rag.ingestion import TextChunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _ngrams(tokens: list[str]) -> list[str]:
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


@dataclass
class RetrievedChunk:
    chunk: TextChunk
    dense_score: float
    bm25_score: float
    rrf_score: float
    final_score: float


class HybridRetriever:
    """In-memory hybrid vector + BM25 retriever with RRF fusion and reranking."""

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        self._doc_registry: dict[str, dict] = {}
        self._bm25: BM25Okapi | None = None
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._tfidf_matrix: np.ndarray | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def documents(self) -> list[dict]:
        return list(self._doc_registry.values())

    def add_chunks(self, doc_id: str, filename: str, chunks: list[TextChunk]) -> None:
        """Index new document chunks and rebuild search indices."""
        if not chunks:
            return
        self._chunks.extend(chunks)
        self._doc_registry[doc_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "doc_type": "document",
            "chunk_count": len(chunks),
        }
        self._rebuild_indices()

    def clear(self) -> None:
        self._chunks.clear()
        self._doc_registry.clear()
        self._bm25 = None
        self._vocab.clear()
        self._idf = None
        self._tfidf_matrix = None

    def _rebuild_indices(self) -> None:
        corpus = [c.text for c in self._chunks]
        tokenized = [_tokenize(text) for text in corpus]
        self._bm25 = BM25Okapi(tokenized)

        # Build unigram + bigram TF-IDF matrix using pure NumPy
        docs_ngrams = [_ngrams(toks) for toks in tokenized]
        df: Counter[str] = Counter()
        for terms in docs_ngrams:
            df.update(set(terms))

        self._vocab = {term: i for i, term in enumerate(df.keys())}
        n_docs = len(docs_ngrams)
        n_terms = len(self._vocab)
        self._idf = np.zeros(n_terms, dtype=float)
        for term, idx in self._vocab.items():
            self._idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

        mat = np.zeros((n_docs, n_terms), dtype=float)
        for row_idx, terms in enumerate(docs_ngrams):
            counts = Counter(terms)
            for term, cnt in counts.items():
                col_idx = self._vocab[term]
                mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * self._idf[col_idx]
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        self._tfidf_matrix = mat

    def _encode_query(self, query: str) -> np.ndarray:
        terms = _ngrams(_tokenize(query))
        vec = np.zeros(len(self._vocab), dtype=float)
        if self._idf is None or not terms:
            return vec
        counts = Counter(terms)
        for term, cnt in counts.items():
            if term in self._vocab:
                idx = self._vocab[term]
                vec[idx] = (1.0 + math.log(cnt)) * self._idf[idx]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[RetrievedChunk]:
        """Run dense + sparse retrieval, fuse via RRF, and rerank."""
        if not self._chunks or self._bm25 is None or self._tfidf_matrix is None:
            return []

        query_tokens = _tokenize(query)
        bm25_scores = np.array(self._bm25.get_scores(query_tokens), dtype=float)

        query_vec = self._encode_query(query)
        dense_scores = self._tfidf_matrix @ query_vec

        bm25_ranks = np.argsort(-bm25_scores)
        dense_ranks = np.argsort(-dense_scores)

        rrf_scores = np.zeros(len(self._chunks), dtype=float)
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)

        query_set = set(query_tokens)
        max_bm25 = float(bm25_scores.max()) if bm25_scores.max() > 0 else 1.0
        results: list[RetrievedChunk] = []

        for idx, chunk in enumerate(self._chunks):
            chunk_tokens = set(_tokenize(chunk.text))
            coverage = len(query_set & chunk_tokens) / max(1, len(query_set))
            norm_bm25 = float(bm25_scores[idx]) / max_bm25
            norm_dense = float(dense_scores[idx])
            rerank_score = (
                0.45 * float(rrf_scores[idx]) * (rrf_k + 1)
                + 0.25 * norm_dense
                + 0.15 * norm_bm25
                + 0.15 * coverage
            )
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=round(norm_dense, 4),
                    bm25_score=round(norm_bm25, 4),
                    rrf_score=round(float(rrf_scores[idx]), 4),
                    final_score=round(min(1.0, rerank_score), 4),
                )
            )

        results.sort(key=lambda r: r.final_score, reverse=True)
        return results[:top_k]
