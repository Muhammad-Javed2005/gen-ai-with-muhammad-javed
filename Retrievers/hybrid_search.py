from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from langchain_core.documents import Document


@dataclass
class RankedDocument:
    """Document with combined hybrid retrieval score and rank metadata."""

    document: Document
    rrf_score: float
    dense_rank: Optional[int]
    lexical_rank: Optional[int]


def _tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer that preserves codes like 'se-358' or 'v1.5'."""
    return re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())


def _doc_fingerprint(doc: Document) -> str:
    """Deterministic key for deduplicating chunks across dense and BM25 lists."""
    source = str(doc.metadata.get("source", ""))
    page = str(doc.metadata.get("page", ""))
    chunk_id = str(doc.metadata.get("chunk_id", ""))
    payload = f"{source}|{page}|{chunk_id}|{doc.page_content}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _matches_filter(doc: Document, metadata_filter: Optional[Dict[str, Any]]) -> bool:
    if not metadata_filter:
        return True
    for key, expected in metadata_filter.items():
        if doc.metadata.get(key) != expected:
            return False
    return True


class SimpleBM25Index:
    """
    Lightweight BM25Okapi-style scorer with zero extra dependencies.
    Good for enterprise repos/docs; for millions of chunks, use a dedicated
    search engine (OpenSearch/Elasticsearch) or rank_bm25.
    """

    def __init__(self, documents: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents: List[Document] = list(documents)
        self.k1 = k1
        self.b = b
        self._doc_tokens: List[List[str]] = [_tokenize(d.page_content) for d in self.documents]
        self._doc_lens: List[int] = [len(t) for t in self._doc_tokens]
        self._avgdl: float = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

        self._df: Dict[str, int] = {}
        self._term_freqs: List[Dict[str, int]] = []
        for tokens in self._doc_tokens:
            tf: Dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self._term_freqs.append(tf)
            for tok in tf:
                self._df[tok] = self._df.get(tok, 0) + 1

        self._n_docs = len(self.documents)

    def search(
        self,
        query: str,
        k: int = 8,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        q_tokens = _tokenize(query)
        if not q_tokens or self._n_docs == 0:
            return []

        scores: List[tuple[float, int]] = []
        for idx, doc in enumerate(self.documents):
            if not _matches_filter(doc, metadata_filter):
                continue

            tf_map = self._term_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0

            for tok in q_tokens:
                freq = tf_map.get(tok, 0)
                if freq == 0:
                    continue
                df = self._df.get(tok, 0)
                idf = ((self._n_docs - df + 0.5) / (df + 0.5)) + 1.0
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                scores.append((score, idx))

        scores.sort(key=lambda item: item[0], reverse=True)
        return [self.documents[idx] for _, idx in scores[:k]]


class HybridRetriever:
    """
    Combines dense vector retrieval with BM25 lexical search using
    Reciprocal Rank Fusion (RRF): score = w_dense/(c+r_dense) + w_lex/(c+r_lex).
    """

    def __init__(
        self,
        dense_search_fn: Callable[[str, int, Optional[Dict[str, Any]]], List[Document]],
        bm25_index: Optional[SimpleBM25Index] = None,
        dense_weight: float = 0.6,
        lexical_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> None:
        if dense_weight < 0 or lexical_weight < 0 or (dense_weight + lexical_weight) == 0:
            raise ValueError("Weights must be non-negative and not both zero.")
        self.dense_search_fn = dense_search_fn
        self.bm25_index = bm25_index
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        k: int = 5,
        candidate_k: int = 12,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[RankedDocument]:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty.")

        dense_docs = self.dense_search_fn(cleaned, candidate_k, metadata_filter)
        lexical_docs = (
            self.bm25_index.search(cleaned, k=candidate_k, metadata_filter=metadata_filter)
            if self.bm25_index is not None
            else []
        )

        fused: Dict[str, RankedDocument] = {}

        for rank, doc in enumerate(dense_docs, start=1):
            if not _matches_filter(doc, metadata_filter):
                continue
            key = _doc_fingerprint(doc)
            entry = fused.get(key)
            if entry is None:
                entry = RankedDocument(document=doc, rrf_score=0.0, dense_rank=rank, lexical_rank=None)
                fused[key] = entry
            else:
                entry.dense_rank = rank
            entry.rrf_score += self.dense_weight / (self.rrf_k + rank)

        for rank, doc in enumerate(lexical_docs, start=1):
            if not _matches_filter(doc, metadata_filter):
                continue
            key = _doc_fingerprint(doc)
            entry = fused.get(key)
            if entry is None:
                entry = RankedDocument(document=doc, rrf_score=0.0, dense_rank=None, lexical_rank=rank)
                fused[key] = entry
            else:
                entry.lexical_rank = rank
            entry.rrf_score += self.lexical_weight / (self.rrf_k + rank)

        ranked = sorted(fused.values(), key=lambda item: item.rrf_score, reverse=True)
        return ranked[:k]