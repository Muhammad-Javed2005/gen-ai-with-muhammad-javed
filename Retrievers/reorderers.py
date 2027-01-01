from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from langchain_core.documents import Document


@dataclass
class ReorderedChunk:
    """Chunk after optional reranking, budget trimming, and ordering."""

    document: Document
    relevance_score: float
    position_role: str  # "primary", "edge_tail", or "middle"


class ContextReorderer:
    """
    Reranks retrieved chunks (via optional cross-encoder/API scorer or lexical
    overlap fallback), enforces a character/context budget, and mitigates
    'lost-in-the-middle' ordering before prompt assembly.
    """

    _TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(
        self,
        scorer_fn: Optional[Callable[[str, str], float]] = None,
        max_total_chars: int = 12000,
        mitigate_lost_in_middle: bool = True,
    ) -> None:
        if max_total_chars <= 0:
            raise ValueError("max_total_chars must be positive.")
        self.scorer_fn = scorer_fn
        self.max_total_chars = max_total_chars
        self.mitigate_lost_in_middle = mitigate_lost_in_middle

    def _lexical_overlap_score(self, query: str, text: str) -> float:
        q_terms = set(self._TOKEN_RE.findall(query.lower()))
        if not q_terms:
            return 0.0
        d_terms = set(self._TOKEN_RE.findall(text.lower()))
        if not d_terms:
            return 0.0
        overlap = len(q_terms & d_terms)
        return overlap / (len(q_terms) ** 0.5)

    def _score_documents(self, query: str, documents: Sequence[Document]) -> List[tuple[float, Document]]:
        scored: List[tuple[float, Document]] = []
        for doc in documents:
            if self.scorer_fn is not None:
                score = float(self.scorer_fn(query, doc.page_content))
            else:
                score = self._lexical_overlap_score(query, doc.page_content)
            scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _apply_budget(self, scored: Sequence[tuple[float, Document]], top_k: int) -> List[tuple[float, Document]]:
        selected: List[tuple[float, Document]] = []
        used_chars = 0

        for score, doc in scored[:top_k]:
            content_len = len(doc.page_content)
            if selected and (used_chars + content_len) > self.max_total_chars:
                break
            selected.append((score, doc))
            used_chars += content_len

        return selected

    @staticmethod
    def _interleave_edges(scored: Sequence[tuple[float, Document]]) -> List[ReorderedChunk]:
        """
        Places highest-scoring docs at the start, second-tier near the end,
        and lowest-scoring docs in the middle.
        """
        n = len(scored)
        if n <= 2:
            return [
                ReorderedChunk(document=doc, relevance_score=score, position_role="primary")
                for score, doc in scored
            ]

        front: List[ReorderedChunk] = []
        back: List[ReorderedChunk] = []

        for idx, (score, doc) in enumerate(scored):
            if idx % 2 == 0:
                front.append(ReorderedChunk(document=doc, relevance_score=score, position_role="primary"))
            else:
                back.append(ReorderedChunk(document=doc, relevance_score=score, position_role="edge_tail"))

        back.reverse()
        for item in back:
            if len(back) > 1 and item is back[0]:
                item.position_role = "middle"
        return front + back

    def reorder(
        self,
        query: str,
        documents: Sequence[Document],
        top_k: int = 5,
    ) -> List[ReorderedChunk]:
        """Scores, caps context size, and reorders chunks for LLM prompting."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not documents:
            return []

        scored = self._score_documents(query, documents)
        budgeted = self._apply_budget(scored, top_k=top_k)

        if self.mitigate_lost_in_middle:
            return self._interleave_edges(budgeted)

        return [
            ReorderedChunk(document=doc, relevance_score=score, position_role="primary")
            for score, doc in budgeted
        ]