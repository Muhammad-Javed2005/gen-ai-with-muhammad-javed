from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence


@dataclass
class EvaluationSample:
    """Single RAG evaluation record."""

    query: str
    answer: str
    contexts: List[str]
    expected_answer: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    """Scores for one RAG sample (0.0 to 1.0 scale)."""

    context_recall_proxy: float
    groundedness_proxy: float
    answer_relevance_proxy: float
    missing_expected_terms: List[str]
    judge_score: Optional[float] = None
    judge_notes: Optional[str] = None


class RAGEvaluator:
    """
    Deterministic heuristic RAG evaluator with an optional LLM-as-a-judge hook.
    Useful for CI regression checks without coupling tests to live API flakiness.
    """

    _TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
    _STOPWORDS = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "have", "has", "had", "into", "your", "their", "about", "can",
    }

    def __init__(
        self,
        llm_judge_fn: Optional[Callable[[EvaluationSample], tuple[float, str]]] = None,
    ) -> None:
        self.llm_judge_fn = llm_judge_fn

    def _keywords(self, text: str) -> set[str]:
        tokens = set(self._TOKEN_RE.findall(text.lower()))
        return {t for t in tokens if t not in self._STOPWORDS}

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationReport:
        query_terms = self._keywords(sample.query)
        answer_terms = self._keywords(sample.answer)
        context_blob = "\n".join(sample.contexts)
        context_terms = self._keywords(context_blob)

        # 1. Context recall proxy: how much of the query's key terms appear in retrieved chunks
        if not query_terms:
            context_recall = 1.0
        else:
            context_recall = len(query_terms & context_terms) / len(query_terms)

        # 2. Groundedness proxy: how much of the answer's vocabulary is supported by context
        if not answer_terms:
            groundedness = 0.0
        elif not context_terms:
            groundedness = 0.0
        else:
            groundedness = len(answer_terms & context_terms) / len(answer_terms)

        # 3. Answer relevance proxy: overlap between query terms and answer terms
        if not query_terms:
            answer_relevance = 1.0
        else:
            answer_relevance = len(query_terms & answer_terms) / len(query_terms)

        # 4. Expected-answer term check (if golden reference is provided)
        missing_terms: List[str] = []
        if sample.expected_answer:
            expected_terms = self._keywords(sample.expected_answer)
            missing_terms = sorted(expected_terms - answer_terms)

        judge_score: Optional[float] = None
        judge_notes: Optional[str] = None
        if self.llm_judge_fn is not None:
            raw_score, notes = self.llm_judge_fn(sample)
            judge_score = max(0.0, min(1.0, float(raw_score)))
            judge_notes = notes

        return EvaluationReport(
            context_recall_proxy=round(context_recall, 4),
            groundedness_proxy=round(groundedness, 4),
            answer_relevance_proxy=round(answer_relevance, 4),
            missing_expected_terms=missing_terms,
            judge_score=round(judge_score, 4) if judge_score is not None else None,
            judge_notes=judge_notes,
        )

    def evaluate_batch(self, samples: Sequence[EvaluationSample]) -> Dict[str, float]:
        """Returns aggregate averages for quick CI gating."""
        if not samples:
            raise ValueError("Cannot evaluate an empty sample list.")

        reports = [self.evaluate_sample(s) for s in samples]
        count = len(reports)

        summary: Dict[str, float] = {
            "count": float(count),
            "avg_context_recall_proxy": round(sum(r.context_recall_proxy for r in reports) / count, 4),
            "avg_groundedness_proxy": round(sum(r.groundedness_proxy for r in reports) / count, 4),
            "avg_answer_relevance_proxy": round(sum(r.answer_relevance_proxy for r in reports) / count, 4),
        }

        judged = [r.judge_score for r in reports if r.judge_score is not None]
        if judged:
            summary["avg_judge_score"] = round(sum(judged) / len(judged), 4)

        return summary