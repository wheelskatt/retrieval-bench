"""Ranking metrics for retrieval evaluation.

Each function scores a single query from its ranked document ids and the
set of ids that are relevant to it. Aggregation happens in the harness, so
the same functions can be unit-tested without a corpus.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def _relevant_set(relevant: Iterable[str]) -> frozenset[str]:
    rel = frozenset(relevant)
    if not rel:
        raise ValueError("query has no relevant documents")
    return rel


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the relevant documents that appear in the top ``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevant_set(relevant)
    found = sum(1 for doc in ranked[:k] if doc in rel)
    return found / len(rel)


def mrr_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Reciprocal rank of the first relevant hit inside the top ``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevant_set(relevant)
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked: Sequence[str],
    relevant: Iterable[str],
    k: int,
    gains: Mapping[str, float] | None = None,
) -> float:
    """Normalised discounted gain at ``k`` with optional graded relevance.

    ``gains`` maps document ids to non-negative gains; ids in ``relevant``
    that are missing from the map count as gain 1.0.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevant_set(relevant)

    def gain(doc: str) -> float:
        if doc not in rel:
            return 0.0
        return 1.0 if gains is None else float(gains.get(doc, 1.0))

    dcg = sum(gain(doc) / math.log2(rank + 1) for rank, doc in enumerate(ranked[:k], start=1))
    ideal = sorted((gain(doc) for doc in rel), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0
