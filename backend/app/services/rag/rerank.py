"""Optional cross-encoder rerank over fused hybrid candidates.

Default installs leave this off (`RERANK_ENABLED=false`) and do not need
sentence-transformers. Enable with `uv sync --group rerank` and `RERANK_ENABLED=true`.
If the extra is missing or the model fails to load, callers keep the fused order.
"""

import logging
from functools import lru_cache

from app.core.config import settings

logger = logging.getLogger(__name__)

_unavailable = False


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.rerank_model)


def score_pairs(query: str, texts: list[str]) -> list[float] | None:
    """Relevance scores for (query, text) pairs, or None if the reranker cannot run."""
    global _unavailable
    if not texts:
        return []
    if _unavailable:
        return None
    try:
        scores = _cross_encoder().predict([(query, text) for text in texts])
        return [float(score) for score in scores]
    except Exception as exc:
        _unavailable = True
        logger.warning(
            "Cross-encoder rerank unavailable (%s); keeping the fused ranking. "
            "Install with `uv sync --group rerank` and set RERANK_ENABLED=true.",
            exc,
        )
        return None


def rerank_ids(query: str, ids: list[str], texts_by_id: dict[str, str]) -> list[str]:
    """Reorder the first `rerank_candidate_k` ids by cross-encoder score.

    Returns `ids` unchanged when scoring is unavailable, so hybrid retrieval
    still returns the fused ranking.
    """
    if not ids:
        return ids
    candidate_ids = ids[: settings.rerank_candidate_k]
    scores = score_pairs(query, [texts_by_id[chunk_id] for chunk_id in candidate_ids])
    if scores is None:
        return ids
    order = sorted(range(len(candidate_ids)), key=lambda i: scores[i], reverse=True)
    reranked = [candidate_ids[i] for i in order]
    seen = set(reranked)
    return reranked + [chunk_id for chunk_id in ids if chunk_id not in seen]
