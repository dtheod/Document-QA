"""Keyword (BM25) ranking and rank fusion, for hybrid retrieval next to the vector search."""

import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

# Words, and numbers with their separators kept ("3,093", "16,2", "ID.7")
TOKEN = re.compile(r"\w+(?:[.,]\w+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def bm25_rank(query: str, texts: list[str]) -> list[int]:
    """Indices of the texts that share a term with the query, best Okapi BM25 score first."""
    if not texts:
        return []
    # epsilon=0: a word in more than half of the texts gets no weight. The default gives such words
    # a floor weight that, in a corpus of a few hundred chunks, can exceed rarer words' ("in" scored
    # above "for", which pushed the Q1 2023 Delivery revenue chunk out of the results)
    bm25 = BM25Okapi([tokenize(text) for text in texts], epsilon=0)
    scores = bm25.get_scores(tokenize(query))
    matches = [i for i, score in enumerate(scores) if score > 0]
    return sorted(matches, key=lambda i: scores[i], reverse=True)


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge rankings of ids: each id scores 1 / (k + rank) in every ranking it appears in."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
