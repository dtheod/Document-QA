"""Hybrid retrieval: Chroma dense search + BM25, fused with Reciprocal Rank Fusion.

The paper "From BM25 to Corrective RAG" (https://arxiv.org/abs/2604.01733) finds that
BM25 + dense retrieval fused with RRF outperforms either method alone on financial
text-and-table documents, and that a cross-encoder reranker on top is the largest
single quality gain. This module implements that first-stage hybrid retriever and an
optional reranker, while keeping company filtering and parent-document mapping.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.core.config import settings

logger = logging.getLogger(__name__)

# Okapi BM25 defaults used in the paper
BM25_K1 = 1.2
BM25_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_cross_encoder = None


def tokenize(text: str) -> list[str]:
    """Lowercase lexical tokens; commas inside numbers are stripped so 84,544 matches 84544."""
    return _TOKEN_RE.findall(text.lower().replace(",", ""))


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Fuse ranked id lists with RRF: score(d) = sum_i 1 / (k + rank_i(d)).

    Ranks are 1-based. Documents missing from a list contribute nothing from that list.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def company_where(company: str | None) -> dict | None:
    """Chroma / BM25 metadata filter. Unrecognised companies search the whole corpus."""
    if company and company.lower() not in ["unknown", "general"]:
        return {"company": company.lower()}
    return None


def child_key(doc: Document) -> str:
    """Stable identity for a child chunk across dense and BM25 result lists."""
    meta = doc.metadata or {}
    return "|".join(
        [
            str(meta.get("doc_id", "")),
            str(meta.get("start_index", "")),
            str(meta.get("page", "")),
            str(meta.get("source", "")),
            doc.page_content,
        ]
    )


def load_child_chunks(vector_store, where: dict | None = None) -> list[Document]:
    """All indexed child chunks, optionally restricted by metadata."""
    kwargs = {"include": ["documents", "metadatas"]}
    if where:
        kwargs["where"] = where
    raw = vector_store._collection.get(**kwargs)
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    chunks = []
    for text, meta in zip(documents, metadatas):
        if text is None:
            continue
        chunks.append(Document(page_content=text, metadata=meta or {}))
    return chunks


def bm25_search(
    query: str, chunks: list[Document], k: int
) -> list[tuple[Document, float]]:
    """Top-k BM25 hits with score > 0 over the given child chunks."""
    if not chunks or k <= 0:
        return []
    corpus = [tokenize(chunk.page_content) for chunk in chunks]
    query_tokens = tokenize(query)
    if not query_tokens or not any(corpus):
        return []
    bm25 = BM25Okapi(corpus, k1=BM25_K1, b=BM25_B)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(zip(chunks, scores), key=lambda item: item[1], reverse=True)
    return [(doc, float(score)) for doc, score in ranked[:k] if score > 0]


def dense_search(
    vector_store, query: str, k: int, where: dict | None = None
) -> list[tuple[Document, float]]:
    """Chroma similarity search. Scores are distances (lower is closer)."""
    if k <= 0:
        return []
    search_kwargs = {"k": k}
    if where:
        search_kwargs["filter"] = where
    return vector_store.similarity_search_with_score(query, **search_kwargs)


def map_children_to_parents(
    retriever,
    ranked_children: list[tuple[Document, float]],
    *,
    higher_is_better: bool,
) -> list[Document]:
    """Replace child hits with their parent documents, keeping the best child score."""
    parent_best: dict[str, float] = {}
    parent_order: list[str] = []

    for child, score in ranked_children:
        parent_id = (child.metadata or {}).get("doc_id")
        if not parent_id:
            continue
        if parent_id not in parent_best:
            parent_best[parent_id] = score
            parent_order.append(parent_id)
        elif higher_is_better:
            parent_best[parent_id] = max(parent_best[parent_id], score)
        else:
            parent_best[parent_id] = min(parent_best[parent_id], score)

    retrieved = []
    if not parent_order:
        return retrieved

    parents = retriever.docstore.mget(parent_order)
    for parent_id, parent in zip(parent_order, parents):
        if not parent:
            continue
        score = parent_best[parent_id]
        if higher_is_better:
            parent.metadata["relevance_score"] = score
        else:
            parent.metadata["distance"] = score
            parent.metadata["relevance_score"] = 1 / (1 + score)
        retrieved.append(parent)

    retrieved.sort(
        key=lambda doc: doc.metadata.get("relevance_score", 0.0), reverse=True
    )
    return retrieved


def _dense_parent_retrieval(retriever, query: str, company: str | None, k: int):
    """Legacy path: top-k dense children, mapped to parents and sorted by similarity."""
    where = company_where(company)
    children = dense_search(retriever.vectorstore, query, k, where)
    return map_children_to_parents(retriever, children, higher_is_better=False)


def _hybrid_child_ranking(
    retriever, query: str, company: str | None, candidate_k: int
) -> list[tuple[Document, float]]:
    """Dense + BM25 child rankings fused with RRF."""
    where = company_where(company)
    dense_hits = dense_search(retriever.vectorstore, query, candidate_k, where)
    corpus = load_child_chunks(retriever.vectorstore, where)
    bm25_hits = bm25_search(query, corpus, candidate_k)

    by_key: dict[str, Document] = {}
    dense_ids = []
    for doc, _distance in dense_hits:
        key = child_key(doc)
        by_key[key] = doc
        dense_ids.append(key)

    bm25_ids = []
    for doc, _score in bm25_hits:
        key = child_key(doc)
        by_key[key] = doc
        bm25_ids.append(key)

    fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=settings.rrf_k)
    return [(by_key[doc_id], score) for doc_id, score in fused if doc_id in by_key]


def get_cross_encoder():
    """Lazy-load the optional cross-encoder. Raises if sentence-transformers is missing."""
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(settings.rerank_model)
    return _cross_encoder


def rerank_documents(query: str, documents: list[Document]) -> list[Document]:
    """Reorder parent documents with a cross-encoder. No-op if the model cannot load."""
    if not documents:
        return documents
    try:
        model = get_cross_encoder()
        scores = model.predict([(query, doc.page_content) for doc in documents])
    except Exception as exc:
        logger.warning("Cross-encoder rerank skipped: %s", exc)
        return documents

    ranked = []
    for doc, score in zip(documents, scores):
        doc.metadata["rerank_score"] = float(score)
        doc.metadata["relevance_score"] = float(score)
        ranked.append(doc)
    ranked.sort(key=lambda doc: doc.metadata.get("rerank_score", 0.0), reverse=True)
    return ranked


def retrieve_parent_documents(
    query: str,
    company: str | None,
    retriever,
    k: int = 5,
) -> list[Document]:
    """Retrieve parent documents for a query.

    `retrieval_mode=dense` keeps the previous Chroma-only behaviour. The default
    `hybrid` mode fuses BM25 and dense child rankings with RRF, then maps to parents.
    When `rerank_enabled` is true, a larger candidate pool is reranked and truncated to k.
    """
    mode = settings.retrieval_mode
    if mode == "dense" and not settings.rerank_enabled:
        return _dense_parent_retrieval(retriever, query, company, k)

    candidate_k = (
        settings.rerank_candidate_k
        if settings.rerank_enabled
        else settings.retrieval_candidate_k
    )
    candidate_k = max(candidate_k, k)

    if mode == "dense":
        where = company_where(company)
        children = dense_search(retriever.vectorstore, query, candidate_k, where)
        # Convert distance to a ranking score so parent mapping can share one path
        ranked_children = [(doc, 1.0 / (1.0 + distance)) for doc, distance in children]
        parents = map_children_to_parents(
            retriever, ranked_children, higher_is_better=True
        )
    else:
        ranked_children = _hybrid_child_ranking(retriever, query, company, candidate_k)
        if not settings.rerank_enabled:
            ranked_children = ranked_children[:k]
        parents = map_children_to_parents(
            retriever, ranked_children, higher_is_better=True
        )

    if settings.rerank_enabled:
        parents = rerank_documents(query, parents)[:k]
    return parents
