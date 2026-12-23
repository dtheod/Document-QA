"""Offline tests for hybrid BM25 + dense retrieval."""

import pytest
from langchain_chroma import Chroma
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.stores import InMemoryStore

from app.core.config import settings
from app.services.rag import indexing
from app.services.rag.retrieval import (
    bm25_search,
    company_where,
    reciprocal_rank_fusion,
    retrieve_parent_documents,
    tokenize,
)
from app.services.workflow.agents import WorkflowAgents


@pytest.fixture
def store(monkeypatch):
    vector_store = Chroma(
        embedding_function=DeterministicFakeEmbedding(size=8),
        collection_name="retrieval-test",
    )
    retriever = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=InMemoryStore(),
        child_splitter=indexing.CHILD_SPLITTER,
        parent_splitter=indexing.PARENT_SPLITTER,
    )
    monkeypatch.setattr(settings, "retrieval_mode", "hybrid")
    monkeypatch.setattr(settings, "rerank_enabled", False)
    yield retriever, vector_store
    vector_store.delete_collection()


def add_parent(retriever, text, company, source, page=0):
    retriever.add_documents(
        [
            LCDocument(
                page_content=text,
                metadata={"company": company, "source": source, "page": page},
            )
        ]
    )


def test_tokenize_strips_thousands_separators():
    assert "84544" in tokenize("Net income was 84,544 million.")
    assert tokenize("Q1 2024") == ["q1", "2024"]


def test_rrf_prefers_documents_ranked_high_by_both_lists():
    fused = reciprocal_rank_fusion(
        [
            ["dense-only", "shared", "other"],
            ["shared", "bm25-only", "other"],
        ],
        k=60,
    )
    ids = [doc_id for doc_id, _score in fused]
    assert ids[0] == "shared"
    scores = dict(fused)
    # shared: 1/62 + 1/61; dense-only: 1/61; bm25-only: 1/62
    assert scores["shared"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["shared"] > scores["dense-only"] > scores["bm25-only"]


def test_rrf_uses_one_based_ranks_and_k_constant():
    fused = dict(reciprocal_rank_fusion([["a", "b"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_company_where_skips_unrecognised_companies():
    assert company_where("apple") == {"company": "apple"}
    assert company_where("Apple") == {"company": "apple"}
    assert company_where("general") is None
    assert company_where("unknown") is None
    assert company_where(None) is None


def test_bm25_ranks_exact_financial_figures_first():
    chunks = [
        LCDocument(page_content="Apple services grew in Greater China."),
        LCDocument(page_content="Net income was 84,544 million for the nine months."),
        LCDocument(page_content="Uber gross bookings were 37,651 million."),
    ]
    hits = bm25_search("What was net income of 84,544?", chunks, k=2)
    assert hits
    assert "84,544" in hits[0][0].page_content


def test_hybrid_retrieval_maps_child_hits_to_parent_documents(store):
    retriever, _vector_store = store
    parent_text = (
        "Apple Inc. condensed consolidated statements of operations. "
        "Net income was 84,544 million for the first nine months ended June 28, 2025. "
        "This parent paragraph is longer than a child chunk so retrieval must map back."
    )
    add_parent(retriever, parent_text, "apple", "apple.pdf", page=0)
    add_parent(
        retriever,
        "Uber Technologies reported gross bookings of 37,651 million in Q1 2024.",
        "uber",
        "uber.pdf",
        page=1,
    )

    docs = retrieve_parent_documents("Apple net income 84,544", "apple", retriever, k=5)

    assert docs
    assert docs[0].page_content == parent_text
    assert docs[0].metadata["source"] == "apple.pdf"
    assert docs[0].metadata["company"] == "apple"
    assert docs[0].metadata.get("relevance_score") is not None
    # Parent text is returned, not a 400-character child slice
    assert "parent paragraph is longer" in docs[0].page_content


def test_hybrid_retrieval_preserves_company_filter(store):
    retriever, _vector_store = store
    add_parent(
        retriever,
        "Apple net income was 84,544 million.",
        "apple",
        "apple.pdf",
    )
    add_parent(
        retriever,
        "Volkswagen net income after tax was 12,868 million euro. 84,544 is unrelated.",
        "volkswagen",
        "volkswagen.pdf",
    )

    docs = retrieve_parent_documents("net income 84,544", "apple", retriever, k=5)

    assert docs
    assert {doc.metadata["company"] for doc in docs} == {"apple"}
    assert all(doc.metadata["source"] == "apple.pdf" for doc in docs)


def test_general_company_searches_across_documents(store):
    retriever, _vector_store = store
    add_parent(retriever, "Apple net income was 84,544 million.", "apple", "apple.pdf")
    add_parent(
        retriever,
        "Uber delivery revenue was 3,093 million.",
        "uber",
        "uber.pdf",
    )

    docs = retrieve_parent_documents(
        "delivery revenue 3,093", "general", retriever, k=5
    )

    assert any(doc.metadata["company"] == "uber" for doc in docs)


def test_dense_mode_still_returns_parent_documents(store, monkeypatch):
    retriever, _vector_store = store
    monkeypatch.setattr(settings, "retrieval_mode", "dense")
    parent_text = "Apple quarterly cash dividend was $0.26 per share."
    add_parent(retriever, parent_text, "apple", "apple.pdf")

    docs = retrieve_parent_documents("cash dividend", "apple", retriever, k=5)

    assert docs
    assert docs[0].page_content == parent_text
    assert "distance" in docs[0].metadata
    assert docs[0].metadata["relevance_score"] == pytest.approx(
        1 / (1 + docs[0].metadata["distance"])
    )


def test_retriever_agent_uses_hybrid_parent_mapping(store, monkeypatch):
    retriever, vector_store = store
    from app.services.workflow import agents as agents_module

    monkeypatch.setattr(
        agents_module, "get_retriever", lambda: (retriever, vector_store)
    )
    parent_text = "Apple released 14.2 billion euro from escrow to Ireland."
    add_parent(retriever, parent_text, "apple", "apple.pdf")

    state = WorkflowAgents(llm=None).retriever_agent(
        {
            "query": "escrow Ireland 14.2 billion",
            "company": "apple",
            "query_type": "rag",
        }
    )

    assert state["retriever_results"]
    assert state["retriever_results"][0].page_content == parent_text


def test_rerank_reorders_parents_when_enabled(store, monkeypatch):
    retriever, _vector_store = store
    monkeypatch.setattr(settings, "rerank_enabled", True)
    add_parent(
        retriever,
        "Apple services net sales discussion without the dividend figure.",
        "apple",
        "apple.pdf",
        page=0,
    )
    add_parent(
        retriever,
        "As of June 28, 2025 Apple declared a cash dividend of $0.26 per share.",
        "apple",
        "apple.pdf",
        page=1,
    )

    class FakeCrossEncoder:
        def predict(self, pairs):
            # Prefer the passage that actually contains the dividend
            return [1.0 if "$0.26" in text else 0.1 for _query, text in pairs]

    monkeypatch.setattr(
        "app.services.rag.retrieval.get_cross_encoder", lambda: FakeCrossEncoder()
    )

    docs = retrieve_parent_documents(
        "What was Apple's cash dividend per share?", "apple", retriever, k=2
    )

    assert docs
    assert "$0.26" in docs[0].page_content
    assert docs[0].metadata.get("rerank_score") == 1.0


def test_rerank_falls_back_when_model_cannot_load(store, monkeypatch):
    retriever, _vector_store = store
    monkeypatch.setattr(settings, "rerank_enabled", True)
    add_parent(retriever, "Apple net income was 84,544 million.", "apple", "apple.pdf")

    def boom():
        raise RuntimeError("model download failed")

    monkeypatch.setattr("app.services.rag.retrieval.get_cross_encoder", boom)

    docs = retrieve_parent_documents("net income 84,544", "apple", retriever, k=5)

    assert docs
    assert "84,544" in docs[0].page_content
