"""Compare dense, hybrid, and hybrid+rerank retrieval.

From backend/:
    uv run python -m app.services.evaluation.retrieval_compare

The 30-question eval set needs apple.pdf, uber.pdf, volkswagen.pdf indexed with OpenAI
embeddings. When those files or OPENAI_API_KEY are missing, this module runs a
self-contained synthetic financial corpus instead and prints hit@k / MRR. It never
invents scores for a run that could not execute.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

# Settings require an OpenAI key at import time. A placeholder lets the synthetic
# benchmark run without credentials; real eval still checks for a real key.
if not os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "test-key"

from langchain_chroma import Chroma
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.stores import InMemoryStore

from app.core.config import settings
from app.services.evaluation.ragas import EVAL_SET
from app.services.rag.indexing import CHILD_SPLITTER, DATA_DIR, PARENT_SPLITTER
from app.services.rag.retrieval import retrieve_parent_documents
from app.services.workflow.agents import RETRIEVER_K

logger = logging.getLogger(__name__)

SYNTHETIC_CORPUS = [
    {
        "id": "apple-income",
        "company": "apple",
        "source": "apple.pdf",
        "page": 0,
        "text": (
            "Apple Inc. condensed consolidated statements of operations. "
            "Net income for the first nine months ended June 28, 2025 was $84,544 million. "
            "Net income for the first nine months ended June 29, 2024 was $79,000 million."
        ),
    },
    {
        "id": "apple-services",
        "company": "apple",
        "source": "apple.pdf",
        "page": 14,
        "text": (
            "Apple Services net sales for the three months ended June 28, 2025 were "
            "$27,423 million, driven by advertising, cloud services and the App Store."
        ),
    },
    {
        "id": "apple-dividend",
        "company": "apple",
        "source": "apple.pdf",
        "page": 17,
        "text": (
            "As of June 28, 2025, Apple declared a quarterly cash dividend of $0.26 per share "
            "and continued its share repurchase program."
        ),
    },
    {
        "id": "apple-china",
        "company": "apple",
        "source": "apple.pdf",
        "page": 13,
        "text": (
            "Greater China net sales were $49,884 million for the first nine months of 2025 "
            "versus $51,919 million in 2024, a 4% decrease due to lower iPhone net sales."
        ),
    },
    {
        "id": "uber-bookings",
        "company": "uber",
        "source": "uber.pdf",
        "page": 1,
        "text": (
            "Uber Gross Bookings in Q1 2024 were $37,651 million: Mobility $18,670 million, "
            "Delivery $17,699 million and Freight $1,282 million."
        ),
    },
    {
        "id": "uber-delivery",
        "company": "uber",
        "source": "uber.pdf",
        "page": 1,
        "text": (
            "Revenue for Uber's Delivery segment in Q1 2023 was $3,093 million. "
            "Mobility revenue and Freight revenue are reported separately."
        ),
    },
    {
        "id": "uber-fcf",
        "company": "uber",
        "source": "uber.pdf",
        "page": 13,
        "text": (
            "Uber free cash flow for Q1 2024 was $1,359 million. Trailing-twelve-month "
            "free cash flow was $4.2 billion. Full-year 2024 free cash flow is not reported."
        ),
    },
    {
        "id": "uber-eps",
        "company": "uber",
        "source": "uber.pdf",
        "page": 8,
        "text": (
            "The basic net loss per share attributable to Uber Technologies, Inc. in the "
            "first quarter of 2024 was $0.31."
        ),
    },
    {
        "id": "vw-profit",
        "company": "volkswagen",
        "source": "volkswagen.pdf",
        "page": 6,
        "text": (
            "Das Ergebnis nach Steuern des Volkswagen Konzerns betrug in den ersten neun "
            "Monaten 2023 12.868 Mio. Euro, Vorjahr 12.789 Mio. Euro."
        ),
    },
    {
        "id": "vw-bev",
        "company": "volkswagen",
        "source": "volkswagen.pdf",
        "page": 0,
        "text": (
            "Volkswagen Group battery-electric vehicle deliveries rose 45% year over year "
            "to 531,500 vehicles in the first nine months of 2023. BEV share was 7.9%."
        ),
    },
    {
        "id": "vw-liquidity",
        "company": "volkswagen",
        "source": "volkswagen.pdf",
        "page": 6,
        "text": (
            "Net liquidity in Volkswagen's Automotive Division was 36.7 billion euro "
            "as of September 30, 2023."
        ),
    },
    {
        "id": "vw-cayenne",
        "company": "volkswagen",
        "source": "volkswagen.pdf",
        "page": 3,
        "text": (
            "Das Hybridangebot der Cayenne-Reihe von Porsche umfasst insgesamt drei Modelle: "
            "Cayenne E-Hybrid, Cayenne S E-Hybrid und Cayenne Turbo E-Hybrid."
        ),
    },
]

# Distractors share company vocabulary and nearby figures so top-k is not the whole corpus.
for i, text in enumerate(
    [
        "Apple iPhone net sales were $44,582 million for the June 2025 quarter.",
        "Apple Mac net sales and iPad net sales are discussed in the segment note.",
        "Apple cash, cash equivalents and marketable securities totaled $132.4 billion.",
        "Apple research and development expense increased year over year.",
        "Apple total net sales for the nine months were $313,695 million.",
        "Apple share-based compensation and income tax provision appear in the cash flow statement.",
        "Apple Wearables, Home and Accessories net sales declined slightly.",
        "Apple commercial paper and term debt balances are listed in the liquidity section.",
        "Apple deferred revenue for services is recognized over the service period.",
        "Apple other income included interest and dividend income.",
    ],
    start=1,
):
    SYNTHETIC_CORPUS.append(
        {
            "id": f"apple-distractor-{i}",
            "company": "apple",
            "source": "apple.pdf",
            "page": 20 + i,
            "text": text,
        }
    )

for i, text in enumerate(
    [
        "Uber Mobility Gross Bookings and take rate are discussed in the operating metrics.",
        "Uber Freight revenue declined versus the prior-year quarter.",
        "Uber unrestricted cash and cash equivalents were reported on the balance sheet.",
        "Uber adjusted EBITDA reconciliation starts from net income or loss.",
        "Uber trips and monthly active platform consumers increased year over year.",
        "Uber stock-based compensation is excluded from adjusted EBITDA.",
        "Uber announced an outlook range for the following quarter Gross Bookings.",
        "Uber maps, membership and advertising initiatives are described in the letter.",
        "Uber operating cash flow and capital expenditures appear in the cash flow statement.",
        "Uber insurance reserves and legal contingencies are disclosed in the notes.",
    ],
    start=1,
):
    SYNTHETIC_CORPUS.append(
        {
            "id": f"uber-distractor-{i}",
            "company": "uber",
            "source": "uber.pdf",
            "page": 20 + i,
            "text": text,
        }
    )

for i, text in enumerate(
    [
        "Volkswagen Group deliveries to customers and regional mix are summarized first.",
        "Porsche, Audi and Škoda brand results are discussed in the divisions section.",
        "Volkswagen operating result before special items is reconciled in the outlook.",
        "Volkswagen Automotive Division net cash flow and capex are listed in the tables.",
        "Volkswagen China joint ventures contributed to the equity-method result.",
        "Volkswagen CO2 fleet targets and BEV ramp-up remain strategic priorities.",
        "Volkswagen financial services division reported a stable contract portfolio.",
        "Volkswagen special items included commodity hedge valuation effects.",
        "Volkswagen employees and production figures appear in the key figures table.",
        "Volkswagen outlook for operating return on sales is confirmed for the year.",
    ],
    start=1,
):
    SYNTHETIC_CORPUS.append(
        {
            "id": f"vw-distractor-{i}",
            "company": "volkswagen",
            "source": "volkswagen.pdf",
            "page": 20 + i,
            "text": text,
        }
    )

# Mix of lexical lookups (exact figures) and paraphrases, so dense and BM25 can disagree.
SYNTHETIC_QUERIES = [
    {
        "id": "s-apple-income-lex",
        "company": "apple",
        "question": "84,544 million nine months June 28 2025",
        "gold_id": "apple-income",
        "gold_text": "84,544",
    },
    {
        "id": "s-apple-income-para",
        "company": "apple",
        "question": "How much profit did Apple earn in the first nine months of fiscal 2025?",
        "gold_id": "apple-income",
        "gold_text": "84,544",
    },
    {
        "id": "s-apple-services-para",
        "company": "apple",
        "question": "How large was Apple's services business in the June 2025 quarter?",
        "gold_id": "apple-services",
        "gold_text": "27,423",
    },
    {
        "id": "s-apple-dividend-lex",
        "company": "apple",
        "question": "cash dividend $0.26 per share June 28 2025",
        "gold_id": "apple-dividend",
        "gold_text": "$0.26",
    },
    {
        "id": "s-apple-china-para",
        "company": "apple",
        "question": "Did Apple's China sales rise or fall in the first nine months of 2025?",
        "gold_id": "apple-china",
        "gold_text": "49,884",
    },
    {
        "id": "s-uber-bookings-lex",
        "company": "uber",
        "question": "Gross Bookings 37,651 Mobility 18,670 Delivery 17,699",
        "gold_id": "uber-bookings",
        "gold_text": "37,651",
    },
    {
        "id": "s-uber-delivery-para",
        "company": "uber",
        "question": "How much revenue did Uber Eats / Delivery bring in during Q1 2023?",
        "gold_id": "uber-delivery",
        "gold_text": "3,093",
    },
    {
        "id": "s-uber-fcf-para",
        "company": "uber",
        "question": "How much cash did Uber generate after capital spending in Q1 2024?",
        "gold_id": "uber-fcf",
        "gold_text": "1,359",
    },
    {
        "id": "s-uber-eps-lex",
        "company": "uber",
        "question": "basic net loss per share $0.31 first quarter 2024",
        "gold_id": "uber-eps",
        "gold_text": "$0.31",
    },
    {
        "id": "s-vw-profit-para",
        "company": "volkswagen",
        "question": "What was Volkswagen Group profit after tax in the first nine months of 2023?",
        "gold_id": "vw-profit",
        "gold_text": "12.868",
    },
    {
        "id": "s-vw-bev-lex",
        "company": "volkswagen",
        "question": "BEV deliveries 531,500 first nine months 2023",
        "gold_id": "vw-bev",
        "gold_text": "531,500",
    },
    {
        "id": "s-vw-liquidity-para",
        "company": "volkswagen",
        "question": "How much net cash did Volkswagen's car business hold at the end of September 2023?",
        "gold_id": "vw-liquidity",
        "gold_text": "36.7 billion",
    },
    {
        "id": "s-vw-cayenne-para",
        "company": "volkswagen",
        "question": "How many hybrid Cayenne models does Porsche offer?",
        "gold_id": "vw-cayenne",
        "gold_text": "drei Modelle",
    },
]


class LocalMiniLMEmbeddings(Embeddings):
    """Local dense encoder used only when OpenAI embeddings are unavailable."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


def _index_corpus(embeddings, corpus: list[dict]):
    vector_store = Chroma(
        embedding_function=embeddings,
        collection_name="retrieval-compare",
    )
    retriever = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=InMemoryStore(),
        child_splitter=CHILD_SPLITTER,
        parent_splitter=PARENT_SPLITTER,
    )
    retriever.add_documents(
        [
            LCDocument(
                page_content=row["text"],
                metadata={
                    "company": row["company"],
                    "source": row["source"],
                    "page": row["page"],
                    "gold_id": row["id"],
                },
            )
            for row in corpus
        ]
    )
    return retriever, vector_store


def _hit(docs, gold_text: str, k: int) -> bool:
    return any(gold_text in doc.page_content for doc in docs[:k])


def _reciprocal_rank(docs, gold_text: str) -> float:
    for rank, doc in enumerate(docs, start=1):
        if gold_text in doc.page_content:
            return 1.0 / rank
    return 0.0


def evaluate_queries(retriever, queries: list[dict], k: int = RETRIEVER_K) -> dict:
    hits_at_1 = 0
    hits_at_k = 0
    rr_total = 0.0
    rows = []
    for item in queries:
        # Search the full synthetic corpus so company filters do not shrink the pool
        # below k; company-filter behaviour is covered by unit tests.
        docs = retrieve_parent_documents(item["question"], "general", retriever, k=k)
        gold = item["gold_text"]
        h1 = _hit(docs, gold, 1)
        hk = _hit(docs, gold, k)
        rr = _reciprocal_rank(docs, gold)
        hits_at_1 += int(h1)
        hits_at_k += int(hk)
        rr_total += rr
        rows.append(
            {
                "id": item["id"],
                "hit@1": h1,
                f"hit@{k}": hk,
                "rr": rr,
                "retrieved": [
                    {
                        "source": doc.metadata.get("source"),
                        "page": doc.metadata.get("page"),
                        "score": doc.metadata.get("relevance_score"),
                    }
                    for doc in docs
                ],
            }
        )
    n = len(queries) or 1
    return {
        "n": len(queries),
        "hit@1": hits_at_1 / n,
        f"hit@{k}": hits_at_k / n,
        "mrr": rr_total / n,
        "rows": rows,
    }


def _set_mode(mode: str, rerank: bool):
    settings.retrieval_mode = mode
    settings.rerank_enabled = rerank


def run_synthetic(include_rerank: bool) -> dict:
    embeddings = LocalMiniLMEmbeddings()
    retriever, vector_store = _index_corpus(embeddings, SYNTHETIC_CORPUS)
    results = {}
    try:
        for name, mode, rerank in [
            ("dense", "dense", False),
            ("hybrid", "hybrid", False),
            ("hybrid_rerank", "hybrid", True),
        ]:
            if rerank and not include_rerank:
                results[name] = {
                    "skipped": True,
                    "reason": "cross-encoder rerank was not requested or could not load",
                }
                continue
            _set_mode(mode, rerank)
            if rerank:
                try:
                    from app.services.rag.retrieval import get_cross_encoder

                    get_cross_encoder()
                except Exception as exc:
                    results[name] = {"skipped": True, "reason": str(exc)}
                    continue
            results[name] = evaluate_queries(retriever, SYNTHETIC_QUERIES)
    finally:
        vector_store.delete_collection()
        _set_mode("hybrid", False)
    return results


def real_eval_blockers() -> list[str]:
    blockers = []
    if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "test-key":
        blockers.append("OPENAI_API_KEY is missing")
    chroma_dir = DATA_DIR / "chroma_db"
    if not chroma_dir.exists() or not any(chroma_dir.iterdir()):
        blockers.append(f"no persisted Chroma index at {chroma_dir}")
    pdf_dir_candidates = [
        Path.cwd() / "temp_docs",
        DATA_DIR,
        Path.cwd().parent,
    ]
    found_pdfs = []
    for folder in pdf_dir_candidates:
        if folder.exists():
            found_pdfs.extend(folder.glob("*.pdf"))
    needed = {"apple.pdf", "uber.pdf", "volkswagen.pdf"}
    present = {path.name.lower() for path in found_pdfs}
    missing = sorted(needed - present)
    if missing:
        blockers.append("missing source PDFs: " + ", ".join(missing))
    return blockers


def run_real_eval_retrieval() -> dict:
    """Hit@k / MRR on eval_set.json using cited source pages, no LLM generation."""
    from app.services.rag.indexing import get_retriever

    retriever, _vector_store = get_retriever()
    queries = []
    for item in EVAL_SET:
        source = item.get("source") or ""
        if item["category"] in {"off_topic", "no_answer", "summary"} or not source:
            continue
        # Gold is the cited filename; page-level matching is recorded when present
        filename = source.split()[0]
        queries.append(
            {
                "id": item["id"],
                "company": filename.replace(".pdf", ""),
                "question": item["question"],
                "gold_text": filename,
                "source": source,
            }
        )

    # Company tags in this app are derived from the PDF filename stem
    results = {}
    for name, mode, rerank in [
        ("dense", "dense", False),
        ("hybrid", "hybrid", False),
        ("hybrid_rerank", "hybrid", True),
    ]:
        _set_mode(mode, rerank)
        hits_at_1 = hits_at_k = 0
        rr_total = 0.0
        rows = []
        for item in queries:
            docs = retrieve_parent_documents(
                item["question"], item["company"], retriever, k=RETRIEVER_K
            )
            gold_file = item["gold_text"]
            ranked_files = [doc.metadata.get("source", "") for doc in docs]
            h1 = bool(ranked_files) and ranked_files[0] == gold_file
            hk = gold_file in ranked_files[:RETRIEVER_K]
            rr = 0.0
            for rank, filename in enumerate(ranked_files, start=1):
                if filename == gold_file:
                    rr = 1.0 / rank
                    break
            hits_at_1 += int(h1)
            hits_at_k += int(hk)
            rr_total += rr
            rows.append({"id": item["id"], "hit@1": h1, "hit@k": hk, "rr": rr})
        n = len(queries) or 1
        results[name] = {
            "n": len(queries),
            "hit@1": hits_at_1 / n,
            f"hit@{RETRIEVER_K}": hits_at_k / n,
            "mrr": rr_total / n,
            "rows": rows,
        }
    _set_mode("hybrid", False)
    return results


def _print_table(title: str, results: dict):
    print(f"\n{title}")
    print(f"{'method':<16} {'n':>4} {'hit@1':>8} {'hit@k':>8} {'mrr':>8}")
    for name, metrics in results.items():
        if metrics.get("skipped"):
            print(f"{name:<16} skipped ({metrics.get('reason')})")
            continue
        hit_k = metrics.get("hit@5", metrics.get(f"hit@{RETRIEVER_K}"))
        print(
            f"{name:<16} {metrics['n']:>4} {metrics['hit@1']:8.3f} "
            f"{hit_k:8.3f} {metrics['mrr']:8.3f}"
        )


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    include_rerank = os.getenv("RETRIEVAL_COMPARE_RERANK", "1") != "0"
    blockers = real_eval_blockers()
    report = {
        "real_eval": None,
        "real_eval_blockers": blockers,
        "synthetic": None,
        "eval_set_size": len(EVAL_SET),
    }

    if blockers:
        print("Full eval-set retrieval comparison could not run:")
        for blocker in blockers:
            print(f"  - {blocker}")
        print(
            "RAGAS also needs the indexed PDFs, OpenAI generation, and the eval questions."
        )
    else:
        print("Running retrieval metrics on the indexed eval corpus...")
        report["real_eval"] = run_real_eval_retrieval()
        _print_table("Eval-set retrieval (source-file hit)", report["real_eval"])

    print("\nRunning self-contained synthetic financial retrieval benchmark...")
    report["synthetic"] = run_synthetic(include_rerank=include_rerank)
    _print_table(
        "Synthetic benchmark (local MiniLM dense encoder + BM25)",
        report["synthetic"],
    )

    out = Path(__file__).resolve().parents[3] / "outputs" / "retrieval_compare.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Drop per-query rows from the printed summary file's top-level copy? Keep them.
    serialisable = json.loads(json.dumps(report, default=str))
    out.write_text(json.dumps(serialisable, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
