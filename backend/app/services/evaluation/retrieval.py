"""Retrieval check: does the retriever return the chunk that holds each answer?

Every eval question with `evidence` (text from the PDF that the answer needs) runs through the real
retriever_agent on the app's index, once per retrieval mode. A question is a hit when a returned
chunk contains the evidence; MRR also rewards ranking it first. No LLM calls, only query embeddings.
Logs one run per mode to the MLflow experiment "document-qa-retrieval".

From backend/:
    uv run python -m app.services.evaluation.retrieval
    uv run python -m app.services.evaluation.retrieval --rerank   # also hybrid + cross-encoder
"""

import argparse
import hashlib
import json
import re
from contextlib import contextmanager

import mlflow
import pandas as pd

from app.core.config import settings
from app.services.evaluation.ragas import EVAL_SET
from app.services.evaluation.run import index_chunker, use_experiment
from app.services.rag.indexing import chunking_params, get_retriever
from app.services.workflow import agents as agents_module
from app.services.workflow.agents import HYBRID_CANDIDATES, RETRIEVER_K, WorkflowAgents

EXPERIMENT_NAME = "document-qa-retrieval"
MODES = ["dense", "hybrid"]
COMPANY_BY_PREFIX = {"apple": "apple", "uber": "uber", "vw": "volkswagen"}


def contains(text: str, needles: list[str]) -> bool:
    return any(needle in re.sub(r"\s+", " ", text) for needle in needles)


@contextmanager
def retrieval_mode(mode: str):
    previous_mode = agents_module.RETRIEVAL_MODE
    previous_rerank = settings.rerank_enabled
    if mode == "hybrid_rerank":
        agents_module.RETRIEVAL_MODE = "hybrid"
        settings.rerank_enabled = True
    else:
        agents_module.RETRIEVAL_MODE = mode
        settings.rerank_enabled = False
    try:
        yield
    finally:
        agents_module.RETRIEVAL_MODE = previous_mode
        settings.rerank_enabled = previous_rerank


def check_retrieval(mode: str, items: list[dict]) -> pd.DataFrame:
    """One row per question: the rank of the first returned chunk with the evidence (None: missed)."""
    agents = WorkflowAgents(llm=None)  # retriever_agent never calls the LLM
    retriever, _ = get_retriever()
    parents = [
        p for p in retriever.docstore.mget(list(retriever.docstore.yield_keys())) if p
    ]

    rows = []
    with retrieval_mode(mode):
        for item in items:
            company = COMPANY_BY_PREFIX[item["id"].split("-")[0]]
            state = agents.retriever_agent(
                {"query": item["question"], "company": company, "query_type": "rag"}
            )
            docs = state["retriever_results"]
            rank = next(
                (
                    r
                    for r, d in enumerate(docs, 1)
                    if contains(d.page_content, item["evidence"])
                ),
                None,
            )
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "rank": rank,
                    # Not in the index at all: the evidence string or the text extraction is off
                    "in_index": any(
                        contains(p.page_content, item["evidence"]) for p in parents
                    ),
                    "context_chars": sum(len(d.page_content) for d in docs),
                }
            )
    return pd.DataFrame(rows)


def retrieval_metrics(df: pd.DataFrame) -> dict:
    hit = df["rank"].notna()
    reciprocal_rank = (1 / df["rank"]).fillna(0)
    metrics = {
        "hit_rate": hit.mean(),
        "mrr": reciprocal_rank.mean(),
        "mean_context_chars": df["context_chars"].mean(),
        "not_in_index": int((~df["in_index"]).sum()),
    }
    for category, group in df.groupby("category"):
        metrics[f"hit_rate/{category}"] = hit[group.index].mean()
        metrics[f"mrr/{category}"] = reciprocal_rank[group.index].mean()
    return {key: float(value) for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="also score hybrid retrieval with the optional cross-encoder reranker",
    )
    args = parser.parse_args()
    modes = list(MODES)
    if args.rerank or settings.rerank_enabled:
        modes.append("hybrid_rerank")

    items = [item for item in EVAL_SET if item.get("evidence")]
    results = {mode: check_retrieval(mode, items) for mode in modes}
    metrics = {mode: retrieval_metrics(df) for mode, df in results.items()}

    use_experiment(EXPERIMENT_NAME)
    _, vector_store = get_retriever()
    chunker = index_chunker(vector_store)
    evidence_sha = hashlib.sha256(
        json.dumps({i["id"]: i["evidence"] for i in items}, sort_keys=True).encode()
    ).hexdigest()[:12]
    for mode, df in results.items():
        with mlflow.start_run(run_name=f"{chunker}-{mode}"):
            mlflow.log_params(
                {
                    **chunking_params(chunker),
                    "retrieval_mode": mode,
                    "retriever_k": RETRIEVER_K,
                    "hybrid_candidates": HYBRID_CANDIDATES,
                    "rerank_enabled": mode == "hybrid_rerank",
                    "rerank_model": settings.rerank_model,
                    "rerank_candidate_k": settings.rerank_candidate_k,
                    "questions": len(df),
                    "evidence_sha": evidence_sha,
                }
            )
            mlflow.log_metrics(metrics[mode])
            mlflow.log_text(df.to_csv(index=False), "retrieval.csv")

    print(pd.DataFrame(metrics).round(3).to_string())
    side_by_side = pd.concat(
        {
            mode: df.set_index(["id", "category"])["rank"]
            for mode, df in results.items()
        },
        axis=1,
    )
    changed = side_by_side[
        side_by_side["dense"].fillna(0) != side_by_side["hybrid"].fillna(0)
    ]
    print(
        f"\nQuestions whose rank changed (rank of the first chunk with the evidence):\n{changed}"
    )
    if "hybrid_rerank" in side_by_side:
        reranked = side_by_side[
            side_by_side["hybrid"].fillna(0) != side_by_side["hybrid_rerank"].fillna(0)
        ]
        print(
            "\nQuestions whose rank changed with rerank "
            f"(hybrid vs hybrid_rerank):\n{reranked}"
        )
    print(f"\nLogged to MLflow experiment '{EXPERIMENT_NAME}'")


if __name__ == "__main__":
    main()
