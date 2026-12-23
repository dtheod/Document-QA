from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from app.core.config import settings
from app.services.rag.hybrid import bm25_rank, reciprocal_rank_fusion
from app.services.rag.indexing import get_retriever
from app.services.rag.rerank import rerank_ids
from huggingface_hub import InferenceClient
from app.utils import (
    load_prompt_from_yaml,
    get_company_docs,
    get_indexed_companies,
    citation_label,
)
from app.models.schemas import State, ClassificationOutput, JudgeOutput
import logging

logger = logging.getLogger(__name__)

# Number of child chunks the retriever fetches per query
RETRIEVER_K = 5
# "dense": vector search only. "hybrid": vector search plus BM25 keyword search, merged with
# reciprocal rank fusion. Hybrid returned the evidence for every eval question (dense: 35 of 37) and
# ranked it higher (MRR 0.87 vs 0.77); see "Results" in the README. Compare them with:
#   uv run python -m app.services.evaluation.retrieval
RETRIEVAL_MODE = "hybrid"
# Chunks each search contributes to the fusion, before the best RETRIEVER_K are kept
HYBRID_CANDIDATES = 20


def search_children(vector_store, query: str, company_filter: dict | None):
    """The RETRIEVER_K best child chunks, best first, each with its vector distance
    (None for a chunk that only the keyword search found)."""
    rerank = RETRIEVAL_MODE != "dense" and settings.rerank_enabled
    if RETRIEVAL_MODE == "dense":
        k = RETRIEVER_K
    elif rerank:
        k = max(HYBRID_CANDIDATES, settings.rerank_candidate_k)
    else:
        k = HYBRID_CANDIDATES
    dense = vector_store.similarity_search_with_score(query, k=k, filter=company_filter)
    if RETRIEVAL_MODE == "dense":
        return dense

    distances = {doc.id: distance for doc, distance in dense}
    chunks = {doc.id: doc for doc, _ in dense}
    # BM25 over the company's chunks, rebuilt per query: a few hundred chunks take milliseconds
    # and the scores stay in step with uploads
    corpus = vector_store.get(where=company_filter, include=["documents", "metadatas"])
    keyword = []
    for i in bm25_rank(query, corpus["documents"])[:k]:
        chunk_id = corpus["ids"][i]
        keyword.append(chunk_id)
        chunks.setdefault(
            chunk_id,
            Document(
                id=chunk_id,
                page_content=corpus["documents"][i],
                metadata=corpus["metadatas"][i],
            ),
        )
    fused = reciprocal_rank_fusion([list(distances), keyword])
    if rerank:
        fused = rerank_ids(
            query,
            fused,
            {chunk_id: chunks[chunk_id].page_content for chunk_id in fused},
        )
    fused = fused[:RETRIEVER_K]
    return [(chunks[chunk_id], distances.get(chunk_id)) for chunk_id in fused]


class WorkflowAgents:
    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def injection_agent(self, state: State) -> State:
        """
        This agent will take as input the user raw query and return SAFE OR INJECTION
        based on the query.
        """
        query = state["query"]
        logger.info(f"--- Injection Agent --- Query: {query}")
        try:
            client = InferenceClient(
                provider="hf-inference",
                api_key=settings.hf_token,
            )

            result = client.text_classification(
                query,
                model="protectai/deberta-v3-base-prompt-injection-v2",
            )
            dicts = {}
            for injection_type in result:
                dicts[injection_type.label] = injection_type.score

            query_type = max(dicts, key=dicts.get)
        except Exception as e:
            # Fail closed: an unchecked query is not a safe query
            logger.error(f"Failed to load Huggingface model: {e}")
            query_type = "UNAVAILABLE"

        if query_type == "INJECTION":
            state["response"] = (
                "Your question was blocked because it looks like a prompt "
                "injection attempt. Please rephrase it."
            )
        elif query_type == "UNAVAILABLE":
            state["response"] = (
                "Your question could not be safety-checked because the prompt "
                "injection check is unavailable, so it was not processed. "
                "Please try again later."
            )

        state["query_safety_type"] = query_type
        logger.info(f"--- Injection Agent --- Safety Type: {query_type}")
        return state

    def contextualize_agent(self, state: State) -> State:
        """
        Contextualize the query using chat history.
        """
        query = state["query"]
        chat_history = state.get("chat_history", [])

        if not chat_history:
            return state

        logger.info(f"--- Contextualize Agent --- Chat History: {len(chat_history)}")

        # Format chat history for prompt
        history_str = "\n".join(
            [f"{msg['role']}: {msg['content']}" for msg in chat_history]
        )

        # Load prompt
        contextualize_prompt = load_prompt_from_yaml(
            yml_type="rag_core.yml", prompt_id="contextualize_prompt_v1"
        )

        chain = contextualize_prompt | self.llm
        response = chain.invoke({"chat_history": history_str, "query": query})

        refined_query = response.content
        state["query"] = refined_query
        logger.info(f"--- Contextualize Agent --- Refined Query: {refined_query}")

        return state

    def classification_agent(self, state: State) -> State:
        """
        This agent will take as input the raw query and decide if the question refers to financials or general.
        """
        query = state["query"]
        logger.info(f"--- Classification Agent --- Query: {query}")

        # Load prompt from YAML
        classification_prompt = load_prompt_from_yaml(
            yml_type="rag_core.yml", prompt_id="classification_prompt_v1"
        )

        structured_llm = self.llm.with_structured_output(ClassificationOutput)

        _, vector_store = get_retriever()
        companies = get_indexed_companies(vector_store)

        chain = classification_prompt | structured_llm
        response = chain.invoke(
            {"query": query, "companies": "\n".join(f"- {c}" for c in companies)}
        )

        # Anything that is not an indexed company would make the filter match nothing
        company = response.company if response.company in companies else "general"
        query_type = response.query_type

        state["company"] = company
        state["query_type"] = query_type
        logger.info(
            f"--- Classification Agent --- Company: {company}, Type: {query_type}"
        )
        return state

    def retriever_agent(self, state: State) -> State:
        query = state["query"]
        company = state["company"].lower()
        query_type = state["query_type"]
        logger.info(
            f"--- Retriever Agent --- Query: {query}, Company: {company}, Type: {query_type}"
        )

        retriever, _ = get_retriever()

        company_filter = None
        if company not in ["unknown", "general"]:
            company_filter = {"company": company}

        # 1) Get the best child chunks from Chroma, best first
        children = search_children(retriever.vectorstore, query, company_filter)

        # Parents in the order of their best child; dense results come sorted by distance, so in
        # dense mode this is the most similar parent first
        doc_id_to_score = {}
        for child_doc, distance in children:
            parent_id = child_doc.metadata.get("doc_id")
            if not parent_id:
                continue
            best = doc_id_to_score.get(parent_id)
            if parent_id not in doc_id_to_score or (
                distance is not None and (best is None or distance < best)
            ):
                doc_id_to_score[parent_id] = distance

        # 2) Fetch parent docs from docstore
        retrieved_docs = []

        if doc_id_to_score:
            parent_ids = list(doc_id_to_score)
            parent_docs = retriever.docstore.mget(parent_ids)

            for pid, p_doc in zip(parent_ids, parent_docs):
                if not p_doc:
                    continue

                distance = doc_id_to_score.get(pid)

                # Optional: convert to similarity (None for a keyword-only match)
                similarity = 1 / (1 + distance) if distance is not None else None

                p_doc.metadata["distance"] = distance
                p_doc.metadata["relevance_score"] = similarity

                retrieved_docs.append(p_doc)

        state["retriever_results"] = retrieved_docs
        logger.info(f"--- Retriever Agent --- Retrieved {len(retrieved_docs)} docs")

        return state

    def summarisation_agent(self, state: State) -> State:
        """Summarisation agent using Map-Reduce for efficiency."""
        query = state["query"]
        company = state["company"]
        logger.info(f"--- Summarisation Agent --- Query: {query}, Company: {company}")

        _, vector_store = get_retriever()

        # Fetch all docs for the company
        company_docs = get_company_docs(vector_store, company)
        logger.info(f"--- Summarisation Agent --- Found {len(company_docs)} docs")

        # Load prompt from YAML
        rag_prompt = load_prompt_from_yaml(
            yml_type="rag_core.yml", prompt_id="summarisation_prompt_v1"
        )

        # Standard chain
        chain = rag_prompt | self.llm

        # Simple strategy: If too many docs, use Map-Reduce
        # But first, satisfy the requirement: "retrieved_results in the state. maximum 5 documents"
        state["retriever_results"] = company_docs[:5] if company_docs else []

        if not company_docs:
            state["response"] = "No documents found for this company."
            return state

        # Batch Aggregation (Map-Reduce)
        batch_size = 20
        if len(company_docs) > batch_size:
            logger.info("--- Summarisation Agent --- Triggering Map-Reduce")

            # 1. Map Step: Summarize chunks in batches
            batches = [
                company_docs[i : i + batch_size]
                for i in range(0, len(company_docs), batch_size)
            ]

            # Prepare inputs for batch processing
            batch_inputs = [{"query": query, "context": b} for b in batches]

            # Run in parallel (threaded)
            batch_responses = chain.batch(batch_inputs)

            # Extract content
            intermediate_summaries = [res.content for res in batch_responses]
            combined_text = "\n\n".join(intermediate_summaries)

            # 2. Reduce Step: Summarize the summaries
            final_response = chain.invoke({"query": query, "context": combined_text})
            response_content = final_response.content

        else:
            # standard approach for small doc counts
            response = chain.invoke({"query": query, "context": company_docs})
            response_content = response.content

        state["response"] = response_content
        logger.info("--- Summarisation Agent --- Response generated")

        return state

    def qa_agent(self, state: State) -> State:
        """Stub for qa agent."""
        query = state["query"]
        retriever_results = state["retriever_results"]
        logger.info(f"--- QA Agent --- Query: {query}, Docs: {len(retriever_results)}")

        # Load prompt from YAML
        rag_prompt = load_prompt_from_yaml(
            yml_type="rag_core.yml", prompt_id="qa_agent_v1"
        )

        # Prepare context from retrieved docs
        context_text = "\n\n".join(
            [
                f"{citation_label(doc.metadata)}\n{doc.page_content}"
                for doc in retriever_results
            ]
        )

        chain = rag_prompt | self.llm
        response = chain.invoke({"query": query, "context": context_text})

        state["response"] = response.content
        return state

    def general_agent(self, state: State) -> State:
        """Stub for general agent."""
        query = state["query"]
        logger.info(f"--- General Agent --- Query: {query}")

        # Load prompt from YAML
        rag_prompt = load_prompt_from_yaml(
            yml_type="rag_core.yml", prompt_id="general_agent_v1"
        )

        chain = rag_prompt | self.llm
        response = chain.invoke({"query": query})

        state["response"] = response.content
        state["retriever_results"] = []
        return state

    def judge_agent(self, state: State) -> State:
        """Judge agent that validates the response."""
        query = state["query"]
        response = state["response"]
        retrieved_docs = state["retriever_results"]

        # Load prompt from YAML
        rag_prompt = load_prompt_from_yaml(
            yml_type="rag_eval.yml", prompt_id="judge_agent_v1"
        )

        structured_llm = self.llm.with_structured_output(JudgeOutput)

        chain = rag_prompt | structured_llm
        result = chain.invoke(
            {"query": query, "answer": response, "retrieved_docs": retrieved_docs}
        )

        state["judge_result"] = result.is_valid
        state["judge_feedback"] = result.feedback

        logger.info(
            f"--- Judge Agent --- Valid: {result.is_valid}, Feedback: {result.feedback}"
        )
        return state
