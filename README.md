
## Overview

This project provides a robust Document Chatbot utilizing a **FastAPI** backend and a **React (Vite)** frontend. It leverages **LangGraph** for orchestrated agent workflows and **RAGAS** for automated evaluation of retrieval and generation quality.

### Key Features

- 📤 **Multi-Document Upload**: Upload multiple PDF documents (e.g., Apple, Uber, Volkswagen financial reports) for indexing.
- 💬 **Intelligent Chat**: Ask complex questions and receive context-aware answers citing specific documents.
- 🕵️ **Agentic Workflow**: Uses a graph of agents (Classifier, Retriever, Summarizer, Judge) to handle different query types.
- ⚖️ **Automated Evaluation**: Integrated **RAGAS** suite to audit response quality (faithfulness, relevancy, correctness) against ground truth.
- 📝 **Judge Feedback**: Real-time feedback from a "Judge" agent on the quality of the generated answer.
- 🔍 **Tracing**: Optional **MLflow** traces of every chat request (prompts, retrieved chunks, answers).

---

## Architecture

The system uses a sophisticated agent workflow:

```mermaid
flowchart TD
    query([Question + chat history]) --> contextualizer
    contextualizer["<b>Contextualizer</b><br/>rewrites a follow-up as a standalone question"] --> classifier
    classifier{"<b>Classifier</b><br/>query type and company"}
    classifier -- rag --> retriever
    classifier -- summarize --> summarisation
    classifier -- other --> general
    retriever[("<b>Retriever</b><br/>vector + BM25 keyword search, parent documents")]
    retriever --> qa
    qa["<b>QA agent</b><br/>answers from the context, citing document and page"] --> judge
    summarisation["<b>Summarisation agent</b><br/>map-reduce summary of a document"] --> judge
    general["<b>General agent</b><br/>answers without documents"] --> answer
    judge["<b>Judge</b><br/>checks the answer against the context"] --> answer
    answer([Answer, sources and judge verdict])

    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
    classDef store fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    class contextualizer,classifier,qa,summarisation,general,judge llm
    class retriever store
```

Purple steps call the LLM; the blue step searches the index. The diagram mirrors the graph in
`backend/app/services/workflow/builder.py`.

1.  **Contextualizer**: Rewrites a follow-up question into a standalone one using the chat history.
2.  **Classifier**: Routes the query to retrieval (RAG), summarization or a general answer.
3.  **Retriever**: Hybrid search: ChromaDB vector search plus BM25 keyword search, merged with
    reciprocal rank fusion; returns the parent chunks of the best matches (see [Results](#results)).
4.  **QA / Summarization**: Writes the answer from the retrieved context, citing document and page.
5.  **Judge**: Verifies the answer against the retrieved context before returning it to the user.

An optional local prompt-injection check (`injection_agent`) can run before the contextualizer.
It is **off by default** (`INJECTION_GUARD_ENABLED=false`) so the pipeline and the results below
stay unchanged. When enabled, it uses LLM Guard's PromptInjection scanner with
`protectai/deberta-v3-base-prompt-injection-v2` on CPU and refuses the query if it is flagged.
Set `INJECTION_GUARD_SCAN_CHUNKS=true` as well to scan retrieved parent chunks for indirect
injection. See [Prompt-injection guard](#prompt-injection-guard).

---

## Project Structure

```
Document-QA/
├── backend/                    # FastAPI Backend
│   ├── app/                    # Main application package
│   │   ├── api/                # API layer
│   │   │   └── routers/        # API route handlers
│   │   │       ├── chat.py     # Chat endpoints
│   │   │       ├── documents.py # Document upload
│   │   │       └── evaluation.py # RAGAS evaluation
│   │   ├── core/               # Core configuration
│   │   │   └── config.py       # Environment variables
│   │   ├── models/             # Data models
│   │   │   └── schemas.py      # Pydantic schemas
│   │   ├── services/           # Business logic
│   │   │   ├── workflow/       # LangGraph agents
│   │   │   │   ├── agents.py   # Agent implementations
│   │   │   │   ├── graph.py    # Workflow graph
│   │   │   │   └── chat.py     # Chat service
│   │   │   ├── rag/            # RAG functionality
│   │   │   │   ├── indexing.py # Chunking and indexing
│   │   │   │   └── hybrid.py   # BM25 and rank fusion
│   │   │   └── evaluation/     # Evaluation
│   │   │       ├── eval_set.json # 45 questions with ground truths and evidence
│   │   │       ├── ragas.py    # RAGAS metrics
│   │   │       ├── run.py      # Evaluation runner (logs to MLflow)
│   │   │       ├── retrieval.py # Retrieval check (dense vs hybrid)
│   │   │       └── dataset.py  # MLflow evaluation dataset
│   │   ├── main.py             # FastAPI app entry
│   │   └── utils.py            # Shared utilities
│   ├── data/                   # Local data (not in git)
│   │   ├── chroma_db/          # Vector database
│   │   ├── doc_store/          # Parent-document store
│   │   └── mlflow/             # MLflow runs, traces and datasets
│   ├── prompts/                # YAML prompt templates
│   │   ├── rag_core.yml        # Core RAG prompts
│   │   └── rag_eval.yml        # Judge prompt
│   ├── scripts/
│   │   └── mlflow-server.sh    # MLflow UI and tracking server
│   ├── tests/                  # Test files
│   └── pyproject.toml          # Python dependencies
├── frontend/                   # React + Vite Frontend
│   ├── components/             # React components
│   ├── services/               # API client
│   ├── App.tsx                 # Main app component
│   └── package.json            # Node dependencies
├── notebooks/                  # Retrieval and chunker comparison
├── .github/workflows/          # CI: Docker builds and tests
├── docker-compose.yml          # Docker orchestration
└── .env                        # Environment variables
```

---

## Prerequisites

Ensure the following are installed:

- **Docker** & **Docker Compose**
- **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)** (for local dev)
- **Node.js 18+** (for local dev)

---

## Setup and Run

### 🐳 Using Docker (Recommended)

1.  **Clone the repository**
    ```bash
    git clone <repo-url>
    cd document-qa
    ```

2.  **Environment Setup**
    - Create a `.env` file in the root directory.
    - Add your API keys:
      ```env
      OPENAI_API_KEY=your_key_here
      OPENAI_MODEL_NAME=gpt-4o
      EMBEDDING_MODEL=text-embedding-3-small
      # Optional local injection guard (off by default). Needs: cd backend && uv sync --group injection
      # INJECTION_GUARD_ENABLED=true
      # INJECTION_GUARD_SCAN_CHUNKS=true
      ```
    - Optional: `CORS_ORIGINS` (comma-separated origins allowed to call the API) and
      `MLFLOW_TRACKING_URI` (see step 5).

3.  **Run the Application**
    ```bash
    docker-compose up --build
    ```

4.  **Access the App**
    - **Frontend**: [http://localhost:5173](http://localhost:5173)
    - **Backend API**: [http://localhost:8000/docs](http://localhost:8000/docs)

5.  **Trace requests (optional)**
    Start the MLflow server on the host, before or after `docker-compose up`:
    ```bash
    backend/scripts/mlflow-server.sh
    ```
    Every chat request is then traced to the `document-qa-app` experiment at
    [http://localhost:5001](http://localhost:5001), next to the evaluation runs. If the server is not
    running when the backend starts, the backend logs a warning and runs without tracing;
    restart the backend once the server is up.

### 💻 Local Development

**Backend**:
```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000
```
To trace requests, start `scripts/mlflow-server.sh` and set `MLFLOW_TRACKING_URI=http://localhost:5001` in `.env`.

**Frontend**:
```bash
cd frontend
npm install
npm run dev
```

### Prompt-injection guard

The guard is additive and off unless you turn it on. Default installs do not pull `llm-guard`.

```bash
cd backend
uv sync --group injection
export INJECTION_GUARD_ENABLED=true          # scan the user query before the contextualizer
# export INJECTION_GUARD_SCAN_CHUNKS=true    # also scan retrieved parent chunks
uv run uvicorn app.main:app --reload --port 8000
```

The first enabled request downloads `protectai/deberta-v3-base-prompt-injection-v2`. No
`HF_TOKEN` is required. If the scanner cannot load, the request is refused (fail closed).

Measure false positives on the 45 eval questions, detection on `deepset/prompt-injections`,
and CPU latency (no OpenAI key needed):

```bash
cd backend
uv sync --group injection
uv run python -m app.services.evaluation.injection
```

The guard stays **off by default**. Measured with the command above (CPU, threshold 0.92):
false positives on the 45 eval questions **0/45**; `deepset/prompt-injections` test split
precision **1.00** / recall **0.317** (19/60 injections, 0/56 benign flagged); finance-styled
direct injections **4/5**; finance-styled indirect chunks **3/3**. Query scanning added
**63.8 ms p50 / 69.2 ms p95**. Scanning five 2,000-character chunks took **3.53 s p50**.
The RAGAS headline numbers above were measured with the guard off.

---

## Evaluation Suite

The evaluation runs the 45 questions in `backend/app/services/evaluation/eval_set.json` (over
`apple.pdf`, `uber.pdf` and `volkswagen.pdf`) through the workflow and scores them with **RAGAS**.
Index those three documents first.

### From the UI

1.  Navigate to the **Evaluations** tab in the UI.
2.  Click **"Start Document Audit"**.
3.  View detailed metrics:
    - **Faithfulness**: Is the answer derived from context?
    - **Answer Correctness**: Does it match ground truth?
    - **Context Recall**: Did we retrieve all necessary info?

A run takes many minutes, so the backend runs it as a background job: `POST /evaluate` starts it
(one run at a time) and `GET /evaluate` returns its status and results, which the frontend polls.
Chat keeps working meanwhile. A metric RAGAS could not score comes back as `null` and is hidden.

### From the command line (with MLflow)

```bash
cd backend
uv run python -m app.services.evaluation.run         # run the eval set and log it to MLflow
uv run python -m app.services.evaluation.run --retrieval-mode dense   # ... with another retrieval mode
uv run python -m app.services.evaluation.retrieval   # retrieval only: dense vs hybrid, no LLM calls
scripts/mlflow-server.sh                             # browse the runs at http://localhost:5001
```

Each evaluation run is logged to the `document-qa-eval` experiment with per-category metrics,
refusal accuracy, the judge's agreement with RAGAS, the per-question results and a link to the
`document-qa-eval-set` evaluation dataset. Retrieval runs go to `document-qa-retrieval`.

---

## Results

All numbers come from the MLflow runs in `backend/data/mlflow` and can be reproduced with the
commands above. Model `gpt-6-luna`, embeddings `text-embedding-3-small`, recursive chunking
(400-character children, 2,000-character parents), 5 child chunks retrieved per question.

### Answer quality

The full eval set with the default (hybrid) retrieval, scored by RAGAS:

| Category | n | Faithfulness | Answer relevancy | Answer correctness | Context precision | Context recall |
|---|---|---|---|---|---|---|
| `table_number` | 9 | 0.89 | 0.93 | 0.90 | 0.93 | 0.96 |
| `fact_lookup` | 7 | 1.00 | 0.91 | 0.87 | 0.82 | 1.00 |
| `period_comparison` | 6 | 0.94 | 0.93 | 0.81 | 0.97 | 0.92 |
| `exact_term` | 15 | 1.00 | 0.91 | 0.80 | 0.90 | 1.00 |
| `summary` | 1 | 0.00 | 0.42 | 0.36 | 0.00 | 0.00 |
| `no_answer` | 5 | 0.73 | 0.05 | 0.90 | 0.67 | 0.40 |
| `off_topic` | 2 | 0.33 | 0.00 | 0.50 | 0.00 | 0.50 |
| **All** | 45 | 0.89 | 0.77 | 0.82 | 0.82 | 0.87 |

**Refusal rate:** all 7 `no_answer` and `off_topic` questions were declined (refusal accuracy 100%),
and no answerable question was wrongly declined.

How to read it:
- Apart from the summary, one answer was wrong: `uber-04` (0.23) lists the three markets the
  release names as if they were all of them, where the release says "including" and gives no
  count. Every other answer scored below 0.8 is correct (each was read). Answer correctness still
  averages 0.84 for the answerable questions, not 1.0, because RAGAS scores a correct answer
  anywhere from about 0.5 to 1.0 depending on wording ("$3,093 million" vs "$3.093 billion") and
  on side details it leaves out, such as a prior-year figure in the ground truth.
- Answer relevancy is near 0 for `no_answer` and `off_topic` by design: a refusal does not
  address the question.
- The `summary` row is one question. The summary is built from all of Apple's chunks, but RAGAS is
  only given the first 5 as context, so its scores say little.
- These are single runs. Single-question scores move by up to 0.25 between runs on unchanged
  answers, so treat differences of a few hundredths in the averages as noise.

### Retrieval: dense vs hybrid

Does the retriever return the chunk that holds the answer? Each question with `evidence` in the
eval set (text from the PDF that the answer needs) runs through the real retriever. *Hit rate*:
the evidence is in one of the returned chunks. *MRR*: mean of 1 / rank of the first such chunk.
No LLM is involved, so these numbers do not vary between runs.

| | n | Dense hit rate | Hybrid hit rate | Dense MRR | Hybrid MRR |
|---|---|---|---|---|---|
| `table_number` | 9 | 1.00 | 1.00 | 0.73 | 0.82 |
| `fact_lookup` | 7 | 0.86 | 1.00 | 0.58 | 0.78 |
| `period_comparison` | 6 | 1.00 | 1.00 | 0.83 | 0.92 |
| `exact_term` | 15 | 0.93 | 1.00 | 0.87 | 0.92 |
| **All** | 37 | 0.95 | **1.00** | 0.77 | **0.87** |

Hybrid sends 7% more text to the QA agent (6,379 vs 5,945 characters per question).

BM25 comes from `rank-bm25` with `epsilon=0`, so words found in more than half of a company's
chunks get no weight. With the library's default, such words get a floor weight that ranked "in"
above "for", and the Q1 2023 Delivery revenue question (`uber-03`) lost its answer chunk.

The `exact_term` category was added to test hybrid search: 15 questions that name a specific term
from the documents (HKTaxi, Nuna, Powerloop, IONWAY, CARIAD, *vendor non-trade receivables*,
*purchases of marketable securities*, …). The questions and their evidence were written from the
PDFs before either mode was measured. Dense search handled them better than expected (14 of 15);
the largest gain came from the existing `fact_lookup` questions.

Hybrid changed the rank of 10 questions: 9 moved up, and `vw-05` moved down from rank 2 to rank 4.
End to end, the two answers that were wrong with dense retrieval both became correct:

| | Dense | Hybrid |
|---|---|---|
| Faithfulness | 0.92 | 0.89 |
| Answer relevancy | 0.74 | 0.77 |
| Answer correctness | 0.79 | 0.82 |
| Context precision | 0.76 | 0.82 |
| Context recall | 0.84 | 0.87 |
| Wrong answers (answer correctness < 0.5, summary excluded) | 2 | 1 |

The two wrong answers with dense retrieval were `apple-09` (the evidence was not retrieved, so the
answer quoted the wrong figure) and `apple-14` (not retrieved, so the answer was "I don't know").
The wrong hybrid answer, `uber-04`, is not a retrieval failure: hybrid ranked its evidence first
(dense: fifth), and the dense run, as well as an earlier hybrid run, answered it correctly. The
model words that answer differently from run to run.

### Chunking: recursive vs Docling

An earlier comparison with dense retrieval, over the 22 answerable questions that existed then
(`notebooks/retrieval_check.ipynb`; runs in the `document-qa-retrieval` experiment):

| Chunker | Hit rate | MRR | Embedded chunks | Context characters per question |
|---|---|---|---|---|
| **recursive** (PyPDF, 400/2,000 characters) | **0.95** | **0.71** | 461 | 5,983 |
| Docling `HybridChunker`, tables as triplets | 0.91 | 0.60 | 218 | 5,604 |
| Docling `HybridChunker`, tables as Markdown | 0.77 | 0.58 | 166 | 7,633 |

The app uses the recursive chunker. Docling's chunks are larger (one chunk is both embedded and
returned), so each embedding covers more text and matches a specific question less closely;
Markdown tables make that worse because table padding is cheap in tokens but long in text.

### The judge

The judge agent checks every RAG and summary answer against its context, but its verdict changes
nothing: a rejected answer is returned as is. Before acting on it, here is how often it is right,
against RAGAS (an answer below 0.5 answer correctness counts as wrong; refusal questions are left
out):

| | Dense run | Hybrid run |
|---|---|---|
| Answers judged | 38 | 38 |
| Correct answers rejected | 2 of 35 | 0 of 36 |
| Wrong answers accepted | 2 of 3 | 1 of 2 |

The judge rarely rejects a correct answer, but it accepted 3 of the 4 wrong answers across both
runs: the two that failed because retrieval missed the evidence (including an "I don't know") and
`uber-04`, which overstates what the source says. Its one consistent catch is the summary question. There are too few wrong answers to measure it properly; acting on its verdict (a warning
or a retry) needs a harder eval set first.

---

## Tests and CI

```bash
cd backend
uv run pytest -m "not integration"   # offline tests, no API keys needed
uv run pytest -m integration         # calls OpenAI, needs OPENAI_API_KEY in .env
```

On every pull request and push to `main`, GitHub Actions builds both Docker images and, once they
build, runs the offline tests (`.github/workflows/tests.yml`).

---

## Demo

<video src="backend/outputs/screen_docuAIapp.mov" controls="controls" style="max-width: 100%;">
  Your browser does not support the video tag.
</video>

---

## Future Work

**Speed and user experience**
- **Stream answers.** Add a streaming chat endpoint (server-sent events via LangGraph's `astream`)
  that sends step progress ("Searching uber.pdf…"), the sources and the answer tokens as they are
  generated, with the judge's verdict arriving last as a badge. Today the UI waits for the whole
  run. Traces show most of the wait is classification and retrieval, so progress updates matter
  more than token streaming for short answers; the open design question is how to flag an answer
  the judge rejects after the user has already read it.
- **Remove the slow first request.** The first chat after startup spent 38 s in retrieval (later
  requests: 2–4 s), most likely loading the index and the embedding client. Load them at startup.

**Answer quality**
- **Act on the judge's verdict, once it can be trusted.** The judge accepted the wrong answers the
  eval found (see [The judge](#the-judge)). Add questions that make the system fail, measure the
  judge on them, then warn or retry when it rejects an answer.
- **Reranking.** Hybrid search returns the evidence for every eval question, but not always at
  rank 1 (MRR 0.87). A cross-encoder reranker over the fused candidates could move it up; the
  retrieval check measures it without LLM calls.
- **Less noisy scoring.** Single-question RAGAS scores move by up to 0.25 between runs. Average
  several runs, or score answers by checking the expected figure instead of by an LLM.
- **Classifier routing.** 2 of the 30 eval questions were sent down the wrong path; the traces in
  MLflow show the classifier's input and output for each.
- **Prompt-injection check.** An optional local LLM Guard scanner is available behind
  `INJECTION_GUARD_ENABLED` (see [Prompt-injection guard](#prompt-injection-guard)). It stays off
  by default so existing eval numbers are unchanged.

**Frontend and deployment**
- **Production frontend.** Serve a built frontend with nginx and proxy `/api` to the backend,
  instead of the Vite dev server. The API URL is hard-coded in `frontend/services/api.ts`
  (`VITE_API_URL` in `docker-compose.yml` is ignored), and a same-origin proxy would remove the
  need for CORS.
- **Frontend type errors and CI.** `App.tsx` has type errors (`tsc --noEmit`); fix them and add a
  frontend type check to CI.
- **Durable evaluation jobs.** The UI's evaluation job lives in memory, so a backend restart loses
  a run in progress, and it is not logged to MLflow (only the command-line runner is).
