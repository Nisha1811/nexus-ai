# NexusAI — Multi-Agent Hybrid RAG & Data Intelligence Platform

An enterprise-grade AI copilot that reasons across **unstructured documents** (PDF, Markdown, TXT) and **structured tabular datasets** (CSV) using a **5-stage Multi-Agent State-Graph**, **Hybrid RAG (Dense + BM25 + Reciprocal Rank Fusion + Reranking)**, **Pandas Analytics**, and a **Critic Hallucination-Guard** with automated evaluation.

---

## Architecture

```mermaid
flowchart LR
    U[User Query + Docs/CSVs] --> P[PlannerAgent]
    P -->|Document Sub-task| R[RetrieverAgent: Dense + BM25 + RRF]
    P -->|Data Sub-task| D[DataAnalystAgent: Pandas + Z-Score]
    R --> S[SynthesizerAgent: OpenAI / Gemini / Ollama / Demo]
    D --> S
    S --> C[CriticAgent: Groundedness Guard]
    C -->|Score < 0.55| S
    C -->|PASS / REVISED| O[SSE Streamed Cited Response]
```

## Key Engineering Highlights
- **Hybrid RAG Pipeline**: Combines TF-IDF cosine similarity (dense) + `BM25Okapi` (sparse) + **Reciprocal Rank Fusion (RRF)** + cross-signal reranking with chunk-level `[chunk_id]` citations.
- **Multi-Agent Orchestrator**: Coordinates `PlannerAgent`, `RetrieverAgent`, `DataAnalystAgent`, `SynthesizerAgent`, and `CriticAgent` with real-time **Server-Sent Events (SSE)** streaming.
- **Safe Pandas Data Analyst**: Computes group-by aggregations, period-over-period % changes, and Z-score statistical anomalies without unsafe `eval()`/`exec()`.
- **Hallucination Guardrail**: Verifies answer claims against retrieved evidence, computes a groundedness score, and triggers a self-correction pass when needed.
- **Pluggable LLM Layer**: Supports **OpenAI**, **Google Gemini**, **Ollama (local)**, and a deterministic **Demo/Offline mode** so the full pipeline runs out-of-the-box with zero API keys.
- **Automated RAG Evaluation**: Built-in benchmark suite measuring **Context Relevance**, **Critic Faithfulness**, **Keyword Recall**, and **Latency**.

---

## Quick Start

### 1. Backend (FastAPI + Python 3.12)
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (React + Vite + Tailwind)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Sample enterprise reports and quarterly sales CSVs are auto-loaded on startup.

### 3. Run Automated Tests
```bash
cd backend
pytest -v
```

### 4. Docker Compose
```bash
docker compose up --build
```

---

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health, provider status, and index counts |
| `GET` | `/api/documents` | List indexed documents and CSV datasets |
| `POST` | `/api/upload` | Upload `.pdf`, `.md`, `.txt`, or `.csv` |
| `POST` | `/api/query` | Run multi-agent pipeline (JSON response) |
| `POST` | `/api/query/stream` | Stream live agent steps via SSE |
| `POST` | `/api/eval/run` | Execute automated RAG & agent evaluation benchmark |

---

## Resume Bullet Points (Ready to Use)
- *Engineered **NexusAI**, a multi-agent Hybrid RAG and Pandas data intelligence platform using **FastAPI**, **React/TypeScript**, and **scikit-learn/BM25**, combining dense+sparse retrieval with Reciprocal Rank Fusion (RRF) and cross-signal reranking.*
- *Designed a 5-agent orchestration pipeline (Planner, Retriever, Pandas Data Analyst, Synthesizer, Critic) with **SSE real-time streaming** and an automated **Hallucination-Guard** self-correction loop.*
- *Built a RAGAS-style evaluation suite measuring context relevance, faithfulness, keyword recall, and end-to-end latency, backed by `pytest` CI/CD workflows and Docker Compose.*
