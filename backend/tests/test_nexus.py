"""Unit and integration tests for Hybrid RAG, Pandas Analyst, Multi-Agent Orchestrator, and API."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app, retriever, analyst
from app.rag.ingestion import chunk_text, generate_doc_id


def test_chunk_text_with_overlap():
    text = "Sentence one explains outages. " * 25
    chunks = chunk_text(text, doc_id="doc_1", source="test.md", chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 3
    assert all(c.source == "test.md" for c in chunks)


def test_api_health_and_sample_data_loaded():
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["indexed_chunks"] > 0
        assert data["loaded_datasets"] >= 1


def test_hybrid_query_and_critic_grounding():
    with TestClient(app) as client:
        resp = client.post(
            "/api/query",
            json={
                "query": "Which product had the biggest revenue drop in Q3 and what outage caused it?",
                "session_id": "test_session",
                "top_k": 4,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "hybrid"
        assert len(body["citations"]) > 0
        assert body["data_insights"]["available"] is True
        assert body["critic"]["groundedness_score"] >= 0.55
        assert len(body["agent_trace"]) == 5


def test_upload_csv_and_md():
    with TestClient(app) as client:
        csv_bytes = b"quarter,region,revenue_usd\nQ1,NA,100\nQ2,NA,150\n"
        r1 = client.post("/api/upload", files={"file": ("mini.csv", csv_bytes, "text/csv")})
        assert r1.status_code == 200
        assert r1.json()["row_count"] == 2

        md_bytes = b"# Policy\nAll AI responses must include grounded citations."
        r2 = client.post("/api/upload", files={"file": ("policy.md", md_bytes, "text/markdown")})
        assert r2.status_code == 200
        assert r2.json()["chunk_count"] >= 1


def test_eval_benchmark_endpoint():
    with TestClient(app) as client:
        resp = client.post("/api/eval/run")
        assert resp.status_code == 200
        summary = resp.json()
        assert summary["total_cases"] == 3
        assert summary["avg_faithfulness"] >= 0.55
