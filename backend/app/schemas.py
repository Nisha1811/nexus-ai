"""Pydantic v2 request and response schemas for NexusAI."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    doc_type: Literal["document", "dataset"]
    chunk_count: int = 0
    row_count: int = 0
    columns: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    chunk_id: str
    source: str
    score: float
    snippet: str
    retrieval_method: str = "hybrid_rrf"


class AgentStep(BaseModel):
    agent: str
    status: Literal["completed", "retried", "skipped"] = "completed"
    summary: str
    duration_ms: float
    details: dict[str, Any] = Field(default_factory=dict)


class CriticReport(BaseModel):
    groundedness_score: float = Field(..., ge=0.0, le=1.0)
    verdict: Literal["PASS", "REVISED", "WARN"]
    unsupported_claims: list[str] = Field(default_factory=list)
    notes: str = ""


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    session_id: str = "default"
    top_k: int = Field(default=5, ge=1, le=20)
    provider: str | None = None


class QueryResponse(BaseModel):
    query: str
    session_id: str
    intent: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    data_insights: dict[str, Any] = Field(default_factory=dict)
    agent_trace: list[AgentStep] = Field(default_factory=list)
    critic: CriticReport
    total_latency_ms: float
    estimated_tokens: int
    provider_used: str


class EvalCaseResult(BaseModel):
    question: str
    expected_keywords: list[str]
    context_relevance: float
    faithfulness: float
    keyword_recall: float
    latency_ms: float
    passed: bool


class EvalSummaryResponse(BaseModel):
    total_cases: int
    pass_rate: float
    avg_context_relevance: float
    avg_faithfulness: float
    avg_keyword_recall: float
    avg_latency_ms: float
    results: list[EvalCaseResult]
