"""Multi-Agent State-Graph Orchestrator (Planner -> Retriever -> Analyst -> Synthesizer -> Critic)."""

import json
import re
import time
from typing import Any, AsyncGenerator

from app.agents.llm_client import LLMClient
from app.config import Settings
from app.data.analyst import DataAnalystEngine
from app.rag.hybrid_retriever import HybridRetriever, RetrievedChunk
from app.schemas import AgentStep, Citation, CriticReport, QueryResponse


class MultiAgentOrchestrator:
    """Coordinates specialized agents with hallucination-guard self-correction."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        analyst: DataAnalystEngine,
        llm: LLMClient,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.analyst = analyst
        self.llm = llm
        self._sessions: dict[str, list[dict[str, str]]] = {}

    def get_session_history(self, session_id: str) -> list[dict[str, str]]:
        return self._sessions.get(session_id, [])

    async def run(
        self,
        query: str,
        session_id: str = "default",
        top_k: int = 5,
        provider: str | None = None,
    ) -> QueryResponse:
        """Execute the full multi-agent pipeline and return the structured response."""
        final_response: QueryResponse | None = None
        async for event in self.run_stream(
            query=query, session_id=session_id, top_k=top_k, provider=provider
        ):
            if event["event"] == "final_result":
                final_response = QueryResponse(**event["data"])
        assert final_response is not None
        return final_response

    async def run_stream(
        self,
        query: str,
        session_id: str = "default",
        top_k: int = 5,
        provider: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield live SSE events as each agent completes its stage."""
        overall_start = time.perf_counter()
        trace: list[AgentStep] = []

        # 1. Planner / Router Agent
        t0 = time.perf_counter()
        intent, sub_tasks = self._plan_query(query)
        planner_step = AgentStep(
            agent="PlannerAgent",
            status="completed",
            summary=f"Classified intent as '{intent}' with {len(sub_tasks)} sub-task(s).",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            details={"intent": intent, "sub_tasks": sub_tasks},
        )
        trace.append(planner_step)
        yield {"event": "agent_step", "data": planner_step.model_dump()}

        # 2. Hybrid RAG Retriever Agent
        t0 = time.perf_counter()
        retrieved: list[RetrievedChunk] = []
        if intent in ("hybrid", "rag_only"):
            retrieved = self.retriever.search(query, top_k=top_k)
        rag_step = AgentStep(
            agent="RetrieverAgent",
            status="completed" if retrieved else "skipped",
            summary=(
                f"Retrieved {len(retrieved)} hybrid RRF-reranked chunks."
                if retrieved
                else "No document chunks retrieved for this query."
            ),
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            details={"chunks_found": len(retrieved)},
        )
        trace.append(rag_step)
        yield {"event": "agent_step", "data": rag_step.model_dump()}

        # 3. Pandas Data Analyst Agent
        t0 = time.perf_counter()
        data_insights: dict[str, Any] = {"available": False}
        if intent in ("hybrid", "data_only"):
            data_insights = self.analyst.analyze_query(query)
        data_step = AgentStep(
            agent="DataAnalystAgent",
            status="completed" if data_insights.get("available") else "skipped",
            summary=(
                f"Analyzed {len(data_insights.get('datasets', {}))} CSV dataset(s) with trend & anomaly detection."
                if data_insights.get("available")
                else "Structured dataset analysis skipped."
            ),
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            details={"datasets_analyzed": len(data_insights.get("datasets", {}))},
        )
        trace.append(data_step)
        yield {"event": "agent_step", "data": data_step.model_dump()}

        # 4. Synthesizer Agent
        citations = [
            Citation(
                chunk_id=r.chunk.chunk_id,
                source=r.chunk.source,
                score=r.final_score,
                snippet=r.chunk.text[:280],
            )
            for r in retrieved
        ]
        bundle = {
            "chunks": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "source": r.chunk.source,
                    "text": r.chunk.text,
                    "score": r.final_score,
                }
                for r in retrieved
            ],
            "data_insights": data_insights,
        }

        t0 = time.perf_counter()
        answer, tokens, provider_used = await self._synthesize(
            query=query, bundle=bundle, session_id=session_id, provider=provider
        )
        synth_step = AgentStep(
            agent="SynthesizerAgent",
            status="completed",
            summary=f"Generated grounded response via '{provider_used}' ({tokens} est. tokens).",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            details={"provider": provider_used, "estimated_tokens": tokens},
        )
        trace.append(synth_step)
        yield {"event": "agent_step", "data": synth_step.model_dump()}

        # 5. Critic / Hallucination-Guard Agent (+ optional self-correction retry)
        t0 = time.perf_counter()
        critic = self._evaluate_groundedness(answer, retrieved, data_insights)
        critic_status = "completed"

        if critic.verdict == "WARN" and self.settings.max_critic_retries > 0:
            # Trigger self-correction pass with stricter grounding instructions
            answer, extra_tokens, provider_used = await self._synthesize(
                query=f"{query}\n\nSTRICT GROUNDING: Cite [chunk_id] and exact numbers only.",
                bundle=bundle,
                session_id=session_id,
                provider=provider,
            )
            tokens += extra_tokens
            critic = self._evaluate_groundedness(answer, retrieved, data_insights)
            critic.verdict = "REVISED"
            critic_status = "retried"

        critic_step = AgentStep(
            agent="CriticAgent",
            status=critic_status,
            summary=f"Groundedness={critic.groundedness_score:.2f} | Verdict={critic.verdict}.",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            details=critic.model_dump(),
        )
        trace.append(critic_step)
        yield {"event": "agent_step", "data": critic_step.model_dump()}

        # Persist conversation turn
        history = self._sessions.setdefault(session_id, [])
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer})
        if len(history) > 20:
            self._sessions[session_id] = history[-20:]

        total_ms = round((time.perf_counter() - overall_start) * 1000, 2)
        response = QueryResponse(
            query=query,
            session_id=session_id,
            intent=intent,
            answer=answer,
            citations=citations,
            data_insights=data_insights,
            agent_trace=trace,
            critic=critic,
            total_latency_ms=total_ms,
            estimated_tokens=tokens,
            provider_used=provider_used,
        )
        yield {"event": "final_result", "data": response.model_dump()}

    def _plan_query(self, query: str) -> tuple[str, list[str]]:
        q = query.lower()
        has_docs = self.retriever.chunk_count > 0
        has_data = len(self.analyst.datasets) > 0

        data_keywords = (
            "csv", "revenue", "sales", "drop", "growth", "trend", "anomaly",
            "average", "mean", "sum", "total", "quarter", "q1", "q2", "q3", "q4",
            "churn", "cost", "tickets", "metrics", "compare", "data",
        )
        doc_keywords = (
            "report", "document", "pdf", "policy", "risk", "incident", "outage",
            "explain", "why", "summary", "mitigation", "compliance", "reason",
        )

        wants_data = any(k in q for k in data_keywords) and has_data
        wants_docs = any(k in q for k in doc_keywords) and has_docs

        if wants_data and wants_docs:
            return "hybrid", ["Run Hybrid RAG search on documents", "Run Pandas analytics on CSV"]
        if wants_data:
            return ("hybrid" if has_docs else "data_only"), ["Run Pandas analytics on CSV"]
        if has_docs and has_data:
            return "hybrid", ["Run Hybrid RAG search", "Run Pandas analytics"]
        if has_docs:
            return "rag_only", ["Run Hybrid RAG search on documents"]
        if has_data:
            return "data_only", ["Run Pandas analytics on CSV"]
        return "rag_only", ["Attempt retrieval"]

    async def _synthesize(
        self,
        query: str,
        bundle: dict[str, Any],
        session_id: str,
        provider: str | None,
    ) -> tuple[str, int, str]:
        system_prompt = (
            "You are NexusAI, an enterprise research and data intelligence copilot. "
            "Answer strictly using the provided document chunks (cite as [chunk_id]) "
            "and structured Pandas analytics. Never invent numbers or facts."
        )
        history = self.get_session_history(session_id)[-4:]
        user_prompt = (
            f"Conversation History: {json.dumps(history)}\n\n"
            f"User Question: {query}\n\n"
            f"Retrieved Document Chunks:\n{json.dumps(bundle.get('chunks', []), indent=2)}\n\n"
            f"Pandas Data Insights:\n{json.dumps(bundle.get('data_insights', {}), indent=2)}"
        )
        return await self.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            context_bundle=bundle,
            provider_override=provider,
        )

    @staticmethod
    def _evaluate_groundedness(
        answer: str,
        retrieved: list[RetrievedChunk],
        data_insights: dict[str, Any],
    ) -> CriticReport:
        """Verify lexical & citation grounding of the answer against evidence."""
        evidence_text = " ".join(r.chunk.text for r in retrieved)
        if data_insights.get("available"):
            evidence_text += " " + json.dumps(data_insights)

        if not evidence_text.strip():
            return CriticReport(
                groundedness_score=0.5,
                verdict="WARN",
                unsupported_claims=["No indexed evidence available to verify answer."],
                notes="Upload documents or datasets for grounded verification.",
            )

        evidence_tokens = set(re.findall(r"[a-z0-9]+", evidence_text.lower()))
        answer_tokens = [
            t for t in re.findall(r"[a-z0-9]+", answer.lower()) if len(t) > 3
        ]
        if not answer_tokens:
            return CriticReport(
                groundedness_score=0.5,
                verdict="WARN",
                unsupported_claims=["Empty or trivial answer."],
            )

        overlap = sum(1 for t in answer_tokens if t in evidence_tokens)
        lexical_ratio = overlap / len(answer_tokens)

        has_citations = any(r.chunk.chunk_id in answer for r in retrieved)
        bonus = 0.12 if has_citations else 0.0
        score = round(min(1.0, lexical_ratio + bonus), 2)

        verdict = "PASS" if score >= 0.55 else "WARN"
        notes = (
            "Answer claims align with retrieved chunks and computed metrics."
            if verdict == "PASS"
            else "Low overlap with indexed evidence; self-correction recommended."
        )
        return CriticReport(
            groundedness_score=score,
            verdict=verdict,
            unsupported_claims=[] if verdict == "PASS" else ["Partial lexical mismatch"],
            notes=notes,
        )
