"""Automated RAG & Multi-Agent Evaluation Suite (Context Relevance, Faithfulness, Recall)."""

from app.agents.orchestrator import MultiAgentOrchestrator
from app.schemas import EvalCaseResult, EvalSummaryResponse

DEFAULT_BENCHMARK = [
    {
        "question": "What caused the CloudSuite Enterprise revenue contraction in EMEA during Q3?",
        "expected_keywords": ["emea", "outage", "145,000", "renewals"],
    },
    {
        "question": "Which product had the largest revenue drop in Q3 and what was the percentage change?",
        "expected_keywords": ["cloudsuite", "emea", "18.18"],
    },
    {
        "question": "How did DataPulse Analytics perform in Q3 and what drove its growth?",
        "expected_keywords": ["datapulse", "24.5", "anomaly", "118%"],
    },
]


async def run_evaluation(
    orchestrator: MultiAgentOrchestrator,
    cases: list[dict] | None = None,
) -> EvalSummaryResponse:
    """Execute benchmark queries and aggregate RAGAS-inspired quality metrics."""
    benchmark = cases or DEFAULT_BENCHMARK
    results: list[EvalCaseResult] = []

    for case in benchmark:
        q = case["question"]
        expected = [k.lower() for k in case["expected_keywords"]]
        resp = await orchestrator.run(query=q, session_id="eval_runner", top_k=5)

        ctx_rel = (
            sum(c.score for c in resp.citations) / len(resp.citations)
            if resp.citations
            else 0.0
        )
        faithfulness = resp.critic.groundedness_score

        ans_lower = resp.answer.lower()
        hits = sum(1 for kw in expected if kw in ans_lower)
        recall = hits / max(1, len(expected))

        passed = faithfulness >= 0.55 and recall >= 0.5
        results.append(
            EvalCaseResult(
                question=q,
                expected_keywords=expected,
                context_relevance=round(ctx_rel, 3),
                faithfulness=round(faithfulness, 3),
                keyword_recall=round(recall, 3),
                latency_ms=resp.total_latency_ms,
                passed=passed,
            )
        )

    n = max(1, len(results))
    return EvalSummaryResponse(
        total_cases=len(results),
        pass_rate=round(sum(1 for r in results if r.passed) / n, 3),
        avg_context_relevance=round(sum(r.context_relevance for r in results) / n, 3),
        avg_faithfulness=round(sum(r.faithfulness for r in results) / n, 3),
        avg_keyword_recall=round(sum(r.keyword_recall for r in results) / n, 3),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
        results=results,
    )
