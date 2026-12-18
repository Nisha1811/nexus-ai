"""Pluggable LLM provider client (OpenAI, Gemini, Ollama, and Demo fallback)."""

from typing import Any
import httpx
from app.config import Settings


class LLMClient:
    """Async LLM client with multi-provider support and deterministic demo mode."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def resolve_provider(self, requested: str | None = None) -> str:
        provider = (requested or self.settings.llm_provider or "demo").lower()
        if provider == "openai" and not self.settings.openai_api_key:
            return "demo"
        if provider == "gemini" and not self.settings.gemini_api_key:
            return "demo"
        return provider

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        context_bundle: dict[str, Any] | None = None,
        provider_override: str | None = None,
    ) -> tuple[str, int, str]:
        """Return (answer_text, estimated_tokens, provider_used)."""
        provider = self.resolve_provider(provider_override)
        prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)

        if provider == "openai":
            text = await self._call_openai(system_prompt, user_prompt)
            return text, prompt_tokens + len(text) // 4, "openai"
        if provider == "gemini":
            text = await self._call_gemini(system_prompt, user_prompt)
            return text, prompt_tokens + len(text) // 4, "gemini"
        if provider == "ollama":
            text = await self._call_ollama(system_prompt, user_prompt)
            return text, prompt_tokens + len(text) // 4, "ollama"

        text = self._demo_synthesize(user_prompt, context_bundle or {})
        return text, prompt_tokens + len(text) // 4, "demo"

    async def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        payload = {
            "model": self.settings.openai_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        model = self.settings.gemini_model
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.settings.gemini_api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    async def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()

    @staticmethod
    def _demo_synthesize(user_prompt: str, bundle: dict[str, Any]) -> str:
        """Deterministic, evidence-grounded synthesis for offline/demo execution."""
        chunks = bundle.get("chunks", [])
        data_insights = bundle.get("data_insights", {})
        parts: list[str] = ["### Synthesized Intelligence Report\n"]

        if data_insights.get("available"):
            parts.append("**1. Quantitative Findings (Pandas Analyst Agent)**")
            for fname, report in data_insights.get("datasets", {}).items():
                parts.append(f"- Dataset `{fname}` ({report.get('rows', 0)} rows):")
                changes = report.get("period_changes", [])
                if changes:
                    worst = changes[0]
                    best = changes[-1]
                    parts.append(
                        f"  - Largest contraction: **{worst['segment']}** changed by "
                        f"**{worst['pct_change']}%** ({worst['previous_period']}: "
                        f"{worst['previous_value']:,.0f} → {worst['current_period']}: "
                        f"{worst['current_value']:,.0f})."
                    )
                    if best["segment"] != worst["segment"]:
                        parts.append(
                            f"  - Top growth: **{best['segment']}** changed by "
                            f"**+{best['pct_change']}%** ({best['previous_period']}: "
                            f"{best['previous_value']:,.0f} → {best['current_period']}: "
                            f"{best['current_value']:,.0f})."
                        )
                anomalies = report.get("anomalies", [])
                if anomalies:
                    a = anomalies[0]
                    parts.append(
                        f"  - Statistical anomaly detected in `{a['column']}` "
                        f"(value={a['value']}, z-score={a['z_score']}, context={a['context']})."
                    )
            parts.append("")

        if chunks:
            parts.append("**2. Document Evidence (Hybrid RAG Retriever)**")
            for item in chunks[:3]:
                cid = item["chunk_id"]
                src = item["source"]
                snippet = item["text"].replace("\n", " ").strip()
                if len(snippet) > 260:
                    snippet = snippet[:257] + "..."
                parts.append(f"- [{cid}] ({src}): {snippet}")
            parts.append("")

        if not chunks and not data_insights.get("available"):
            parts.append(
                "No documents or CSV datasets are currently indexed. "
                "Upload a PDF/Markdown file or CSV dataset to run grounded multi-agent analysis."
            )
        else:
            parts.append(
                "**3. Recommended Actions**\n"
                "- Prioritize root-cause remediation on the contracting segments flagged above.\n"
                "- Cross-verify all cited operational incidents `[chunk_id]` before executive sign-off."
            )

        return "\n".join(parts)
