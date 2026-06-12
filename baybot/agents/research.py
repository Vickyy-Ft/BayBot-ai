from __future__ import annotations

from baybot.config import BaybotConfig
from baybot.llm import ChatMessage, OllamaClient
from baybot.models import AgentResult, AgentTask
from baybot.services.research import WebResearchService

from .base import BaseAgent


class ResearchAgent(BaseAgent):
    name = "RESEARCH_AGENT"

    def __init__(
        self,
        config: BaybotConfig,
        llm: OllamaClient | None = None,
        web: WebResearchService | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.web = web or WebResearchService()

    @property
    def capabilities(self) -> list[str]:
        return [
            "search", "find out", "research", "summarize", "article",
            "pdf", "docs", "web", "internet", "wikipedia", "look up",
            "what is", "who is", "how does", "explain", "information",
            "tell me about", "give information",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        if self.config.privacy.mode:
            return AgentResult(
                content="Privacy mode is on, so I will not make outbound research requests.",
                agent=self.name,
            )
        lowered = task.instruction.lower()

        # ── Direct URL fetch & summarize ───────────────────────────────
        if "http://" in lowered or "https://" in lowered:
            url = next(part for part in task.instruction.split() if part.startswith(("http://", "https://")))
            try:
                text = self.web.fetch_text(url)
            except Exception as exc:
                return AgentResult(content=f"Could not fetch {url}: {exc}", agent=self.name, error=str(exc))
            if self.llm and self.llm.is_available():
                summary = self.llm.chat(
                    [
                        ChatMessage(
                            "user",
                            "Summarize this page in under 250 words and include key facts:\n\n" + text,
                        )
                    ]
                )
                return AgentResult(content=summary, agent=self.name, data={"url": url})
            return AgentResult(content=text[:1500], agent=self.name, data={"url": url})

        # ── Wikipedia lookup ───────────────────────────────────────────
        if "wikipedia" in lowered or "wiki" in lowered:
            query = (
                task.instruction.replace("wikipedia", "", 1)
                .replace("wiki", "", 1)
                .strip(" :?")
            )
            try:
                summary = self.web.wikipedia_summary(query or task.instruction)
                return AgentResult(content=summary, agent=self.name)
            except Exception as exc:
                return AgentResult(content=f"Wikipedia lookup failed: {exc}", agent=self.name, error=str(exc))

        # ── Web search ─────────────────────────────────────────────────
        if any(word in lowered for word in ["web", "internet", "search", "find out", "look up"]):
            query = (
                task.instruction
                .replace("search", "", 1)
                .replace("find out", "", 1)
                .replace("look up", "", 1)
                .replace("on the web", "")
                .replace("on the internet", "")
                .strip(" :?")
            )
            return self._web_search(query or task.instruction)

        # ── General knowledge question → try web, then LLM ────────────
        if any(lowered.startswith(q) for q in ["what is", "who is", "how does", "explain", "define", "tell me about", "give information about"]):
            query = task.instruction
            for prefix in ["tell me about", "give information about", "explain"]:
                if lowered.startswith(prefix):
                    query = task.instruction[len(prefix):].strip()
            return self._web_search(query)

        # ── Fallback: LLM-only research ────────────────────────────────
        if self.llm and self.llm.is_available():
            content = self.llm.chat(
                [ChatMessage("user", "Answer locally and cite uncertainty:\n" + task.instruction)]
            )
            return AgentResult(content=content, agent=self.name)
        return AgentResult(
            content="Research is ready for web search. Start Ollama for local summarization.",
            agent=self.name,
        )

    def _web_search(self, query: str) -> AgentResult:
        try:
            results = self.web.search(query)
        except Exception as exc:
            return AgentResult(content=f"Search failed: {exc}", agent=self.name, error=str(exc))
        if not results:
            return AgentResult(content="No search results found.", agent=self.name)
        if self.llm and self.llm.is_available():
            source_text = "\n".join(
                f"{idx}. {r.title}\n{r.url}\n{r.snippet}" for idx, r in enumerate(results, 1)
            )
            summary = self.llm.chat(
                [
                    ChatMessage(
                        "user",
                        "Summarize these search results concisely and cite URLs:\n\n" + source_text,
                    )
                ]
            )
            return AgentResult(content=summary, agent=self.name)
        lines = ["Search results:"]
        for result in results:
            lines.append(f"- {result.title}: {result.url}")
            if result.snippet:
                lines.append(f"  {result.snippet}")
        return AgentResult(content="\n".join(lines), agent=self.name)
