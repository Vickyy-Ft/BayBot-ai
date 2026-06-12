from __future__ import annotations

from baybot.models import AgentResult, AgentTask
from baybot.services.automation import AutomationService

from .base import BaseAgent


class AutomationAgent(BaseAgent):
    name = "AUTOMATION_AGENT"

    def __init__(self, automation: AutomationService | None = None) -> None:
        self.automation = automation

    @property
    def capabilities(self) -> list[str]:
        return ["automate", "workflow", "when", "watch folder", "browser", "playwright", "cron"]

    def execute(self, task: AgentTask) -> AgentResult:
        if not self.automation:
            return AgentResult(content="Automation service is not configured.", agent=self.name)
        lowered = task.instruction.lower()

        if "list" in lowered and "workflow" in lowered:
            workflows = self.automation.list_workflows()
            if not workflows:
                return AgentResult(content="No automation workflows are registered.", agent=self.name)
            lines = ["Workflows:"]
            for wf in workflows:
                lines.append(f"- {wf.id}: {wf.name} [{wf.trigger} -> {wf.action}]")
            return AgentResult(content="\n".join(lines), agent=self.name)

        if "clipboard" in lowered:
            if "read" in lowered or "what's in" in lowered or "show" in lowered:
                val = self.automation.clipboard_read()
                return AgentResult(content=f"Clipboard: {val}", agent=self.name)
            else:
                import re
                match = re.search(r"clipboard(?:\s+write)?\s+(.*)", task.instruction, re.I)
                val = match.group(1).strip() if match else task.instruction
                self.automation.clipboard_write(val)
                return AgentResult(content="Copied to clipboard.", agent=self.name)

        if "download" in lowered:
            import re
            from pathlib import Path
            match = re.search(r"download\s+(https?://\S+)(?:\s+to\s+(.+))?", task.instruction, re.I)
            if not match:
                return AgentResult(content="Please provide a valid URL to download.", agent=self.name)
            url = match.group(1)
            dest = match.group(2)
            if not dest:
                dest = str(Path.home() / "Downloads" / url.split("/")[-1] or "downloaded_file")
            try:
                path = self.automation.download_file(url, Path(dest))
                return AgentResult(content=f"Downloaded to {path}", agent=self.name)
            except Exception as exc:
                return AgentResult(content=f"Download failed: {exc}", agent=self.name, error=str(exc))

        if "scrape" in lowered or "browser" in lowered:
            url = next((part for part in task.instruction.split() if part.startswith(("http://", "https://"))), "")
            if not url:
                return AgentResult(content="Give me a URL to scrape.", agent=self.name)
            try:
                text = self.automation.scrape_page_text(url)
            except Exception as exc:
                return AgentResult(content=f"Browser automation failed: {exc}", agent=self.name, error=str(exc))
            return AgentResult(content=text[:2000], agent=self.name, data={"url": url})

        if "cron" in lowered or "schedule" in lowered or "every" in lowered:
            if not self.automation.cron_available():
                return AgentResult(content="Install apscheduler to enable cron workflows.", agent=self.name)
            workflow_id = self.automation.add_workflow(
                "cron-job", "cron", "execute", {"instruction": task.instruction}
            )
            return AgentResult(content=f"Registered cron workflow {workflow_id}.", agent=self.name)

        if "watch folder" in lowered:
            if not self.automation.watch_folder_available():
                return AgentResult(content="Install watchdog to enable folder watching.", agent=self.name)
            workflow_id = self.automation.add_workflow(
                "folder-watch", "folder", "notify", {"instruction": task.instruction}
            )
            return AgentResult(content=f"Registered folder watch workflow {workflow_id}.", agent=self.name)

        return AgentResult(
            content=(
                "Automation supports workflow listing, Playwright scraping, watchdog rules, cron jobs, downloads, and clipboard."
            ),
            agent=self.name,
        )
