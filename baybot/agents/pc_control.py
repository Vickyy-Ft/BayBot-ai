from __future__ import annotations

import os
import platform
import re
import shlex
import signal
import subprocess
from pathlib import Path

from baybot.action_ledger import ActionLedger
from baybot.models import ActionRecord, AgentResult, AgentTask, HighRiskAction

from .base import BaseAgent


class PCControlAgent(BaseAgent):
    name = "PC_CONTROL_AGENT"

    SAFE_COMMAND_PREFIXES = {"dir", "ls", "pwd", "whoami", "python --version", "git status"}
    DESTRUCTIVE_MARKERS = {" del ", " erase ", " rm ", " rmdir ", "Remove-Item", "format ", "shutdown"}

    def __init__(self, ledger: ActionLedger) -> None:
        self.ledger = ledger

    @property
    def capabilities(self) -> list[str]:
        return [
            "open",
            "launch",
            "close",
            "focus",
            "screenshot",
            "volume",
            "brightness",
            "shutdown",
            "restart",
            "sleep",
            "run command",
            "shell",
            "rename",
            "delete file",
            "move file",
            "create folder",
            "folder",
            "file",
            "desktop",
            "kill",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        text = task.instruction.strip()
        lowered = text.lower()

        if any(word in lowered for word in ["shutdown", "restart", "sleep", "sign out"]):
            action = HighRiskAction(
                type="system_shutdown" if "shutdown" in lowered else "system_restart",
                description=f"Run system operation requested by: {text}",
                scope=f"{platform.system()} current user session",
                impact="Open applications may close and unsaved work may be lost.",
            )
            return AgentResult(
                content="That system operation needs confirmation.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "pc.system_operation", "instruction": text},
            )

        if lowered.startswith("close ") or " close " in lowered:
            app = lowered.replace("close", "", 1).strip()
            action = HighRiskAction(
                type="process_kill",
                description=f"Close application or process: {app}",
                scope=app or "requested process",
                impact="Unsaved work in that application may be lost.",
            )
            return AgentResult(
                content="Closing apps requires confirmation.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "pc.close_application", "app": app},
            )

        if "screenshot" in lowered:
            return self._screenshot(task)

        if lowered.startswith("run command") or lowered.startswith("shell"):
            command = re.sub(r"^(run command|shell)\s*:?", "", text, flags=re.I).strip()
            return self._run_command(command, task)

        if "volume" in lowered:
            return self._volume(text, task)

        if "brightness" in lowered:
            return self._brightness(text, task)

        if lowered.startswith("open ") or lowered.startswith("launch "):
            app = re.sub(r"^(open|launch)\s+", "", text, flags=re.I).strip()
            return self._open_application(app, task)

        if lowered.startswith("create a text file") or "create file" in lowered:
            return self._create_file(text, task)

        if "create folder" in lowered or "make folder" in lowered or "make a folder" in lowered:
            return self._create_folder(text, task)

        return AgentResult(
            content="PC control supports opening apps, file creation, screenshots, and guarded shell commands in this MVP.",
            agent=self.name,
        )

    def _open_application(self, app: str, task: AgentTask) -> AgentResult:
        if not app:
            return AgentResult(content="Tell me which app to open.", agent=self.name)
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="open_application",
            params={"app": app},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            if platform.system() == "Windows":
                aliases = {
                    "google chrome": "chrome",
                    "instagram": "https://instagram.com",
                    "youtube": "https://youtube.com",
                    "whatsapp": "whatsapp:",
                }
                app_target = aliases.get(app.lower(), app)
                if Path(app_target).exists():
                    os.startfile(app_target)  # type: ignore[attr-defined]
                else:
                    subprocess.Popen(f"start {app_target}", shell=True)
            else:
                subprocess.Popen(shlex.split(app), shell=False)
            record.status = "success"
            record.result = f"launched {app}"
            record.affected = [app]
            self.ledger.record(record)
            return AgentResult(content=f"Opened {app}.", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(content=f"Could not open {app}: {exc}", agent=self.name, error=str(exc))

    def _create_file(self, text: str, task: AgentTask) -> AgentResult:
        lowered = text.lower()
        target_dir = Path.home() / "Desktop"
        if "documents" in lowered:
            target_dir = Path.home() / "Documents"
            
        name = "new_file.txt"
        match = re.search(r"name it as ([\w.-]+)", lowered) or re.search(r"named ([\w.-]+)", lowered)
        if match:
            name = match.group(1)
            if "." not in name:
                name += ".txt"
        
        path = target_dir / name
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("Created by BayBot.", encoding="utf-8")
            return AgentResult(content=f"Created file at {path}", agent=self.name)
        except Exception as exc:
            return AgentResult(content=f"Could not create file: {exc}", agent=self.name, error=str(exc))

    def _create_folder(self, text: str, task: AgentTask) -> AgentResult:
        lowered = text.lower()
        target_dir = Path.home() / "Desktop"
        if "documents" in lowered:
            target_dir = Path.home() / "Documents"
            
        name = "New Folder"
        match = re.search(r"name it as ([\w.-]+)", lowered) or re.search(r"named ([\w.-]+)", lowered)
        if match:
            name = match.group(1)
            
        path = target_dir / name
        try:
            path.mkdir(parents=True, exist_ok=True)
            return AgentResult(content=f"Created folder at {path}", agent=self.name)
        except Exception as exc:
            return AgentResult(content=f"Could not create folder: {exc}", agent=self.name, error=str(exc))

    def close_application_confirmed(self, app: str, task: AgentTask) -> str:
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="close_application",
            params={"app": app},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            if platform.system() == "Windows":
                completed = subprocess.run(
                    ["taskkill", "/IM", app if app.endswith(".exe") else f"{app}.exe", "/F"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            else:
                completed = subprocess.run(["pkill", "-f", app], capture_output=True, text=True, timeout=15)
            output = (completed.stdout or completed.stderr).strip()
            record.status = "success" if completed.returncode == 0 else "error"
            record.result = output
            self.ledger.record(record)
            if completed.returncode != 0:
                raise RuntimeError(output or "process close failed")
            return output or f"Closed {app}."
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise

    def _screenshot(self, task: AgentTask) -> AgentResult:
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="screenshot",
            params={},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            from PIL import ImageGrab  # type: ignore

            target = Path.home() / "Pictures" / "Baybot"
            target.mkdir(parents=True, exist_ok=True)
            path = target / "screenshot.png"
            ImageGrab.grab().save(path)
            record.status = "success"
            record.result = str(path)
            record.affected = [str(path)]
            self.ledger.record(record)
            return AgentResult(content=f"Saved screenshot to {path}", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(
                content="Screenshot support needs Pillow installed and screen access enabled.",
                agent=self.name,
                error=str(exc),
            )

    def _volume(self, text: str, task: AgentTask) -> AgentResult:
        direction = "up" if any(word in text.lower() for word in ["up", "increase", "+"]) else "down"
        presses = max(1, min(10, _first_number(text) // 2 or 5))
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="volume",
            params={"direction": direction, "presses": presses},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            import pyautogui  # type: ignore

            pyautogui.press("volumeup" if direction == "up" else "volumedown", presses=presses)
            record.status = "success"
            record.result = f"volume {direction}"
            self.ledger.record(record)
            return AgentResult(content=f"Volume {direction}.", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(content="Install pyautogui to control volume.", agent=self.name, error=str(exc))

    def _brightness(self, text: str, task: AgentTask) -> AgentResult:
        direction = "up" if any(word in text.lower() for word in ["up", "increase", "+"]) else "down"
        amount = max(1, min(100, _first_number(text) or 10))
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="brightness",
            params={"direction": direction, "amount": amount},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            import screen_brightness_control as sbc  # type: ignore

            current = int(sbc.get_brightness(display=0)[0])
            target = current + amount if direction == "up" else current - amount
            sbc.set_brightness(max(0, min(100, target)))
            record.status = "success"
            record.result = f"brightness {direction}"
            self.ledger.record(record)
            return AgentResult(content=f"Brightness {direction}.", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(
                content="Install screen-brightness-control to control brightness.",
                agent=self.name,
                error=str(exc),
            )

    def _run_command(self, command: str, task: AgentTask) -> AgentResult:
        if not command:
            return AgentResult(content="Provide the command after 'run command'.", agent=self.name)
        padded = f" {command} "
        if any(marker.lower() in padded.lower() for marker in self.DESTRUCTIVE_MARKERS):
            action = HighRiskAction(
                type="batch_file_op",
                description=f"Run potentially destructive shell command: {command}",
                scope="Current shell environment",
                impact="The command may change or delete files, processes, or system state.",
            )
            return AgentResult(
                content="That command needs confirmation before it can run.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "pc.run_command", "command": command},
            )
        if not any(command.lower().startswith(prefix) for prefix in self.SAFE_COMMAND_PREFIXES):
            return AgentResult(
                content="I only auto-run read-only commands in this MVP. Rephrase with confirmation support later.",
                agent=self.name,
            )
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="run_command",
            params={"command": command},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                shell=True,
                timeout=15,
                cwd=os.getcwd(),
            )
            output = (completed.stdout or completed.stderr).strip()
            record.status = "success" if completed.returncode == 0 else "error"
            record.result = output[:1000]
            self.ledger.record(record)
            return AgentResult(
                content=output or f"Command exited with {completed.returncode}.",
                agent=self.name,
                error=None if completed.returncode == 0 else output,
            )
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(content=f"Command failed: {exc}", agent=self.name, error=str(exc))

    def run_command_confirmed(self, command: str, task: AgentTask) -> str:
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="run_command_confirmed",
            params={"command": command},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                shell=True,
                timeout=60,
                cwd=os.getcwd(),
            )
            output = (completed.stdout or completed.stderr).strip()
            record.status = "success" if completed.returncode == 0 else "error"
            record.result = output[:1000]
            self.ledger.record(record)
            if completed.returncode != 0:
                raise RuntimeError(output or f"Command exited with {completed.returncode}")
            return output or "Command completed."
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise

    def system_operation_confirmed(self, instruction: str, task: AgentTask) -> str:
        lowered = instruction.lower()
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="system_operation",
            params={"instruction": instruction},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            if platform.system() == "Windows":
                if "restart" in lowered:
                    cmd = ["shutdown", "/r", "/t", "15"]
                elif "sleep" in lowered:
                    cmd = ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"]
                else:
                    cmd = ["shutdown", "/s", "/t", "15"]
            else:
                if "restart" in lowered:
                    cmd = ["shutdown", "-r", "+1"]
                elif "sleep" in lowered:
                    cmd = ["systemctl", "suspend"]
                else:
                    cmd = ["shutdown", "-h", "+1"]
            subprocess.Popen(cmd)
            record.status = "success"
            record.result = " ".join(cmd)
            self.ledger.record(record)
            return "System operation scheduled."
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise


def _first_number(text: str) -> int:
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else 0
