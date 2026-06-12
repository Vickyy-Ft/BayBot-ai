from __future__ import annotations

import unittest
from pathlib import Path

from baybot.action_ledger import ActionLedger
from baybot.models import ActionRecord
from tests.helpers import temp_path


class ActionLedgerTests(unittest.TestCase):
    def test_record_and_recent(self) -> None:
        root = temp_path()
        ledger = ActionLedger(root / "audit.log", root / "actions.log")
        record = ActionRecord.create(
            session_id="s1",
            agent="PC_CONTROL_AGENT",
            tool="open_application",
            params={"app": "notepad"},
            confirm=False,
            user_request="open notepad",
            status="success",
        )

        ledger.record(record)
        recent = ledger.recent()

        self.assertEqual(recent[0]["tool"], "open_application")
        self.assertEqual(recent[0]["status"], "success")


if __name__ == "__main__":
    unittest.main()
