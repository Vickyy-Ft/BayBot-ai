import os

tests_to_append = """
# ─────────────────────────────────────────────────────────────────────────────
# DriveAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestDriveAgent(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.agents.drive import DriveAgent
        from unittest.mock import MagicMock
        
        self.mock_drive = MagicMock()
        self.agent = DriveAgent(drive=self.mock_drive, llm=None)

    def test_move_stub_replaced_returns_high_risk_action(self) -> None:
        # Mock Drive returning search hits for both file and folder
        self.mock_drive.search.side_effect = [
            [{"id": "file123", "name": "report.pdf"}],
            [{"id": "folder456", "name": "Projects"}],
        ]
        
        task = _make_task("move report.pdf to Projects in drive")
        result = self.agent.execute(task)
        
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "file_move")
        self.assertEqual(result.data["pending_tool"], "drive.move")
        self.assertEqual(result.data["file_id"], "file123")
        self.assertEqual(result.data["folder_id"], "folder456")

    def test_organize_drive_preview_groups_files(self) -> None:
        # Mock a mixed bag of files in Drive
        self.mock_drive.list_files.return_value = [
            {"id": "1", "name": "photo.jpg", "mimeType": "image/jpeg", "modifiedTime": "2023-01-01T00:00:00Z"},
            {"id": "2", "name": "notes.txt", "mimeType": "text/plain", "modifiedTime": "2023-01-01T00:00:00Z"},
            {"id": "3", "name": "notes(1).txt", "mimeType": "text/plain", "modifiedTime": "2023-01-01T00:00:00Z"},
            {"id": "4", "name": "UnknownDoc", "mimeType": "application/vnd.google-apps.document", "modifiedTime": "2023-01-01T00:00:00Z"},
        ]
        
        task = _make_task("organize my drive")
        result = self.agent.execute(task)
        
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "drive_organize")
        self.assertEqual(result.data["pending_tool"], "drive.organize")
        
        # Check that plan contains the regular files with categories
        plan = result.data["plan"]
        self.assertEqual(len(plan), 3)  # UnknownDoc is left in place
        cats = {p["category"] for p in plan}
        self.assertIn("Images", cats)
        self.assertIn("Documents", cats)
        
        # Check preview text for category mentions, duplicates, and Google Docs
        self.assertIn("Images/", result.content)
        self.assertIn("Documents/", result.content)
        self.assertIn("Possible duplicates", result.content)
        self.assertIn("notes.txt, notes(1).txt", result.content)
        self.assertIn("Google Docs/Sheets", result.content)

# ─────────────────────────────────────────────────────────────────────────────
# Local PC Organize tests
# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path

class TestPCControlOrganize(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.action_ledger import ActionLedger
        from baybot.agents.pc_control import PCControlAgent
        
        ledger = ActionLedger(temp_path() / "test_ledger.json")
        self.agent = PCControlAgent(ledger=ledger, llm=None, web=None)

    def test_organize_folder_preview_groups_files(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create dummy files
            (tmp / "image.png").write_text("fake")
            (tmp / "doc.pdf").write_text("fake")
            (tmp / "script.py").write_text("fake")
            (tmp / "unknown.xyz").write_text("fake")
            # Create a subfolder to ensure it's ignored during preview
            (tmp / "subfolder").mkdir()
            
            task = _make_task(f"organize {tmp}")
            result = self.agent.execute(task)
            
            self.assertIsNotNone(result.high_risk_action)
            self.assertEqual(result.high_risk_action.type, "folder_organize")
            self.assertEqual(result.data["pending_tool"], "pc.organize")
            self.assertEqual(result.data["folder_path"], str(tmp))
            
            plan = result.data["plan"]
            self.assertEqual(len(plan), 4)
            cats = {p["category"] for p in plan}
            self.assertEqual(cats, {"Images", "Documents", "Code", "Other"})
            
            self.assertIn("Images/", result.content)
            self.assertIn("Documents/", result.content)

    def test_organize_folder_confirmed_moves_files(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src1 = tmp / "pic.jpg"
            src2 = tmp / "notes.txt"
            src1.write_text("pic")
            src2.write_text("notes")
            
            plan = [
                {"src": str(src1), "category": "Images"},
                {"src": str(src2), "category": "Documents"}
            ]
            
            summary = self.agent.organize_folder_confirmed(plan, str(tmp))
            self.assertIn("Organised 2 files", summary)
            
            # Check they moved
            self.assertFalse(src1.exists())
            self.assertTrue((tmp / "Images" / "pic.jpg").exists())
            self.assertTrue((tmp / "Documents" / "notes.txt").exists())

    def test_organize_detects_duplicates(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "report.pdf").write_text("fake")
            (tmp / "report(1).pdf").write_text("fake")
            (tmp / "report - Copy.pdf").write_text("fake")
            
            task = _make_task(f"organize in {tmp}")
            result = self.agent.execute(task)
            
            self.assertIn("Possible duplicates", result.content)
            self.assertIn("report.pdf, report(1).pdf, report - Copy.pdf", result.content)
"""

with open("tests/test_agents.py", "a", encoding="utf-8") as f:
    f.write(tests_to_append)
