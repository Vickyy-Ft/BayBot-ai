"""
Tests for baybot.install — setup and Windows autostart helpers.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.helpers import temp_path


# ── windows_autostart tests ───────────────────────────────────────────────────

class TestIsRegisteredNonWindows(unittest.TestCase):
    """is_registered() must return False on non-Windows platforms silently."""

    def test_returns_false_on_non_windows(self) -> None:
        """On Linux/macOS is_registered() returns False without raising."""
        from baybot.install.windows_autostart import is_registered

        with patch.object(sys, "platform", "linux"):
            result = is_registered()
        self.assertFalse(result)

    def test_returns_false_on_darwin(self) -> None:
        from baybot.install.windows_autostart import is_registered

        with patch.object(sys, "platform", "darwin"):
            result = is_registered()
        self.assertFalse(result)


class TestRegisterNonWindows(unittest.TestCase):
    """register() must return False (not raise) on non-Windows."""

    def test_register_returns_false_on_non_windows(self) -> None:
        from baybot.install.windows_autostart import register

        with patch.object(sys, "platform", "linux"):
            result = register()
        self.assertFalse(result)

    def test_unregister_returns_false_on_non_windows(self) -> None:
        from baybot.install.windows_autostart import unregister

        with patch.object(sys, "platform", "linux"):
            result = unregister()
        self.assertFalse(result)


class TestIsRegisteredWindows(unittest.TestCase):
    """Test is_registered() behaviour when on a simulated Windows environment."""

    def _make_key_mock(self, has_value: bool) -> MagicMock:
        """Return a mock winreg module with the registry key containing (or not) the entry."""
        import winreg_stub  # noqa: F401  # use the local stub if present, otherwise skip

    def test_is_registered_true_when_value_exists(self) -> None:
        """Simulate registry key containing the Baybot entry."""
        import types

        fake_winreg = types.ModuleType("winreg")
        fake_winreg.HKEY_CURRENT_USER = 0
        fake_winreg.KEY_READ = 1
        fake_winreg.KEY_SET_VALUE = 2
        fake_winreg.REG_SZ = 1

        key_ctx = MagicMock()
        key_ctx.__enter__ = lambda s: s
        key_ctx.__exit__ = MagicMock(return_value=False)

        fake_winreg.OpenKey = MagicMock(return_value=key_ctx)
        fake_winreg.QueryValueEx = MagicMock(return_value=("some_value", 1))

        with patch.object(sys, "platform", "win32"), \
             patch.dict("sys.modules", {"winreg": fake_winreg}):
            from importlib import reload
            import baybot.install.windows_autostart as mod
            reload(mod)
            result = mod.is_registered()

        self.assertTrue(result)

    def test_is_registered_false_when_value_missing(self) -> None:
        """Simulate registry key existing but without the Baybot entry."""
        import types

        fake_winreg = types.ModuleType("winreg")
        fake_winreg.HKEY_CURRENT_USER = 0
        fake_winreg.KEY_READ = 1
        fake_winreg.KEY_SET_VALUE = 2
        fake_winreg.REG_SZ = 1

        key_ctx = MagicMock()
        key_ctx.__enter__ = lambda s: s
        key_ctx.__exit__ = MagicMock(return_value=False)

        fake_winreg.OpenKey = MagicMock(return_value=key_ctx)
        fake_winreg.QueryValueEx = MagicMock(side_effect=FileNotFoundError)

        with patch.object(sys, "platform", "win32"), \
             patch.dict("sys.modules", {"winreg": fake_winreg}):
            from importlib import reload
            import baybot.install.windows_autostart as mod
            reload(mod)
            result = mod.is_registered()

        self.assertFalse(result)


# ── run_setup tests ───────────────────────────────────────────────────────────

class TestRunSetupDirectories(unittest.TestCase):
    """run_setup() must create the expected directory structure."""

    def test_creates_all_required_directories(self) -> None:
        root = temp_path()
        home = root / ".baybot"

        # Patch Ollama check to avoid network dependency
        with patch("baybot.install.setup._check_ollama", return_value=False):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        self.assertTrue(home.is_dir(), "home directory should exist")
        self.assertTrue((home / "logs").is_dir(), "logs/ should exist")
        self.assertTrue((home / "db").is_dir(), "db/ should exist")
        self.assertTrue((home / "db" / "chroma").is_dir(), "db/chroma/ should exist")
        self.assertTrue((home / "db" / "faiss").is_dir(), "db/faiss/ should exist")
        self.assertTrue((home / "credentials").is_dir(), "credentials/ should exist")

    def test_reports_created_dirs_in_result(self) -> None:
        root = temp_path()
        home = root / ".baybot"

        with patch("baybot.install.setup._check_ollama", return_value=False):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        # All dirs were freshly created
        self.assertGreater(len(result.dirs_created), 0)
        for d in result.dirs_created:
            self.assertTrue(d.is_dir())

    def test_result_home_matches_passed_path(self) -> None:
        root = temp_path()
        home = root / "custom_home"

        with patch("baybot.install.setup._check_ollama", return_value=False):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        self.assertEqual(result.home, home)


class TestRunSetupConfig(unittest.TestCase):
    """run_setup() writes the default config if absent and does NOT overwrite."""

    def test_writes_default_config_when_absent(self) -> None:
        root = temp_path()
        home = root / ".baybot"

        with patch("baybot.install.setup._check_ollama", return_value=False):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        config_path = home / "config.yaml"
        self.assertTrue(config_path.exists(), "config.yaml should have been created")
        self.assertTrue(result.config_written)

    def test_does_not_overwrite_existing_config(self) -> None:
        root = temp_path()
        home = root / ".baybot"
        home.mkdir(parents=True, exist_ok=True)
        config_path = home / "config.yaml"
        original_content = "owner_name: ExistingUser\n"
        config_path.write_text(original_content, encoding="utf-8")

        with patch("baybot.install.setup._check_ollama", return_value=False):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        # Content must remain unchanged
        self.assertEqual(config_path.read_text(encoding="utf-8"), original_content)
        self.assertFalse(result.config_written, "config_written should be False when file exists")

    def test_existing_dirs_not_in_created_list(self) -> None:
        """If dirs already exist, dirs_created list should not include them."""
        root = temp_path()
        home = root / ".baybot"
        # Pre-create all directories
        for subdir in ["logs", "db", "db/chroma", "db/faiss", "credentials"]:
            (home / subdir).mkdir(parents=True, exist_ok=True)

        with patch("baybot.install.setup._check_ollama", return_value=False):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        self.assertEqual(result.dirs_created, [], "No new dirs should have been reported")


class TestRunSetupOllama(unittest.TestCase):
    """run_setup() captures whether Ollama is reachable."""

    def test_ollama_reachable_true(self) -> None:
        root = temp_path()
        home = root / ".baybot"

        with patch("baybot.install.setup._check_ollama", return_value=True):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        self.assertTrue(result.ollama_reachable)

    def test_ollama_not_reachable_false(self) -> None:
        root = temp_path()
        home = root / ".baybot"

        with patch("baybot.install.setup._check_ollama", return_value=False):
            from baybot.install.setup import run_setup
            result = run_setup(home=home)

        self.assertFalse(result.ollama_reachable)


if __name__ == "__main__":
    unittest.main()
