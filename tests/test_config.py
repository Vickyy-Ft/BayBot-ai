from __future__ import annotations

import unittest
from pathlib import Path

from baybot.config import (
    BaybotConfig,
    LLMConfig,
    MemoryConfig,
    VoiceConfig,
    WakeWordConfig,
    load_config,
    _minimal_yaml_load,
)
from tests.helpers import temp_path


def _write_config(root: Path, text: str) -> Path:
    cfg = root / "config.yaml"
    cfg.write_text(text, encoding="utf-8")
    return cfg


class TestMinimalYamlLoad(unittest.TestCase):
    def test_parses_simple_string(self) -> None:
        data = _minimal_yaml_load("owner_name: Alice\n")
        self.assertEqual(data["owner_name"], "Alice")

    def test_parses_nested(self) -> None:
        text = "llm:\n  model: llama3.1:8b\n  timeout_s: 30\n"
        data = _minimal_yaml_load(text)
        self.assertEqual(data["llm"]["model"], "llama3.1:8b")
        self.assertAlmostEqual(data["llm"]["timeout_s"], 30.0)

    def test_parses_booleans(self) -> None:
        data = _minimal_yaml_load("privacy:\n  mode: true\n")
        self.assertTrue(data["privacy"]["mode"])

    def test_parses_null(self) -> None:
        data = _minimal_yaml_load("home_assistant:\n  url: null\n")
        self.assertIsNone(data["home_assistant"]["url"])

    def test_ignores_comments(self) -> None:
        text = "# This is a comment\nowner_name: Bob\n"
        data = _minimal_yaml_load(text)
        self.assertEqual(data["owner_name"], "Bob")

    def test_parses_empty_list(self) -> None:
        data = _minimal_yaml_load("study_mode:\n  distraction_apps: []\n")
        self.assertEqual(data["study_mode"]["distraction_apps"], [])


class TestConfigDefaults(unittest.TestCase):
    def test_default_config_loads(self) -> None:
        root = temp_path()
        from baybot.paths import BaybotPaths

        paths = BaybotPaths(
            home=root, config=root / "config.yaml",
            credentials=root / "creds", db=root / "db", logs=root / "logs",
            chroma=root / "db" / "chroma", faiss=root / "db" / "faiss",
            finance_db=root / "db" / "finance.db", memory_db=root / "db" / "memory.sqlite",
            contacts_db=root / "db" / "contacts.sqlite", entities_db=root / "db" / "entities.sqlite",
            audit_log=root / "logs" / "audit.log", action_log=root / "logs" / "actions.log",
            error_log=root / "logs" / "errors.log", notification_log=root / "logs" / "notif.log",
        )
        paths.ensure()
        config = load_config(paths)
        self.assertIsInstance(config, BaybotConfig)
        self.assertEqual(config.owner_name, "Owner")
        self.assertEqual(config.llm.model, "llama3.1:8b")
        self.assertEqual(config.memory.backend, "sqlite")
        self.assertFalse(config.privacy.mode)
        self.assertFalse(config.wake_word.enabled)

    def test_custom_owner_name(self) -> None:
        root = temp_path()
        from baybot.paths import BaybotPaths

        paths = BaybotPaths(
            home=root, config=root / "config.yaml",
            credentials=root / "creds", db=root / "db", logs=root / "logs",
            chroma=root / "db" / "chroma", faiss=root / "db" / "faiss",
            finance_db=root / "db" / "finance.db", memory_db=root / "db" / "memory.sqlite",
            contacts_db=root / "db" / "contacts.sqlite", entities_db=root / "db" / "entities.sqlite",
            audit_log=root / "logs" / "audit.log", action_log=root / "logs" / "actions.log",
            error_log=root / "logs" / "errors.log", notification_log=root / "logs" / "notif.log",
        )
        paths.ensure()
        (root / "config.yaml").write_text("owner_name: Baybot Owner\n", encoding="utf-8")
        config = load_config(paths)
        self.assertEqual(config.owner_name, "Baybot Owner")

    def test_paths_resolve_under_baybot_home(self) -> None:
        root = temp_path()
        from baybot.paths import BaybotPaths

        paths = BaybotPaths(
            home=root, config=root / "config.yaml",
            credentials=root / "creds", db=root / "db", logs=root / "logs",
            chroma=root / "db" / "chroma", faiss=root / "db" / "faiss",
            finance_db=root / "db" / "finance.db", memory_db=root / "db" / "memory.sqlite",
            contacts_db=root / "db" / "contacts.sqlite", entities_db=root / "db" / "entities.sqlite",
            audit_log=root / "logs" / "audit.log", action_log=root / "logs" / "actions.log",
            error_log=root / "logs" / "errors.log", notification_log=root / "logs" / "notif.log",
        )
        paths.ensure()
        config = load_config(paths)
        self.assertTrue(config.automation.workflows_db.startswith(str(paths.home)))
        self.assertTrue(config.passive.observations_db.startswith(str(paths.home)))
        self.assertTrue(config.memory.chroma_path.startswith(str(paths.home)))

    def test_llm_config_fields(self) -> None:
        cfg = LLMConfig()
        self.assertIsInstance(cfg.model, str)
        self.assertIsInstance(cfg.base_url, str)
        self.assertGreater(cfg.timeout_s, 0)

    def test_wake_word_disabled_by_default(self) -> None:
        cfg = WakeWordConfig()
        self.assertFalse(cfg.enabled)

    def test_voice_config_has_stt_model(self) -> None:
        cfg = VoiceConfig()
        self.assertIsInstance(cfg.stt_model, str)
        self.assertGreater(cfg.record_seconds, 0)

    def test_memory_config_backend_default(self) -> None:
        cfg = MemoryConfig()
        self.assertEqual(cfg.backend, "sqlite")
        self.assertFalse(cfg.use_mem0)

    def test_privacy_off_by_default(self) -> None:
        config = BaybotConfig()
        self.assertFalse(config.privacy.mode)


class TestMemoryStoreFTS(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.stores.memory import SQLiteMemoryStore

        root = temp_path()
        self.store = SQLiteMemoryStore(root / "memory.sqlite")

    def test_store_and_retrieve(self) -> None:
        self.store.store("Python is a programming language", collection="conversations")
        results = self.store.retrieve("Python programming")
        self.assertTrue(len(results) >= 1)
        self.assertIn("Python", results[0].content)

    def test_deduplication(self) -> None:
        self.store.store("duplicate memory content", collection="conversations")
        self.store.store("duplicate memory content", collection="conversations")
        self.assertEqual(self.store.count(), 1)

    def test_retrieve_by_collection(self) -> None:
        self.store.store("project alpha notes", collection="projects")
        self.store.store("general chat", collection="conversations")
        results = self.store.retrieve("notes", collection="projects")
        self.assertTrue(all(r.collection == "projects" for r in results))

    def test_delete_removes_item(self) -> None:
        item = self.store.store("to be deleted", collection="conversations")
        self.store.delete(item.id)
        self.assertEqual(self.store.count(), 0)

    def test_export_and_import(self) -> None:
        self.store.store("exported memory", collection="conversations")
        exported = self.store.export_json()
        self.assertIn("exported memory", exported)

        self.store.clear_all()
        self.assertEqual(self.store.count(), 0)

        imported = self.store.import_json(exported)
        self.assertEqual(imported, 1)
        self.assertEqual(self.store.count(), 1)

    def test_list_all(self) -> None:
        self.store.store("first", collection="conversations")
        self.store.store("second", collection="preferences")
        items = self.store.list_all()
        self.assertEqual(len(items), 2)

    def test_list_all_by_collection(self) -> None:
        self.store.store("pref item", collection="preferences")
        self.store.store("conv item", collection="conversations")
        items = self.store.list_all(collection="preferences")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].collection, "preferences")


if __name__ == "__main__":
    unittest.main()
