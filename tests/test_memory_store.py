from __future__ import annotations

import unittest
from pathlib import Path

from baybot.stores.memory import SQLiteMemoryStore
from tests.helpers import temp_path


class MemoryStoreTests(unittest.TestCase):
    def test_store_retrieve_and_delete(self) -> None:
        root = temp_path()
        store = SQLiteMemoryStore(root / "memory.sqlite")
        item = store.store("I prefer concise answers", collection="preferences")

        results = store.retrieve("concise answers")

        self.assertEqual(results[0].id, item.id)
        self.assertTrue(store.delete(item.id))
        self.assertEqual(store.count(), 0)


if __name__ == "__main__":
    unittest.main()
