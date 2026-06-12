from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from baybot.llm import OllamaClient
from baybot.models import MemoryItem, MemoryType, new_id, utc_now
from baybot.stores.memory import COLLECTIONS, SQLiteMemoryStore


class ChromaMemoryStore:
    """ChromaDB-backed memory store with Ollama embeddings."""

    def __init__(
        self,
        path: Path,
        llm: OllamaClient,
        *,
        fallback: SQLiteMemoryStore,
        embedding_model: str = "nomic-embed-text",
        similarity_threshold: float = 1.2,
    ) -> None:
        self.path = path
        self.llm = llm
        self.fallback = fallback
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.path.mkdir(parents=True, exist_ok=True)
        import chromadb  # type: ignore

        self.client = chromadb.PersistentClient(path=str(path))

    def _collection(self, name: str):
        if name not in COLLECTIONS:
            name = "conversations"
        return self.client.get_or_create_collection(name=name)

    def store(
        self,
        content: str,
        *,
        memory_type: MemoryType = "semantic",
        collection: str = "conversations",
        source: str = "text",
        entity_refs: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem:
        item = self.fallback.store(
            content,
            memory_type=memory_type,
            collection=collection,
            source=source,
            entity_refs=entity_refs,
            metadata=metadata,
        )
        embedding = self.llm.embed(content, model=self.embedding_model)
        self._collection(collection).add(
            ids=[item.id],
            documents=[content],
            embeddings=[embedding],
            metadatas=[
                {
                    "memory_type": memory_type,
                    "timestamp": item.timestamp.isoformat(),
                    "source": source,
                    "entity_refs": json.dumps(entity_refs or []),
                    "metadata": json.dumps(metadata or {}),
                }
            ],
        )
        return item

    def retrieve(self, query: str, *, k: int = 5, collection: str | None = None) -> list[MemoryItem]:
        if not query.strip():
            return self.fallback.retrieve(query, k=k, collection=collection)
        query_embedding = self.llm.embed(query, model=self.embedding_model)
        collections = [collection] if collection else list(COLLECTIONS)
        items: list[MemoryItem] = []
        for name in collections:
            result = self._collection(name).query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
            ids = result.get("ids", [[]])[0]
            docs = result.get("documents", [[]])[0]
            metas = result.get("metadatas", [[]])[0]
            distances = result.get("distances", [[]])[0]
            for mem_id, doc, meta, dist in zip(ids, docs, metas, distances, strict=False):
                if dist > self.similarity_threshold:
                    continue
                items.append(
                    MemoryItem(
                        id=str(mem_id),
                        content=str(doc),
                        memory_type=str(meta.get("memory_type", "semantic")),  # type: ignore[arg-type]
                        collection=str(name),
                        timestamp=datetime.fromisoformat(meta.get("timestamp")),
                        source=str(meta.get("source", "text")),
                        entity_refs=json.loads(meta.get("entity_refs", "[]")),
                        metadata=json.loads(meta.get("metadata", "{}")),
                    )
                )
        return items[:k] or self.fallback.retrieve(query, k=k, collection=collection)

    def last(self) -> MemoryItem | None:
        return self.fallback.last()

    def delete(self, memory_id: str) -> bool:
        deleted = self.fallback.delete(memory_id)
        for name in COLLECTIONS:
            try:
                self._collection(name).delete(ids=[memory_id])
            except Exception:
                pass
        return deleted

    def clear_all(self) -> int:
        count = self.fallback.clear_all()
        for name in COLLECTIONS:
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        return count

    def count(self) -> int:
        return self.fallback.count()


class Mem0Adapter:
    def __init__(self) -> None:
        try:
            from mem0 import Memory  # type: ignore
        except Exception as exc:
            raise RuntimeError("Mem0 is not installed.") from exc
        self.memory = Memory()

    def add(self, content: str, user_id: str = "owner") -> None:
        self.memory.add(content, user_id=user_id)

    def search(self, query: str, user_id: str = "owner") -> list[str]:
        result = self.memory.search(query, user_id=user_id)
        return [str(item.get("memory", item)) for item in result]


class FaissMemoryStore:
    """FAISS-backed memory search using Ollama embeddings and SQLite persistence."""

    def __init__(
        self,
        path: Path,
        llm: OllamaClient,
        *,
        fallback: SQLiteMemoryStore,
        embedding_model: str = "nomic-embed-text",
        similarity_threshold: float = 1.2,
    ) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self.index_path = self.path / "memories.faiss"
        self.map_path = self.path / "memories.json"
        self.llm = llm
        self.fallback = fallback
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        import faiss  # type: ignore

        self.faiss = faiss
        self.ids: list[str] = []
        self.index = None
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.map_path.exists():
            self.index = self.faiss.read_index(str(self.index_path))
            self.ids = json.loads(self.map_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.index is not None:
            self.faiss.write_index(self.index, str(self.index_path))
            self.map_path.write_text(json.dumps(self.ids), encoding="utf-8")

    def store(
        self,
        content: str,
        *,
        memory_type: MemoryType = "semantic",
        collection: str = "conversations",
        source: str = "text",
        entity_refs: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem:
        item = self.fallback.store(
            content,
            memory_type=memory_type,
            collection=collection,
            source=source,
            entity_refs=entity_refs,
            metadata=metadata,
        )
        import numpy as np  # type: ignore

        vector = np.asarray([self.llm.embed(content, model=self.embedding_model)], dtype="float32")
        if self.index is None:
            self.index = self.faiss.IndexFlatL2(vector.shape[1])
        self.index.add(vector)
        self.ids.append(item.id)
        self._save()
        return item

    def retrieve(self, query: str, *, k: int = 5, collection: str | None = None) -> list[MemoryItem]:
        if self.index is None or not self.ids:
            return self.fallback.retrieve(query, k=k, collection=collection)
        import numpy as np  # type: ignore

        vector = np.asarray([self.llm.embed(query, model=self.embedding_model)], dtype="float32")
        distances, indices = self.index.search(vector, min(k, len(self.ids)))
        results: list[MemoryItem] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.ids):
                continue
            if dist > self.similarity_threshold:
                continue
            item_id = self.ids[int(idx)]
            matches = [item for item in self.fallback.retrieve("", k=self.fallback.count()) if item.id == item_id]
            if matches and (collection is None or matches[0].collection == collection):
                results.append(matches[0])
        return results[:k] or self.fallback.retrieve(query, k=k, collection=collection)

    def last(self) -> MemoryItem | None:
        return self.fallback.last()

    def delete(self, memory_id: str) -> bool:
        return self.fallback.delete(memory_id)

    def clear_all(self) -> int:
        count = self.fallback.clear_all()
        self.ids = []
        self.index = None
        for path in [self.index_path, self.map_path]:
            if path.exists():
                path.unlink()
        return count

    def count(self) -> int:
        return self.fallback.count()
