"""Config manager for ~/.dhee/config.json."""

import json
import os
import sqlite3
from typing import Any, Dict, Optional

from dhee.configs.base import VectorStoreConfig
from dhee.configs.base import _dhee_data_dir
from dhee.provider_defaults import (
    DEFAULT_COLLECTION,
    DEFAULT_PROVIDER,
    PROVIDER_DEFAULTS,
    provider_defaults,
)  # PROVIDER_DEFAULTS stays importable for older callers


class _DynamicPath:
    def __init__(self, resolver):
        self._resolver = resolver

    def __fspath__(self) -> str:
        return str(self._resolver())

    def __str__(self) -> str:
        return self.__fspath__()

    def __repr__(self) -> str:
        return repr(self.__fspath__())


def get_config_dir() -> str:
    """Return Dhee's current config/data directory.

    Keep this dynamic so tests, embedded runtimes, and harness installers that
    set ``HOME`` or ``DHEE_DATA_DIR`` after import do not accidentally write to
    the real user profile.
    """
    return _dhee_data_dir()


def get_config_path() -> str:
    return os.path.join(get_config_dir(), "config.json")


CONFIG_DIR = _DynamicPath(get_config_dir)
CONFIG_PATH = _DynamicPath(get_config_path)

def get_default_config() -> Dict[str, Any]:
    """Return default config structure."""
    defaults = provider_defaults(DEFAULT_PROVIDER)
    return {
        "version": "1",
        "provider": DEFAULT_PROVIDER,
        "embedder_model": defaults["embedder_model"],
        "embedding_dims": defaults["embedding_dims"],
        "vector_store": {
            "provider": "zvec",
            "config": {
                "collection_name": DEFAULT_COLLECTION,
                "embedding_model_dims": defaults["embedding_dims"],
            },
        },
        "packages": ["engram-memory"],
        "identity": {
            "user_id": "default",
        },
        "harnesses": {
            "claude_code": {
                "enabled": True,
                "router": True,
                "shared_task_context": True,
            },
            "codex": {
                "enabled": True,
                "shared_task_context": True,
                "auto_sync": True,
            },
        },
    }


def _merge_defaults(config: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(defaults)
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_defaults(value, merged[key])  # type: ignore[arg-type]
        else:
            merged[key] = value
    return merged


def load_config() -> Dict[str, Any]:
    """Load config from ~/.dhee/config.json or return defaults."""
    defaults = get_default_config()
    config_path = get_config_path()
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return _merge_defaults(json.load(f), defaults)
    return defaults


def save_config(config: Dict[str, Any]) -> None:
    """Write config to ~/.dhee/config.json."""
    config_dir = get_config_dir()
    os.makedirs(config_dir, exist_ok=True)
    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


def get_api_key(provider: str) -> Optional[str]:
    """Dhee 8 uses no API key. Kept so older imports keep working; always None."""
    return None


def _history_embedding_dims(config_dir: str) -> Optional[int]:
    """Return the dominant stored embedding dimension from history.db."""
    history_path = os.path.join(config_dir, "history.db")
    if not os.path.exists(history_path):
        return None
    try:
        conn = sqlite3.connect(history_path)
        try:
            rows = conn.execute(
                """
                SELECT embedding
                FROM memories
                WHERE tombstone = 0
                  AND embedding IS NOT NULL
                  AND embedding != ''
                LIMIT 200
                """
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return None

    counts: Dict[int, int] = {}
    for (raw_embedding,) in rows:
        try:
            parsed = json.loads(raw_embedding) if isinstance(raw_embedding, str) else raw_embedding
        except Exception:
            continue
        if isinstance(parsed, list) and parsed:
            counts[len(parsed)] = counts.get(len(parsed), 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


def _existing_zvec_dims(zvec_path: str, collection_name: str) -> Optional[int]:
    collection_path = os.path.join(zvec_path, collection_name)
    if not os.path.exists(collection_path):
        return None
    try:
        import zvec

        collection = zvec.open(collection_path)
        schema = getattr(collection, "schema", None)
        vectors = getattr(schema, "vectors", []) if schema is not None else []
        if isinstance(vectors, dict):
            iterable = vectors.values()
        else:
            iterable = vectors
        for vector_schema in iterable:
            name = getattr(vector_schema, "name", None)
            if name is None and isinstance(vector_schema, dict):
                name = vector_schema.get("name")
            if name != "embedding":
                continue
            dimension = getattr(vector_schema, "dimension", None)
            if dimension is None and isinstance(vector_schema, dict):
                dimension = vector_schema.get("dimension")
            return int(dimension) if dimension else None
    except Exception:
        return None
    return None


def _resolve_vector_store_config(
    config: Dict[str, Any],
    config_dir: str,
    embedding_dims: int,
) -> VectorStoreConfig:
    """Resolve the persistent vector store from config, defaulting to zvec."""
    configured_vector = config.get("vector_store")
    if isinstance(configured_vector, dict):
        provider = str(configured_vector.get("provider") or "").strip()
        vector_config = dict(configured_vector.get("config") or {})
    else:
        provider = str(
            config.get("vector_store_provider")
            or config.get("vector_provider")
            or ""
        ).strip()
        vector_config = dict(config.get("vector_store_config") or {})

    provider = provider.lower()
    if not provider:
        provider = "zvec"

    collection_name = str(
        vector_config.get("collection_name")
        or config.get("collection_name")
        or DEFAULT_COLLECTION
    )
    vector_config["collection_name"] = collection_name
    vector_config["embedding_model_dims"] = int(
        vector_config.get("embedding_model_dims")
        or vector_config.get("vector_size")
        or vector_config.get("embedding_dims")
        or embedding_dims
    )

    if provider == "zvec":
        vector_config["path"] = str(vector_config.get("path") or os.path.join(config_dir, "zvec"))
        existing_zvec_dims = _existing_zvec_dims(vector_config["path"], collection_name)
        collection_provider = str(config.get("provider") or DEFAULT_PROVIDER).strip().lower()
        target_collection_name = f"{collection_name}_{collection_provider}_{embedding_dims}"
        target_zvec_dims = _existing_zvec_dims(vector_config["path"], target_collection_name)
        if existing_zvec_dims and existing_zvec_dims != embedding_dims:
            vector_config["collection_name"] = target_collection_name
            vector_config["embedding_model_dims"] = embedding_dims
        elif target_zvec_dims == embedding_dims:
            vector_config["collection_name"] = target_collection_name
            vector_config["embedding_model_dims"] = embedding_dims
    else:
        raise RuntimeError(f"Unsupported persistent vector store provider: {provider}")

    return VectorStoreConfig(provider=provider, config=vector_config)


def get_memory_instance(config: Optional[Dict[str, Any]] = None):
    """Build the local Memory instance (EmbeddingGemma 2 + zvec, no LLM)."""
    from dhee.local import local_memory_config, vector_collection_for
    from dhee.memory.main import FullMemory

    config_dir = get_config_dir()
    collection = str((config or load_config()).get("collection_name") or DEFAULT_COLLECTION)
    return FullMemory(
        local_memory_config(
            config_dir,
            collection_name=collection,
            vector_collection=vector_collection_for(config_dir, collection),
        )
    )
