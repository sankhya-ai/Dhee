"""The one Dhee stack: EmbeddingGemma 2 on ONNX + zvec. No key, no LLM, no server.

``local_memory_config`` builds the MemoryConfig every Dhee entry point uses.
Steps that earlier releases ran through an LLM are switched off here and have
a rule-based path or are dropped; see docs/local-only.md.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

from dhee.configs.base import (
    CategoryMemConfig,
    EchoMemConfig,
    EmbedderConfig,
    EnrichmentConfig,
    FadeMemConfig,
    KnowledgeGraphConfig,
    LLMConfig,
    MemoryConfig,
    ProfileConfig,
    RerankConfig,
    SceneConfig,
    VectorStoreConfig,
    resolve_dhee_data_dir,
)
from dhee.provider_defaults import DEFAULT_COLLECTION, LOCAL_EMBEDDING_DIMS


def existing_zvec_dims(zvec_path: Union[str, os.PathLike], collection_name: str) -> Optional[int]:
    """Vector dimension of an existing zvec collection, or None."""
    collection_path = Path(zvec_path) / collection_name
    if not collection_path.exists():
        return None
    try:
        import zvec

        collection = zvec.open(str(collection_path))
        vectors = getattr(getattr(collection, "schema", None), "vectors", []) or []
        iterable = vectors.values() if isinstance(vectors, dict) else vectors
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


def vector_collection_for(
    data_dir: Union[str, os.PathLike, None],
    collection_name: str = DEFAULT_COLLECTION,
    *,
    embedder: str = "gemma",
) -> str:
    """Collection to use under ``data_dir``.

    A store made by an earlier release may hold vectors of another size (for
    example 2048 from a hosted embedder). Mixing sizes breaks writes, so such a
    store is left alone and a fresh ``<name>_<embedder>_<dims>`` collection is
    used beside it. The memories stay in history.db; re-embed them with
    ``dhee memory-quality reindex-vectors --apply``.
    """

    dims = LOCAL_EMBEDDING_DIMS if embedder == "gemma" else 384
    root = Path(resolve_dhee_data_dir(data_dir if data_dir else Path.home() / ".dhee"))
    existing = existing_zvec_dims(root / "zvec", collection_name)
    if existing and existing != dims:
        return f"{collection_name}_{embedder}_{dims}"
    return collection_name


def local_memory_config(
    data_dir: Union[str, os.PathLike, None] = None,
    *,
    collection_name: str = DEFAULT_COLLECTION,
    embedder: str = "gemma",
    in_memory: bool = False,
    enable_decay: bool = True,
    enable_echo: bool = True,
    enable_categories: bool = True,
    vector_collection: Optional[str] = None,
) -> MemoryConfig:
    """MemoryConfig for the local stack.

    ``embedder`` is ``"gemma"`` (EmbeddingGemma 2, 768 dims) or ``"mock"``
    (hash vectors, 384 dims, for tests only).
    """

    root = Path(resolve_dhee_data_dir(data_dir if data_dir else Path.home() / ".dhee"))
    root.mkdir(parents=True, exist_ok=True)
    if embedder == "gemma":
        dims, embedder_provider = LOCAL_EMBEDDING_DIMS, "embeddinggemma"
    else:
        dims, embedder_provider = 384, "simple"
    store_name = vector_collection or collection_name
    if in_memory:
        vector = VectorStoreConfig(
            provider="memory",
            config={"collection_name": store_name, "embedding_model_dims": dims},
        )
    else:
        vector = VectorStoreConfig(
            provider="zvec",
            config={
                "path": str(root / "zvec"),
                "collection_name": store_name,
                "embedding_model_dims": dims,
            },
        )
    return MemoryConfig(
        llm=LLMConfig(provider="mock", config={}),
        embedder=EmbedderConfig(provider=embedder_provider, config={"embedding_dims": dims}),
        vector_store=vector,
        history_db_path=str(root / "history.db"),
        collection_name=collection_name,
        embedding_model_dims=dims,
        fade=FadeMemConfig(enable_forgetting=enable_decay),
        # Echo runs at its rule-based "shallow" depth only (keywords from the text).
        echo=EchoMemConfig(enable_echo=enable_echo, auto_depth=False, default_depth="shallow"),
        # Categories come from the rule-based matcher, never from a model call.
        category=CategoryMemConfig(
            enable_categories=enable_categories,
            use_llm_categorization=False,
            auto_generate_summaries=False,
        ),
        graph=KnowledgeGraphConfig(enable_graph=True, use_llm_extraction=False),
        scene=SceneConfig(use_llm_summarization=False),
        profile=ProfileConfig(enable_profiles=False, use_llm_extraction=False),
        enrichment=EnrichmentConfig(enable_unified=False),
        rerank=RerankConfig(enable_rerank=False),
    )
