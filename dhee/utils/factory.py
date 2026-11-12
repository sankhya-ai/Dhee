"""Factories for the local Dhee stack: EmbeddingGemma 2 (or hash vectors) and zvec."""

import logging
from typing import Any, Dict, Optional, Tuple

from dhee.provider_defaults import DEFAULT_PROVIDER, RemovedProviderError, embedding_dims_for

logger = logging.getLogger(__name__)


def _detect_provider() -> Tuple[str, str]:
    """Dhee 8 has one provider. Returns (embedder_provider, llm_provider)."""
    return (DEFAULT_PROVIDER, "mock")


class EmbedderFactory:
    @classmethod
    def create(cls, provider: str, config: Dict[str, Any]):
        if provider == "simple":
            from dhee.embeddings.simple import SimpleEmbedder

            return SimpleEmbedder(config)
        if provider in ("embeddinggemma", "gemma"):
            from dhee.embeddings.embeddinggemma import EmbeddingGemmaEmbedder

            return EmbeddingGemmaEmbedder(config)
        raise RemovedProviderError(
            f"Embedder provider {provider!r} is not available: Dhee 8 is local only "
            "(EmbeddingGemma 2). Pin dhee<8 for hosted embedders."
        )

    @classmethod
    def create_auto(cls, config: Optional[Dict[str, Any]] = None):
        """The local EmbeddingGemma 2 embedder."""
        cfg = dict(config or {})
        cfg.setdefault("embedding_dims", embedding_dims_for(DEFAULT_PROVIDER))
        return cls.create("embeddinggemma", cfg)


class LLMFactory:
    """Dhee 8 has no LLM. ``mock`` is a no-op that returns empty text."""

    @classmethod
    def create(cls, provider: str, config: Dict[str, Any]):
        if provider in ("mock", "none"):
            from dhee.llms.mock import MockLLM

            return MockLLM(config)
        raise RemovedProviderError(
            f"LLM provider {provider!r} is not available: Dhee 8 runs without an LLM. "
            "Pin dhee<8 for hosted or Ollama models."
        )

    @classmethod
    def create_auto(cls, config: Optional[Dict[str, Any]] = None):
        return cls.create("mock", dict(config or {}))


class VectorStoreFactory:
    @classmethod
    def create(cls, provider: str, config: Dict[str, Any]):
        if provider == "memory":
            from dhee.vector_stores.memory import InMemoryVectorStore

            return InMemoryVectorStore(config)
        if provider == "zvec":
            from dhee.vector_stores.zvec_store import ZvecStore

            return ZvecStore(config)
        raise ValueError(f"Unsupported vector store provider: {provider}")
