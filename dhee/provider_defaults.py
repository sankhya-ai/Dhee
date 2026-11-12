"""Defaults shared across Dhee runtime surfaces.

Dhee 8 is local only. There is one stack: EmbeddingGemma 2 (ONNX, CPU) for
vectors and zvec for storage and search. No API key, no hosted model, no LLM.

The function names from earlier releases are kept so callers keep importing,
but they describe the one local stack. Names of removed hosted providers
(nvidia, openai, gemini, anthropic, ollama, openrouter, qwen) are not accepted:
see :func:`normalize_provider`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = "gemma"
DEFAULT_COLLECTION = "dhee"

LOCAL_EMBEDDER_MODEL = "embeddinggemma-2"
LOCAL_EMBEDDING_DIMS = 768

# Providers that Dhee 7 accepted and Dhee 8 does not.
REMOVED_PROVIDERS = frozenset(
    {
        "nvidia",
        "nim",
        "nvidia_nim",
        "openai",
        "gemini",
        "google",
        "google_gemini",
        "anthropic",
        "claude",
        "ollama",
        "openrouter",
        "qwen",
        "dhee",
    }
)

PROVIDER_DEFAULTS: Dict[str, Dict[str, Any]] = {
    # The one real stack: EmbeddingGemma 2 vectors, no LLM, no reranker model.
    "gemma": {
        "llm_model": None,
        "embedder_model": LOCAL_EMBEDDER_MODEL,
        "embedding_dims": LOCAL_EMBEDDING_DIMS,
        "reranker_provider": None,
        "reranker_model": "",
        "reranker_api_key_env": None,
        "env_var": None,
        "alt_env_vars": [],
    },
    # Hash-based 384-dim vectors for tests and for machines without the model.
    # Not semantic. Never chosen automatically.
    "mock": {
        "llm_model": None,
        "embedder_model": "simple",
        "embedding_dims": 384,
        "reranker_provider": None,
        "reranker_model": "",
        "reranker_api_key_env": None,
        "env_var": None,
        "alt_env_vars": [],
    },
}
PROVIDER_DEFAULTS["simple"] = PROVIDER_DEFAULTS["mock"]

EMBEDDING_DIMS_BY_MODEL: Dict[str, int] = {
    "embeddinggemma-2": 768,
    "embeddinggemma": 768,
    "simple": 384,
}


class RemovedProviderError(ValueError):
    """Raised when code asks for a hosted provider that Dhee 8 no longer has."""


def normalize_provider(provider: Optional[str] = None, *, strict: bool = False) -> str:
    """Return ``"gemma"`` or ``"mock"``.

    ``None`` and the local aliases give ``"gemma"``. A removed hosted provider
    raises :class:`RemovedProviderError` when ``strict`` is true (the Dhee
    constructors); otherwise it logs a warning and gives ``"gemma"`` so an old
    saved config does not stop Dhee from starting.
    """

    key = str(provider or DEFAULT_PROVIDER).strip().lower().replace("-", "_")
    aliases = {"embeddinggemma": "gemma", "embeddinggemma_2": "gemma", "local": "gemma", "simple": "mock"}
    key = aliases.get(key, key)
    if key in PROVIDER_DEFAULTS:
        return key
    if strict:
        raise RemovedProviderError(
            f"Dhee 8 is local only. Provider {provider!r} was removed; use Dhee() with no provider "
            "(EmbeddingGemma 2 + zvec), or pin dhee<8 to keep hosted providers."
        )
    logger.warning("Dhee 8 is local only; ignoring provider %r and using %r", provider, DEFAULT_PROVIDER)
    return DEFAULT_PROVIDER


def provider_defaults(provider: Optional[str] = None) -> Dict[str, Any]:
    return dict(PROVIDER_DEFAULTS[normalize_provider(provider)])


def embedding_dims_for(provider: Optional[str] = None, model: Optional[str] = None) -> int:
    if model:
        exact = EMBEDDING_DIMS_BY_MODEL.get(str(model).strip().lower())
        if exact:
            return int(exact)
    return int(provider_defaults(provider)["embedding_dims"])


def provider_embedder_config(
    provider: Optional[str] = None,
    *,
    model: Optional[str] = None,
    embedding_dims: Optional[int] = None,
    **_ignored: Any,
) -> Dict[str, Any]:
    """Embedder config for the local stack (dimensions only; there is no key)."""

    provider_id = normalize_provider(provider)
    dims = int(embedding_dims or embedding_dims_for(provider_id, model))
    return {"embedding_dims": dims}


def provider_llm_config(provider: Optional[str] = None, **_ignored: Any) -> Dict[str, Any]:
    """Dhee 8 has no LLM; there is nothing to configure."""

    return {}


def provider_reranker_config(provider: Optional[str] = None, **_ignored: Any) -> Optional[Dict[str, Any]]:
    """Dhee 8 has no reranker model."""

    return None


def provider_runtime_profile(provider: Optional[str] = None, **_ignored: Any) -> Dict[str, Any]:
    """The runtime profile of the local stack."""

    provider_id = normalize_provider(provider)
    defaults = PROVIDER_DEFAULTS[provider_id]
    dims = int(defaults["embedding_dims"])
    return {
        "provider": provider_id,
        "llm_provider": None,
        "embedder_provider": "embeddinggemma" if provider_id == "gemma" else "simple",
        "reranker_provider": None,
        "llm_model": None,
        "embedder_model": defaults["embedder_model"],
        "embedding_dims": dims,
        "llm_config": {},
        "embedder_config": {"embedding_dims": dims},
        "reranker_config": None,
        "local_only": True,
    }
