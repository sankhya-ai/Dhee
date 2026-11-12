"""Auto-setup for `dhee setup`. No prompts — detects environment and configures automatically."""

import logging
import os

from dhee.cli_config import (
    get_config_path,
    load_config,
    save_config,
)
from dhee.harness.install import install_harnesses
from dhee.provider_defaults import DEFAULT_COLLECTION, DEFAULT_PROVIDER, provider_defaults

logger = logging.getLogger(__name__)


def run_setup() -> None:
    """Auto-detect environment and configure. No prompts."""
    print("=" * 50)
    print(" dhee setup (auto-detect)")
    print("=" * 50)

    config = load_config()

    # Dhee 8 is local only: EmbeddingGemma 2 + zvec. Nothing to detect or choose.
    defaults = provider_defaults(DEFAULT_PROVIDER)
    config["provider"] = DEFAULT_PROVIDER
    config["embedder_model"] = defaults["embedder_model"]
    config["embedding_dims"] = defaults["embedding_dims"]
    config.pop("llm_model", None)
    config["vector_store"] = {
        "provider": "zvec",
        "config": {
            "collection_name": DEFAULT_COLLECTION,
            "embedding_model_dims": defaults["embedding_dims"],
        },
    }
    config["auto_configured"] = True
    print("  Local stack: EmbeddingGemma 2 + zvec. No API key, no LLM.")

    # Save config
    save_config(config)
    print(f"\n  Config saved to {get_config_path()}")

    # Auto-configure native harnesses
    print("\n  Configuring native harness integrations...")
    results = install_harnesses(harness="all", enable_router=True)
    for harness, result in results.items():
        label = "Claude Code" if harness == "claude_code" else "Codex"
        print(f"    {label}: {result.action}")

    print("\n" + "=" * 50)
    print(" Setup complete!")
    print()
    print(" Try:")
    print("   dhee install --harness all")
    print("   dhee harness status")
    print("   dhee quality-report")
    print("=" * 50)
