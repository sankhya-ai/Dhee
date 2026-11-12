"""Preset factory methods for MemoryConfig.

Dhee 8 is local only, so the presets differ only in how much runs:
- minimal: hash vectors in memory, nothing persisted (tests and throwaway use)
- smart: EmbeddingGemma 2 + zvec, echo, categories, graph (the default stack)
- full: smart plus scenes and skills

Nothing here needs a key or an LLM.
"""

import os


def _data_dir() -> str:
    path = os.environ.get("DHEE_DATA_DIR") or os.path.join(os.path.expanduser("~"), ".dhee")
    os.makedirs(path, exist_ok=True)
    return path


def minimal_config():
    """Hash embedder, in-memory vector store, basic decay. No model download."""
    from dhee.configs.base import (
        CategoryMemConfig,
        EchoMemConfig,
        KnowledgeGraphConfig,
        ProfileConfig,
        SceneConfig,
        SkillConfig,
    )
    from dhee.local import local_memory_config

    config = local_memory_config(_data_dir(), collection_name="dhee_memories", embedder="mock", in_memory=True)
    config.echo = EchoMemConfig(enable_echo=False)
    config.category = CategoryMemConfig(enable_categories=False)
    config.graph = KnowledgeGraphConfig(enable_graph=False)
    config.scene = SceneConfig(enable_scenes=False, use_llm_summarization=False)
    config.profile = ProfileConfig(enable_profiles=False, use_llm_extraction=False)
    config.skill = SkillConfig(enable_skills=False, enable_mining=False)
    return config


def smart_config():
    """EmbeddingGemma 2 + zvec with echo, categories and the graph."""
    from dhee.configs.base import SceneConfig, SkillConfig
    from dhee.local import local_memory_config, vector_collection_for
    from dhee.provider_defaults import DEFAULT_COLLECTION

    data_dir = _data_dir()
    config = local_memory_config(
        data_dir,
        collection_name=DEFAULT_COLLECTION,
        vector_collection=vector_collection_for(data_dir, DEFAULT_COLLECTION),
    )
    config.scene = SceneConfig(enable_scenes=False, use_llm_summarization=False)
    config.skill = SkillConfig(enable_skills=True, enable_mining=False)
    config.profile.enable_profiles = False
    return config


def full_config():
    """smart plus scenes and skills."""
    from dhee.configs.base import SceneConfig, SkillConfig

    config = smart_config()
    config.scene = SceneConfig(enable_scenes=True, use_llm_summarization=False)
    config.skill = SkillConfig(enable_skills=True, enable_mining=True)
    config.profile.enable_profiles = True
    return config
