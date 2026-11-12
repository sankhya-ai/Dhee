import pytest

from dhee.local import vector_collection_for
from dhee.simple import Engram, _detect_provider


def test_detect_provider_is_always_local(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    assert _detect_provider() == "gemma"


def test_hosted_provider_name_raises(tmp_path):
    from dhee.provider_defaults import RemovedProviderError

    with pytest.raises(RemovedProviderError):
        Engram(provider="openai", data_dir=str(tmp_path))


def test_engram_mock_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    e = Engram(provider="mock", data_dir=str(tmp_path))
    assert e._provider == "mock"


def test_legacy_dimension_collection_is_kept_aside(tmp_path):
    from dhee.vector_stores.zvec_store import ZvecStore

    ZvecStore({"path": str(tmp_path / "zvec"), "collection_name": "dhee_memories", "embedding_model_dims": 2048})
    assert vector_collection_for(tmp_path, "dhee_memories", embedder="gemma") == "dhee_memories_gemma_768"
    assert vector_collection_for(tmp_path / "fresh", "dhee_memories", embedder="gemma") == "dhee_memories"
