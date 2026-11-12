import json
import sqlite3

from dhee.cli_config import get_default_config, get_memory_instance, save_config




class FakeFullMemory:
    def __init__(self, config):
        self.config = config


def _write_history_embedding(data_dir, dims):
    conn = sqlite3.connect(data_dir / "history.db")
    try:
        conn.execute(
            "CREATE TABLE memories (id TEXT, embedding TEXT, tombstone INTEGER DEFAULT 0)"
        )
        conn.execute(
            "INSERT INTO memories (id, embedding, tombstone) VALUES (?, ?, 0)",
            ("mem-1", json.dumps([0.0] * dims)),
        )
        conn.commit()
    finally:
        conn.close()














def test_cli_vector_store_helper_uses_configured_dims_by_default(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DHEE_DATA_DIR", str(tmp_path))
    _write_history_embedding(tmp_path, 384)
    save_config(
        {
            "provider": "nvidia",
            "embedding_dims": 2048,
            "preserve_existing_embedding_dims": False,
            "vector_store": {
                "provider": "zvec",
                "config": {
                    "path": str(tmp_path / "zvec"),
                    "collection_name": "dhee_nvidia_2048",
                    "embedding_model_dims": 2048,
                },
            },
        }
    )
    captured = {}

    def fake_create(provider, config):
        captured["provider"] = provider
        captured["config"] = config
        return object()

    monkeypatch.setattr("dhee.utils.factory.VectorStoreFactory.create", fake_create)

    from dhee import cli

    cli._get_vector_store()

    assert captured["provider"] == "zvec"
    assert captured["config"]["collection_name"] == "dhee_nvidia_2048"
    assert captured["config"]["embedding_model_dims"] == 2048
