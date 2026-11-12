"""Hybrid recall on zvec: a BM25 word index beside the vectors, on the same documents."""

from __future__ import annotations

import os
import pwd
from pathlib import Path

import pytest

pytest.importorskip("zvec")

from dhee.embeddings import embeddinggemma as gemma  # noqa: E402
from dhee.vector_stores import zvec_store  # noqa: E402
from dhee.vector_stores.zvec_store import ZvecStore  # noqa: E402

TEXTS = {
    "deploy": "The worker service keeps its deploy in services/worker/deploy.yaml.",
    "docker": "The worker service keeps its Dockerfile in services/worker/Dockerfile.",
    "e2e": "The importer service runs its e2e checks with `make importer-e2e`.",
    "ship": "Deploys go out every Thursday.",
}
#: Meaning ranks the Dockerfile first for every query here; only words find the rest.
VECTORS = {"deploy": [0.9, 0.1, 0, 0], "docker": [1, 0, 0, 0], "e2e": [0, 1, 0, 0], "ship": [0, 0, 1, 0]}


def _store(path, name="probe") -> ZvecStore:
    return ZvecStore({"collection_name": name, "path": str(path), "embedding_model_dims": 4})


def _fill(store: ZvecStore) -> None:
    store.insert(
        vectors=[VECTORS[k] for k in TEXTS],
        payloads=[{"memory_id": k, "text": t, "user_id": "u2" if k == "ship" else "u"} for k, t in TEXTS.items()],
        ids=list(TEXTS),
    )


def test_word_hits_join_the_meaning_hits_with_their_true_similarity(tmp_path, monkeypatch):
    # DHEE_FUSION=none keeps the 7.x BM25-rank path; rrf (default) is tested in test_local_only.py.
    monkeypatch.setattr("dhee.vector_stores.zvec_store.FUSION_MODE", "none")
    store = _store(tmp_path)
    _fill(store)
    assert store.keyword_index
    results = {r.id: r for r in store.search(query="importer-e2e", vectors=[1, 0, 0, 0], limit=1)}
    # The vector search alone returns only the Dockerfile; the word index adds the e2e memory.
    assert set(results) == {"docker", "e2e"}
    assert results["e2e"].payload["keyword_rank"] == 0 and round(results["e2e"].score, 3) == 0.0
    assert "keyword_rank" not in results["docker"].payload
    # A stemmed word still matches ("deploying" -> "deploy"), and filters hold for word hits too.
    ranked = store.search(query="deploying", vectors=[1, 0, 0, 0], limit=4, filters={"user_id": "u"})
    assert "ship" not in {r.id for r in ranked}
    assert {r.id: r.payload.get("keyword_rank") for r in ranked}["deploy"] == 0
    # No query string, no word search: the store behaves as before.
    assert [r.id for r in store.search(query=None, vectors=[1, 0, 0, 0], limit=1)] == ["docker"]


def test_a_collection_made_before_the_word_index_is_rebuilt_with_it(tmp_path, monkeypatch):
    original = ZvecStore._schema

    def without_text(self, name, size):
        schema = original(self, name, size)
        return self._zvec.CollectionSchema(name=name, fields=[f for f in schema.fields if f.name != "text"], vectors=schema.vectors)

    monkeypatch.setattr(ZvecStore, "_schema", without_text)
    old = _store(tmp_path)
    assert not old.keyword_index
    _fill(old)
    assert old.search(query="importer-e2e", vectors=[1, 0, 0, 0], limit=1)[0].id == "docker"
    old.close()
    old._collection = None
    monkeypatch.setattr(ZvecStore, "_schema", original)

    new = _store(tmp_path)
    assert new.keyword_index and new.col_info()["doc_count"] == 4
    assert sorted(os.listdir(tmp_path)) == ["probe"]  # no copy or backup left behind
    assert {r.id for r in new.search(query="importer-e2e", vectors=[1, 0, 0, 0], limit=1)} == {"docker", "e2e"}
    assert new.get("ship").payload["text"] == TEXTS["ship"]
    _fill(new)  # writes after the rebuild are indexed too
    assert new.col_info()["doc_count"] == 4


def test_a_failed_rebuild_keeps_the_old_collection(tmp_path, monkeypatch):
    original = ZvecStore._schema
    monkeypatch.setattr(
        ZvecStore,
        "_schema",
        lambda self, name, size: self._zvec.CollectionSchema(name=name, fields=[f for f in original(self, name, size).fields if f.name != "text"], vectors=original(self, name, size).vectors),
    )
    old = _store(tmp_path)
    _fill(old)
    old.close()
    old._collection = None
    monkeypatch.setattr(ZvecStore, "_schema", original)
    monkeypatch.setattr(zvec_store, "_node_text", lambda payload: (_ for _ in ()).throw(RuntimeError("disk full")))
    kept = _store(tmp_path)
    assert not kept.keyword_index and kept.col_info()["doc_count"] == 4
    assert sorted(os.listdir(tmp_path)) == ["probe"]
    assert [r.id for r in kept.search(query="importer-e2e", vectors=[1, 0, 0, 0], limit=1)] == ["docker"]


_REAL_MODELS = os.environ.get("DHEE_MODELS_DIR") or str(Path(pwd.getpwuid(os.getuid()).pw_dir) / ".cache" / "dhee" / "models")


@pytest.mark.skipif(not gemma.is_available({"cache_dir": _REAL_MODELS}), reason="EmbeddingGemma 2 is not installed and downloaded")
def test_an_exact_file_or_command_wins_over_its_look_alikes(tmp_path, monkeypatch):
    from dhee import Dhee

    monkeypatch.setenv("DHEE_MODELS_DIR", _REAL_MODELS)
    monkeypatch.setenv("DHEE_OFFLINE", "1")
    dhee = Dhee(provider="gemma", data_dir=tmp_path, user_id="t", auto_context=False, auto_checkpoint=False)
    for name in ("Dockerfile", "deploy.yaml", "store.py", "queue.py"):
        dhee.remember(f"The worker service keeps its {name.split('.')[0]} in services/worker/{name}.")
    for check in ("smoke", "e2e", "unit"):
        dhee.remember(f"The importer service runs its {check} checks with `make importer-{check}`.")
    dhee.remember("Deploys go out from the release branch every Thursday.")
    assert "deploy.yaml" in dhee.recall("where is the worker deploy file", limit=3)[0]["memory"]
    assert "importer-e2e" in dhee.recall("importer-e2e", limit=3)[0]["memory"]
    top = dhee.recall("when do we ship to production", limit=3)[0]
    assert "Thursday" in top["memory"] and top["keyword_rank"] is None  # meaning alone still answers
