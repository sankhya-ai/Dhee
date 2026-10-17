"""EmbeddingGemma 2 — the local embedder behind provider "gemma".

The first group needs neither the model nor onnxruntime. The live group runs
the real model when it is installed and downloaded (`dhee models download
gemma`), and skips otherwise.
"""

from __future__ import annotations

import math
import os
import pwd
from pathlib import Path

import pytest

from dhee.embeddings import embeddinggemma as gemma
from dhee.provider_defaults import embedding_dims_for, normalize_provider, provider_embedder_config
from dhee.utils.factory import EmbedderFactory


# ----- without the model ----------------------------------------------------


def test_gemma_is_a_keyless_provider_at_768_dimensions():
    assert normalize_provider("embeddinggemma") == "gemma"
    assert normalize_provider("local") == "ollama"  # an existing alias, untouched
    assert embedding_dims_for("gemma") == 768
    assert embedding_dims_for(model="embeddinggemma-2") == 768
    assert provider_embedder_config("gemma") == {"embedding_dims": 768}
    for name in ("gemma", "embeddinggemma"):
        assert isinstance(EmbedderFactory.create(name, {}), gemma.EmbeddingGemmaEmbedder)


def test_only_matryoshka_widths_and_known_builds_are_accepted():
    assert gemma.EmbeddingGemmaEmbedder({"embedding_dims": 256}).dims == 256
    with pytest.raises(ValueError):
        gemma.EmbeddingGemmaEmbedder({"embedding_dims": 384})
    with pytest.raises(ValueError):
        gemma.EmbeddingGemmaEmbedder({"variant": "q2"})


def test_searches_embed_as_queries_and_everything_else_as_documents():
    embedder = gemma.EmbeddingGemmaEmbedder()
    assert embedder._prefix("search") == "task: search result | query: "
    for action in (None, "add", "update", "categorize", "forget"):
        assert embedder._prefix(action) == "title: none | text: "


def test_models_live_in_a_shared_cache_that_can_be_moved(tmp_path, monkeypatch):
    monkeypatch.delenv("DHEE_MODELS_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert gemma.model_dir() == tmp_path / "xdg" / "dhee" / "models" / "embeddinggemma-2" / gemma.REVISION
    monkeypatch.setenv("DHEE_MODELS_DIR", str(tmp_path / "models"))
    assert gemma.models_dir() == tmp_path / "models"
    assert gemma.models_dir({"cache_dir": str(tmp_path / "x")}) == tmp_path / "x"
    assert not gemma.is_downloaded()


def test_downloads_are_pinned_whole_or_absent_and_can_be_switched_off(tmp_path, monkeypatch):
    import requests

    monkeypatch.setenv("DHEE_MODELS_DIR", str(tmp_path))
    fetched: list[str] = []

    class Response:
        def __init__(self, url: str, short: bool) -> None:
            self.url, self.short = url, short
            self.headers = {"content-length": "8"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size: int):
            yield b"1234" if self.short else b"12345678"

    short = {"value": True}
    monkeypatch.setattr(requests, "get", lambda url, **kw: (fetched.append(url), Response(url, short["value"]))[1])

    with pytest.raises(gemma.EmbeddingGemmaUnavailable, match="incomplete"):
        gemma.download()
    assert not list(tmp_path.rglob("*.part")) and not gemma.is_downloaded()

    short["value"] = False
    root = gemma.download()
    assert gemma.is_downloaded()
    assert all(f"/resolve/{gemma.REVISION}/" in url for url in fetched)
    assert sorted(p.name for p in root.rglob("*") if p.is_file()) == ["model_quantized.onnx", "model_quantized.onnx_data", "tokenizer.json"]

    monkeypatch.setenv("DHEE_OFFLINE", "1")
    with pytest.raises(gemma.EmbeddingGemmaUnavailable, match="downloads are off"):
        gemma.download({"variant": "q4"})


def test_batches_come_back_in_order_normalized_and_truncated():
    np = pytest.importorskip("numpy")

    class Encoding:
        def __init__(self, text: str) -> None:
            self.ids = list(range(1, len(text.split()) + 2))

    class Tokenizer:
        def encode_batch(self, texts):
            return [Encoding(t) for t in texts]

    class Session:
        def run(self, names, feeds):
            ids = feeds["input_ids"]
            # A vector whose first value is the row's token count: order is checkable.
            return [np.array([[float((row > 0).sum()), 3.0, 4.0] + [0.0] * 765 for row in ids], np.float32)]

    embedder = gemma.EmbeddingGemmaEmbedder({"embedding_dims": 128})
    embedder._session, embedder._tokenizer = Session(), Tokenizer()
    texts = ["one two three four five", "one", "one two three"]
    vectors = embedder.embed_batch(texts)
    assert [len(v) for v in vectors] == [128, 128, 128]
    for text, vector in zip(texts, vectors):
        assert math.isclose(sum(x * x for x in vector), 1.0, rel_tol=1e-5)
        count = len(("title: none | text: " + text).split()) + 1
        assert math.isclose(vector[0] / vector[1], count / 3.0, rel_tol=1e-5)


# ----- the real model -------------------------------------------------------

_REAL_MODELS = os.environ.get("DHEE_MODELS_DIR") or str(Path(pwd.getpwuid(os.getuid()).pw_dir) / ".cache" / "dhee" / "models")
live = pytest.mark.skipif(
    not gemma.is_available({"cache_dir": _REAL_MODELS}),
    reason="EmbeddingGemma 2 is not installed and downloaded (pip install 'dhee[gemma]'; dhee models download gemma)",
)


@pytest.fixture
def real_models(monkeypatch):
    monkeypatch.setenv("DHEE_MODELS_DIR", _REAL_MODELS)
    monkeypatch.setenv("DHEE_OFFLINE", "1")  # a live test never downloads


@live
def test_the_model_ranks_by_meaning(real_models):
    embedder = gemma.EmbeddingGemmaEmbedder()
    query = embedder.embed("Which planet is known as the Red Planet?", memory_action="search")
    docs = embedder.embed_batch(
        [
            "Venus is often called Earth's twin because of its similar size and proximity.",
            "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
            "Jupiter, the largest planet in our solar system, has a prominent red spot.",
        ]
    )
    scores = [sum(a * b for a, b in zip(query, doc)) for doc in docs]
    assert len(query) == 768 and scores.index(max(scores)) == 1
    # The model card's own example scores Mars at 0.854 at full precision.
    assert 0.8 < scores[1] < 0.9


@live
def test_a_gemma_memory_recalls_by_meaning_not_shared_words(real_models, tmp_path):
    from dhee import Dhee

    dhee = Dhee(provider="gemma", data_dir=tmp_path, user_id="t", auto_context=False, auto_checkpoint=False)
    for fact in (
        "The project runs its tests with `make test`.",
        "Deploys go out from the release branch every Thursday.",
        "The owner prefers dark mode in every app.",
    ):
        dhee.remember(fact)
    hits = dhee.recall("which command runs the test suite", limit=3)
    assert hits and "make test" in hits[0]["memory"]
    hits = dhee.recall("when do we ship to production", limit=3)
    assert hits and "Thursday" in hits[0]["memory"]


@live
def test_switching_to_gemma_reembeds_what_the_hash_embedder_stored(real_models, tmp_path):
    from dhee import Dhee

    old = Dhee(provider="mock", data_dir=tmp_path, user_id="t", auto_context=False, auto_checkpoint=False)
    old.remember("The project runs its tests with `make test`.")
    old.remember("Deploys go out from the release branch every Thursday.")
    del old

    new = Dhee(provider="gemma", data_dir=tmp_path, user_id="t", auto_context=False, auto_checkpoint=False)
    assert not new.recall("when do we ship to production", limit=3)  # the old vectors live elsewhere
    report = new._engram.repair_memory_vectors(user_id=None, dry_run=False, reembed=True)
    assert report["reembedded"] == 2 and report["repair_count"] == 2
    hits = new.recall("when do we ship to production", limit=3)
    assert hits and "Thursday" in hits[0]["memory"]


def test_zvec_scores_are_similarities_like_every_other_store(tmp_path):
    pytest.importorskip("zvec")
    from dhee.vector_stores.zvec_store import ZvecStore

    store = ZvecStore({"collection_name": "probe", "path": str(tmp_path), "embedding_model_dims": 4})
    store.insert(vectors=[[1, 0, 0, 0], [0, 1, 0, 0], [0.6, 0.8, 0, 0]], payloads=[{}, {}, {}], ids=["same", "orthogonal", "between"])
    results = store.search(query=None, vectors=[1, 0, 0, 0], limit=3)
    assert [r.id for r in results] == ["same", "between", "orthogonal"]
    assert [round(r.score, 3) for r in results] == [1.0, 0.6, 0.0]


@live
def test_a_standing_rule_cannot_outrank_the_memory_that_answers(real_models, tmp_path):
    from dhee import Dhee

    dhee = Dhee(provider="gemma", data_dir=tmp_path, user_id="t", auto_context=False, auto_checkpoint=False)
    dhee.remember("Runtime changes must be recorded in runtime/VENDORED.md.")  # a rule: boosted
    dhee.remember("The project runs its tests with `make test`.")
    hits = dhee.recall("which command runs the test suite", limit=2)
    assert "make test" in hits[0]["memory"]
    hits = dhee.recall("where do I record a change to the runtime", limit=2)
    assert "VENDORED" in hits[0]["memory"]
