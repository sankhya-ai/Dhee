"""Dhee 8: local only. No key, no LLM, zvec fusion, rule-based query parsing."""

import time
from datetime import datetime

import pytest

from dhee.query_parse import parse_query

NOW = datetime(2026, 11, 12, 14, 0).astimezone()


def _d(ts):
    return datetime.fromtimestamp(ts).date().isoformat()


def test_decide_last_week():
    p = parse_query("what did I decide about pricing last week", NOW, strip_scaffold=True)
    assert p.text == "pricing"
    assert (_d(p.created_from), _d(p.created_to)) == ("2026-11-02", "2026-11-09")
    assert p.filters == {"created_ts": {"gte": p.created_from, "lt": p.created_to}}


@pytest.mark.parametrize(
    "q,text,start",
    [
        ("meeting notes from yesterday", "meeting notes", "2026-11-11"),
        ("what did we say about the Postgres migration in March", "the Postgres migration", "2026-03-01"),
        ("anything about onboarding 3 weeks ago", "onboarding", "2026-10-19"),
        ("budget on 2026-03-05", "budget", "2026-03-05"),
        ("kubernetes in the last 10 days", "kubernetes", "2026-11-02"),
    ],
)
def test_dates(q, text, start):
    p = parse_query(q, NOW, strip_scaffold=True)
    assert p.text == text
    assert _d(p.created_from) == start


def test_default_keeps_the_question_words():
    p = parse_query("what did I decide about pricing last week", NOW)
    assert p.text == "what did I decide about pricing"


def test_no_date_leaves_query_alone():
    p = parse_query("what's the wifi password", NOW, strip_scaffold=True)
    assert p.filters == {} and p.text == "wifi password"
    assert parse_query("my mother in law may be late", NOW).filters == {}


def test_removed_providers_raise():
    from dhee.provider_defaults import RemovedProviderError, normalize_provider

    for name in ("openai", "gemini", "nvidia", "ollama"):
        with pytest.raises(RemovedProviderError):
            normalize_provider(name, strict=True)
    assert normalize_provider(None) == "gemma"


def test_zvec_fusion_and_date_filter(tmp_path):
    import random

    from dhee.vector_stores.zvec_store import ZvecStore

    st = ZvecStore({"path": str(tmp_path), "collection_name": "t", "embedding_model_dims": 16})
    rnd = random.Random(1)
    now = int(time.time())
    vecs = [[rnd.random() - 0.5 for _ in range(16)] for _ in range(40)]
    pl = [
        {"memory": f"note {i} about {'kubernetes' if i == 7 else 'misc'}", "user_id": "u",
         "memory_id": f"m{i}", "created_at": now - 86400 * i}
        for i in range(40)
    ]
    st.insert(vecs, pl, [f"id{i}" for i in range(40)])
    st.optimize()
    hits = st.search("kubernetes", vecs[0], limit=5, filters={"user_id": "u"})
    kw = [h for h in hits if h.id == "id7"]
    assert kw and kw[0].payload["fusion_score"] > 0 and kw[0].payload["fusion_rank"] <= 1
    assert all(-1.0001 <= h.score <= 1.0001 for h in hits)  # true cosine, not the fusion score
    ranged = st.search("note", vecs[0], limit=10, filters={"user_id": "u", "created_ts": {"gte": now - 86400 * 3, "lt": now + 10}})
    assert {h.id for h in ranged} == {"id0", "id1", "id2", "id3"}


def test_dhee_works_with_no_key_no_llm(tmp_path, monkeypatch):
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    from dhee import Dhee

    d = Dhee(provider="mock", data_dir=str(tmp_path), auto_context=False, auto_checkpoint=False)
    d.remember("We decided to price the Pro plan at 49 dollars")
    d.remember("The office wifi password is on the fridge")
    out = d.recall("what did I decide about pricing", limit=3)
    assert out and "price" in out[0]["memory"].lower()


def test_local_config_has_no_llm_and_768_dims(tmp_path):
    from dhee.local import local_memory_config

    cfg = local_memory_config(tmp_path, collection_name="c")
    assert cfg.llm.provider == "mock"
    assert cfg.embedder.provider in ("embeddinggemma", "gemma")
    assert cfg.embedding_model_dims == 768
    assert cfg.vector_store.provider == "zvec"
    assert cfg.graph.use_llm_extraction is False and cfg.scene.use_llm_summarization is False
    assert cfg.enrichment.enable_unified is False


def test_infer_true_without_llm_splits_sentences(tmp_path):
    from dhee.simple import Engram

    e = Engram(provider="mock", data_dir=str(tmp_path))
    r = e.add([{"role": "user", "content": "I moved to Lucknow in 2024. I prefer dark mode. Why?"}], user_id="u", infer=True)
    assert len(r["results"]) == 2


def test_date_filter_end_to_end_keeps_derived_nodes(tmp_path):
    from dhee.simple import Engram

    e = Engram(provider="mock", data_dir=str(tmp_path))
    e.add("We decided to price the Pro plan at 49 dollars", user_id="u")
    now = int(time.time())
    today = {"created_ts": {"gte": now - 3600, "lt": now + 3600}}
    past = {"created_ts": {"gte": now - 86400 * 10, "lt": now - 86400 * 3}}
    assert e.search("pricing decision", user_id="u", filters=today)
    assert e.search("pricing decision", user_id="u", filters=past) == []
