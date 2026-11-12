"""zvec vector store implementation.

Uses zvec (0.7+) for HNSW vector similarity search with cosine distance,
and — on the same documents — a BM25 full-text index over each node's text.
A search with a query string runs both: the meaning hits, plus the word hits
the meaning search ranked out of reach (an exact command, a path, a name).
Every result still carries a true cosine similarity; a word hit also carries
its BM25 rank (``payload["keyword_rank"]``, 0 best), which the search
pipeline turns into a small boost.

zvec cannot add a string column to an existing collection, so a collection
created before the text index is rebuilt once, on open, into one that has it.
Directory-based collections at ~/.dhee/zvec/ by default.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from typing import Any, Dict, List, Optional

from dhee.memory.utils import matches_filters
from dhee.vector_stores.base import MemoryResult, VectorStoreBase

logger = logging.getLogger(__name__)

# Promoted scalar fields stored natively in zvec for efficient filtering
_PROMOTED_FIELDS = {"user_id", "agent_id", "created_ts"}
#: Epoch-seconds scalar promoted from the payload so date ranges run inside zvec.
_TS_FIELD_NAME = "created_ts"

# HNSW tuning. zvec's own defaults (m=50, ef_construction=500, query ef=300) are
# sized for millions of vectors; for a personal store these are measured faster
# with no recall loss (see docs/local-only.md and benchmarks/local_recall).
HNSW_M = int(os.environ.get("DHEE_HNSW_M", "24"))
HNSW_EF_CONSTRUCTION = int(os.environ.get("DHEE_HNSW_EF_CONSTRUCTION", "200"))
HNSW_EF_SEARCH = int(os.environ.get("DHEE_HNSW_EF_SEARCH", "100"))
#: Fusion of vector + BM25 inside zvec: "rrf" (default), "weighted", or "none".
FUSION_MODE = os.environ.get("DHEE_FUSION", "rrf")
RRF_RANK_CONSTANT = 60
#: Fold new vectors into the HNSW graph once this many writes are pending.
OPTIMIZE_EVERY = int(os.environ.get("DHEE_OPTIMIZE_EVERY", "200"))


def _payload_ts(payload: Dict[str, Any]) -> int:
    """Epoch seconds of a memory payload (created_at / timestamp), 0 if unknown."""
    from datetime import datetime, timezone

    for key in ("created_at", "timestamp", "updated_at"):
        value = payload.get(key)
        if value in (None, ""):
            continue
        if isinstance(value, (int, float)):
            return int(value)
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except Exception:
            continue
    return 0

_VECTOR_FIELD_NAME = "embedding"
_TEXT_FIELD_NAME = "text"


def _node_text(payload: Dict[str, Any]) -> str:
    """The words a node is found by: its own text (a primary, echo or fact node)."""
    return str(payload.get("text") or payload.get("fact_text") or payload.get("memory") or "")


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _build_filter_string(filters: Dict[str, Any]) -> Optional[str]:
    """Translate a dict of filters into zvec SQL-like filter syntax.

    zvec 0.2.0 uses single = for equality (SQL style).
    """
    parts = []
    for key, value in filters.items():
        if key not in _PROMOTED_FIELDS:
            continue
        if isinstance(value, dict):
            # Range filter, e.g. {"created_ts": {"gte": 1700000000, "lt": 1700600000}}
            # Derived nodes (echo/keyword vectors) carry no date (created_ts = 0). They
            # pass here and are judged on their memory's date after the lookup.
            bounds = [
                f"{key} {sym} {int(value[op])}"
                for op, sym in (("gte", ">="), ("gt", ">"), ("lte", "<="), ("lt", "<"))
                if op in value and isinstance(value[op], (int, float))
            ]
            if bounds:
                parts.append("(" + " AND ".join(bounds) + f" OR {key} = 0)")
        elif isinstance(value, str):
            parts.append(f"{key} = '{value}'")
        elif isinstance(value, (int, float)):
            parts.append(f"{key} = {value}")
    if not parts:
        return None
    return " AND ".join(parts)


def _doc_fields(doc: Any) -> Dict[str, Any]:
    """Return zvec document fields across zvec 0.2-0.4 shapes."""
    if isinstance(doc, dict):
        fields = doc.get("fields", {})
    else:
        fields = getattr(doc, "fields", {})
    return fields if isinstance(fields, dict) else {}


def _doc_vectors(doc: Any) -> Dict[str, Any]:
    """Return zvec document vectors across zvec 0.2-0.4 shapes."""
    if isinstance(doc, dict):
        vectors = doc.get("vectors", {})
    else:
        vectors = getattr(doc, "vectors", {})
    return vectors if isinstance(vectors, dict) else {}


def _doc_has_field(doc: Any, name: str) -> bool:
    has_field = getattr(doc, "has_field", None)
    if callable(has_field):
        try:
            return bool(has_field(name))
        except Exception:
            return False
    return name in _doc_fields(doc)


def _doc_field(doc: Any, name: str, default: Any = None) -> Any:
    field = getattr(doc, "field", None)
    if callable(field):
        try:
            return field(name)
        except Exception:
            return default
    return _doc_fields(doc).get(name, default)


def _doc_id(doc: Any, fallback: str = "") -> str:
    if isinstance(doc, dict):
        value = doc.get("id") or _doc_field(doc, "uuid", fallback)
    else:
        value = getattr(doc, "id", None) or _doc_field(doc, "uuid", fallback)
    return str(value or fallback)


def _doc_score(doc: Any) -> float:
    if isinstance(doc, dict):
        value = doc.get("score", 0.0)
    else:
        value = getattr(doc, "score", 0.0)
    try:
        return float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0


def _payload_from_doc(doc: Any) -> Dict[str, Any]:
    try:
        pj = _doc_field(doc, "payload_json", "")
        payload = json.loads(pj or "{}")
        return payload if isinstance(payload, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


class ZvecStore(VectorStoreBase):
    """Vector store backed by zvec 0.2.0 (Rust HNSW engine)."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        config = config or {}
        self.config = config
        self.collection_name = config.get("collection_name", "dhee_memories")
        self.vector_size = (
            config.get("embedding_model_dims")
            or config.get("vector_size")
            or config.get("embedding_dims")
            or 1536
        )
        from dhee.configs.base import _dhee_data_dir
        db_path = config.get(
            "path",
            os.path.join(_dhee_data_dir(), "zvec"),
        )
        os.makedirs(db_path, exist_ok=True)
        self._db_path = db_path

        self._lock = threading.RLock()
        self._closed = False
        self._unindexed = 0  # writes since the last optimize()
        #: Whether the collection has the BM25 text index (see the module doc).
        self.keyword_index = False

        import zvec
        self._zvec = zvec

        self._collection = self._ensure_collection(self.collection_name, self.vector_size)

    def _collection_path(self, name: str) -> str:
        return os.path.join(self._db_path, name)

    def _ensure_collection(self, name: str, vector_size: int):
        """Open or create a zvec collection with HNSW index."""
        col_path = self._collection_path(name)

        # Try opening existing collection first
        try:
            col = self._zvec.open(col_path)
        except Exception:
            col = None
        if col is not None:
            if not self._has_text_field(col) or not self._has_field(col, _TS_FIELD_NAME):
                col = self._rebuild_with_text(col, name, vector_size)
            self.keyword_index = self._has_text_field(col)
            return col

        try:
            col = self._zvec.create_and_open(col_path, self._schema(name, vector_size))
        except Exception:
            # Another process may have created it
            col = self._zvec.open(col_path)
        self.keyword_index = self._has_text_field(col)
        return col

    def _schema(self, name: str, vector_size: int):
        zvec = self._zvec
        return zvec.CollectionSchema(
            name=name,
            fields=[
                zvec.FieldSchema("uuid", zvec.DataType.STRING),
                zvec.FieldSchema("user_id", zvec.DataType.STRING),
                zvec.FieldSchema("agent_id", zvec.DataType.STRING),
                zvec.FieldSchema("payload_json", zvec.DataType.STRING),
                zvec.FieldSchema(
                    _TS_FIELD_NAME,
                    zvec.DataType.INT64,
                    nullable=True,
                    index_param=zvec.InvertIndexParam(enable_range_optimization=True),
                ),
                zvec.FieldSchema(
                    _TEXT_FIELD_NAME,
                    zvec.DataType.STRING,
                    nullable=True,
                    # Lowercased and stemmed: "deploying" finds "deploy".
                    index_param=zvec.FtsIndexParam(tokenizer_name="standard", filters=["lowercase", "stemmer"]),
                ),
            ],
            vectors=zvec.VectorSchema(
                _VECTOR_FIELD_NAME,
                data_type=zvec.DataType.VECTOR_FP32,
                dimension=vector_size,
                index_param=zvec.HnswIndexParam(
                    metric_type=zvec.MetricType.COSINE, m=HNSW_M, ef_construction=HNSW_EF_CONSTRUCTION
                ),
            ),
        )

    @staticmethod
    def _has_field(col: Any, name: str) -> bool:
        try:
            return any(f.name == name for f in col.schema.fields)
        except Exception:
            return False

    @staticmethod
    def _has_text_field(col: Any) -> bool:
        try:
            return any(f.name == _TEXT_FIELD_NAME for f in col.schema.fields)
        except Exception:
            return False

    def _rebuild_with_text(self, old: Any, name: str, vector_size: int):
        """Copy a collection made before the text index into one with it, then swap.

        The old collection stays in place until the copy is whole; on any
        failure it is kept and searched by meaning only.
        """
        import shutil

        path = self._collection_path(name)
        building = f"{path}.rebuilding"
        retired = f"{path}.retired"
        shutil.rmtree(building, ignore_errors=True)
        shutil.rmtree(retired, ignore_errors=True)
        try:
            new = self._zvec.create_and_open(building, self._schema(name, vector_size))
            batch: List[Any] = []
            copied = 0
            with old.iter_docs(include_vector=True) as docs:
                for doc in docs:
                    fields = _doc_fields(doc)
                    payload = _payload_from_doc(doc)
                    vector = _doc_vectors(doc).get(_VECTOR_FIELD_NAME)
                    if vector is None:
                        continue
                    batch.append(
                        self._zvec.Doc(
                            id=_doc_id(doc),
                            vectors={_VECTOR_FIELD_NAME: list(vector)},
                            fields={
                                "uuid": str(fields.get("uuid") or _doc_id(doc)),
                                "user_id": str(fields.get("user_id") or ""),
                                "agent_id": str(fields.get("agent_id") or ""),
                                "payload_json": str(fields.get("payload_json") or "{}"),
                                _TEXT_FIELD_NAME: _node_text(payload),
                                _TS_FIELD_NAME: _payload_ts(payload),
                            },
                        )
                    )
                    if len(batch) >= 256:
                        new.upsert(batch)
                        copied += len(batch)
                        batch = []
            if batch:
                new.upsert(batch)
                copied += len(batch)
            new.flush()
            new.close()
            old.close()
            os.replace(path, retired)
            os.replace(building, path)
            shutil.rmtree(retired, ignore_errors=True)
            logger.info("zvec collection %s rebuilt with a text index (%d nodes)", name, copied)
            return self._zvec.open(path)
        except Exception as exc:
            logger.warning("zvec text index not added to %s; searching by meaning only: %s", name, exc)
            shutil.rmtree(building, ignore_errors=True)
            if not os.path.exists(path) and os.path.exists(retired):
                os.replace(retired, path)
            try:
                return self._zvec.open(path)
            except Exception:
                return old

    def create_col(self, name: str, vector_size: int, distance: str = "cosine") -> None:
        self._check_open()
        self._ensure_collection(name, vector_size)

    def insert(
        self,
        vectors: List[List[float]],
        payloads: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> None:
        self._check_open()
        payloads = payloads or [{} for _ in vectors]
        if len(payloads) != len(vectors):
            raise ValueError("payloads length must match vectors length")
        if ids is not None and len(ids) != len(vectors):
            raise ValueError("ids length must match vectors length")
        ids = ids or [str(uuid.uuid4()) for _ in vectors]

        for vector in vectors:
            if len(vector) != self.vector_size:
                raise ValueError(
                    f"Vector has {len(vector)} dimensions, expected {self.vector_size}"
                )

        with self._lock:
            docs = []
            for vector_id, vector, payload in zip(ids, vectors, payloads):
                user_id = str(payload.get("user_id", ""))
                agent_id = str(payload.get("agent_id", ""))
                payload_json = json.dumps(payload, default=str)

                fields = {
                    "uuid": vector_id,
                    "user_id": user_id,
                    "agent_id": agent_id,
                    "payload_json": payload_json,
                }
                if self.keyword_index:
                    fields[_TEXT_FIELD_NAME] = _node_text(payload)
                fields[_TS_FIELD_NAME] = _payload_ts(payload)
                doc = self._zvec.Doc(id=vector_id, vectors={_VECTOR_FIELD_NAME: vector}, fields=fields)
                docs.append(doc)

            self._unindexed += len(docs)
            try:
                self._collection.upsert(docs)
            except Exception:
                # Fallback: insert one by one
                for doc in docs:
                    try:
                        self._collection.upsert(doc)
                    except Exception as e:
                        logger.warning("zvec upsert failed for %s: %s", doc.id, e)
            # Flush to make data immediately searchable
            try:
                self._collection.flush()
            except Exception:
                pass

    def search(
        self,
        query: Optional[str],
        vectors: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[MemoryResult]:
        """Nearest nodes by cosine, fused with BM25 by zvec when ``query`` is given.

        ``MemoryResult.score`` is always the true cosine similarity. With fusion on,
        the order and ``payload["fusion_score"]`` (RRF or weighted, normalised to
        0..1) and ``payload["keyword_rank"]`` come from one zvec hybrid query.
        """
        self._check_open()

        has_non_promoted = filters and any(
            k not in _PROMOTED_FIELDS for k in filters
        )
        fetch_limit = limit * 3 if has_non_promoted else limit

        zvec_filter = _build_filter_string(filters) if filters else None
        z = self._zvec
        if self._unindexed >= OPTIMIZE_EVERY:
            self.optimize()
        hybrid = bool(query and query.strip() and self.keyword_index and FUSION_MODE in ("rrf", "weighted"))

        with self._lock:
            try:
                vq = z.Query(
                    field_name=_VECTOR_FIELD_NAME, vector=vectors, param=z.HnswQueryParam(ef=HNSW_EF_SEARCH)
                ) 
                kwargs: Dict[str, Any] = {"queries": vq, "topk": fetch_limit}
                if zvec_filter:
                    kwargs["filter"] = zvec_filter
                raw_results = self._collection.query(**kwargs)
            except Exception as e:
                logger.warning("zvec search failed: %s", e)
                return []

        results = []
        for doc in raw_results:
            payload = _payload_from_doc(doc)

            if has_non_promoted and not matches_filters(payload, filters):
                continue

            results.append(
                MemoryResult(
                    id=str(_doc_field(doc, "uuid", _doc_id(doc))),
                    # zvec reports cosine *distance* (1 - cos: 0 is identical);
                    # every other store, and every caller, means similarity.
                    score=1.0 - _doc_score(doc),
                    payload=payload,
                )
            )
        results = results[:limit]
        if query and query.strip() and self.keyword_index:
            if hybrid:
                results = self._fused(results, query, vectors, fetch_limit, zvec_filter, filters if has_non_promoted else None, limit)
            else:
                results = self._with_keyword_hits(results, query, vectors, fetch_limit, zvec_filter, filters if has_non_promoted else None, limit)
        return results

    def _fused(
        self,
        results: List[MemoryResult],
        query: str,
        vector: List[float],
        fetch_limit: int,
        zvec_filter: Optional[str],
        payload_filters: Optional[Dict[str, Any]],
        limit: int,
    ) -> List[MemoryResult]:
        """Order by zvec's own RRF/weighted fusion of the vector and BM25 queries."""
        z = self._zvec
        if FUSION_MODE == "weighted":
            reranker = z.WeightedReRanker(weights={_VECTOR_FIELD_NAME: 0.7, _TEXT_FIELD_NAME: 0.3})
        else:
            reranker = z.RrfReRanker(rank_constant=RRF_RANK_CONSTANT)
        with self._lock:
            try:
                queries = [
                    z.Query(field_name=_VECTOR_FIELD_NAME, vector=vector, param=z.HnswQueryParam(ef=HNSW_EF_SEARCH)),
                    z.Query(field_name=_TEXT_FIELD_NAME, fts=z.Fts(match_string=query)),
                ]
                kwargs: Dict[str, Any] = {"queries": queries, "topk": max(fetch_limit, limit), "reranker": reranker}
                if zvec_filter:
                    kwargs["filter"] = zvec_filter
                hits = list(self._collection.query(**kwargs))
            except Exception as e:
                logger.debug("zvec fused search skipped: %s", e)
                return self._with_keyword_hits(results, query, vector, fetch_limit, zvec_filter, payload_filters, limit)
        if not hits:
            return results
        cos = {r.id: r for r in results}
        top = max((float(_doc_score(h)) for h in hits), default=0.0) or 1.0
        fused: List[MemoryResult] = []
        missing: List[tuple] = []
        for rank, doc in enumerate(hits):
            payload = _payload_from_doc(doc)
            if payload_filters and not matches_filters(payload, payload_filters):
                continue
            node_id = str(_doc_field(doc, "uuid", _doc_id(doc)))
            extra = {"fusion_score": float(_doc_score(doc)) / top, "fusion_rank": rank}
            known = cos.get(node_id)
            if known is not None:
                known.payload = {**(known.payload or payload), **extra}
                fused.append(known)
            else:
                missing.append((node_id, payload, extra))
        if missing:
            with self._lock:
                try:
                    fetched = self._collection.fetch([m[0] for m in missing]) or {}
                except Exception:
                    fetched = {}
            for node_id, payload, extra in missing:
                doc = fetched.get(node_id)
                stored = _doc_vectors(doc).get(_VECTOR_FIELD_NAME) if doc is not None else None
                if stored is None and isinstance(doc, dict):
                    stored = doc.get(_VECTOR_FIELD_NAME)
                if stored is None:
                    continue
                fused.append(MemoryResult(id=node_id, score=_cosine(vector, list(stored)), payload={**payload, **extra}))
        # Vector-only nodes the hybrid query dropped keep their place at the end.
        seen = {r.id for r in fused}
        fused.extend(r for r in results if r.id not in seen)
        return fused[: max(limit, 1) * 2]

    def optimize(self) -> None:
        """Build the HNSW index over everything written so far.

        zvec keeps fresh vectors in a flat buffer that is scanned linearly until
        ``optimize()`` folds them into the graph. Dhee calls this after bulk writes
        and on close so reads stay fast.
        """
        self._check_open()
        with self._lock:
            try:
                self._collection.optimize()
                self._unindexed = 0
            except Exception as e:
                logger.debug("zvec optimize skipped: %s", e)

    def _with_keyword_hits(
        self,
        results: List[MemoryResult],
        query: str,
        vector: List[float],
        fetch_limit: int,
        zvec_filter: Optional[str],
        payload_filters: Optional[Dict[str, Any]],
        limit: int,
    ) -> List[MemoryResult]:
        """Add the BM25 hits for ``query``: ranks on every node of their memory, new nodes scored by cosine."""
        with self._lock:
            try:
                kwargs: Dict[str, Any] = {
                    "queries": self._zvec.Query(field_name=_TEXT_FIELD_NAME, fts=self._zvec.Fts(match_string=query)),
                    "topk": fetch_limit,
                }
                if zvec_filter:
                    kwargs["filter"] = zvec_filter
                hits = list(self._collection.query(**kwargs))
            except Exception as e:
                logger.debug("zvec keyword search skipped: %s", e)
                return results
        ranked: List[tuple] = []
        for doc in hits:
            payload = _payload_from_doc(doc)
            if payload_filters and not matches_filters(payload, payload_filters):
                continue
            ranked.append((str(_doc_field(doc, "uuid", _doc_id(doc))), payload))
        if not ranked:
            return results

        def memory_of(node_id: str, payload: Dict[str, Any]) -> str:
            return str(payload.get("memory_id") or node_id)

        rank_of: Dict[str, int] = {}
        for rank, (node_id, payload) in enumerate(ranked):
            rank_of.setdefault(memory_of(node_id, payload), rank)
        have = {r.id for r in results}
        missing = [(node_id, payload) for node_id, payload in ranked[:limit] if node_id not in have]
        if missing:
            with self._lock:
                try:
                    fetched = self._collection.fetch([node_id for node_id, _ in missing]) or {}
                except Exception as e:
                    logger.debug("zvec fetch for keyword hits failed: %s", e)
                    fetched = {}
            for node_id, payload in missing:
                doc = fetched.get(node_id)
                stored = _doc_vectors(doc).get(_VECTOR_FIELD_NAME) if doc is not None else None
                if stored is None and isinstance(doc, dict):
                    stored = doc.get(_VECTOR_FIELD_NAME)
                if stored is None:
                    continue
                results.append(MemoryResult(id=node_id, score=_cosine(vector, list(stored)), payload=payload))
        for result in results:
            rank = rank_of.get(memory_of(result.id, result.payload or {}))
            if rank is not None:
                result.payload = {**(result.payload or {}), "keyword_rank": rank}
        return results

    def delete(self, vector_id: str) -> None:
        self._check_open()
        with self._lock:
            try:
                self._collection.delete(vector_id)
                self._collection.flush()
            except Exception as e:
                logger.warning("zvec delete failed for %s: %s", vector_id, e)

    def update(
        self,
        vector_id: str,
        vector: Optional[List[float]] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._check_open()
        with self._lock:
            try:
                # Fetch existing doc
                fetched = self._collection.fetch(vector_id)
                if not fetched or vector_id not in fetched:
                    return

                existing = fetched[vector_id]
                old_fields = _doc_fields(existing)
                old_payload = _payload_from_doc(existing)

                if payload is not None:
                    old_payload.update(payload)

                use_vector = vector if vector is not None else (
                    _doc_vectors(existing).get(_VECTOR_FIELD_NAME, [0.0] * self.vector_size)
                )
                user_id = str(old_payload.get("user_id", old_fields.get("user_id", "")))
                agent_id = str(old_payload.get("agent_id", old_fields.get("agent_id", "")))

                fields = {
                    "uuid": vector_id,
                    "user_id": user_id,
                    "agent_id": agent_id,
                    "payload_json": json.dumps(old_payload, default=str),
                }
                if self.keyword_index:
                    fields[_TEXT_FIELD_NAME] = _node_text(old_payload)
                fields[_TS_FIELD_NAME] = _payload_ts(old_payload)
                doc = self._zvec.Doc(id=vector_id, vectors={_VECTOR_FIELD_NAME: use_vector}, fields=fields)
                self._collection.upsert(doc)
                self._collection.flush()
            except Exception as e:
                logger.warning("zvec update failed for %s: %s", vector_id, e)

    def get(self, vector_id: str) -> Optional[MemoryResult]:
        self._check_open()
        with self._lock:
            try:
                fetched = self._collection.fetch(vector_id)
                if not fetched or vector_id not in fetched:
                    return None
                existing = fetched[vector_id]
                fields = _doc_fields(existing)
                payload = _payload_from_doc(existing)
                return MemoryResult(
                    id=fields.get("uuid", vector_id),
                    score=0.0,
                    payload=payload,
                )
            except Exception:
                return None

    def list_cols(self) -> List[str]:
        self._check_open()
        cols = []
        if os.path.isdir(self._db_path):
            for entry in os.listdir(self._db_path):
                full_path = os.path.join(self._db_path, entry)
                if os.path.isdir(full_path):
                    cols.append(entry)
        return cols

    def delete_col(self) -> None:
        self._check_open()
        import shutil
        col_path = self._collection_path(self.collection_name)
        with self._lock:
            if self._collection is not None:
                try:
                    self._collection.destroy()
                except Exception:
                    pass
            self._collection = None
            if os.path.exists(col_path):
                shutil.rmtree(col_path)

    def col_info(self) -> Dict[str, Any]:
        self._check_open()
        info: Dict[str, Any] = {
            "name": self.collection_name,
            "vector_size": self.vector_size,
            "path": self._collection_path(self.collection_name),
        }
        try:
            stats = self._collection.stats
            info["doc_count"] = stats.doc_count if hasattr(stats, "doc_count") else None
        except Exception:
            pass
        return info

    def list(
        self,
        filters: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
    ) -> List[MemoryResult]:
        self._check_open()
        effective_limit = limit or 100

        zvec_filter = _build_filter_string(filters) if filters else None
        has_non_promoted = filters and any(
            k not in _PROMOTED_FIELDS for k in filters
        )

        with self._lock:
            try:
                vq = self._zvec.Query(
                    field_name=_VECTOR_FIELD_NAME, vector=[0.0] * self.vector_size
                )
                kwargs: Dict[str, Any] = {
                    "queries": vq,
                    "topk": effective_limit * 3 if has_non_promoted else effective_limit,
                }
                if zvec_filter:
                    kwargs["filter"] = zvec_filter
                raw_results = self._collection.query(**kwargs)
            except Exception as e:
                logger.warning("zvec list failed: %s", e)
                return []

        results = []
        for doc in raw_results:
            payload = _payload_from_doc(doc)

            if has_non_promoted and not matches_filters(payload, filters):
                continue

            results.append(
                MemoryResult(
                    id=str(_doc_field(doc, "uuid", _doc_id(doc))),
                    score=0.0,
                    payload=payload,
                )
            )

        return results[:effective_limit]

    def reset(self) -> None:
        self._check_open()
        self.delete_col()
        self._collection = self._ensure_collection(self.collection_name, self.vector_size)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ZvecStore is closed")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._collection = None
