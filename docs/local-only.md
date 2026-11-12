# Dhee 8: local only

```bash
pip install dhee
```
```python
from dhee import Dhee
d = Dhee()                       # no key, no config, no LLM
d.remember("We decided to price Pro at 49 dollars")
d.recall("what did I decide about pricing last week")
```

One stack: **EmbeddingGemma 2** (ONNX, 768 dims, downloaded once, ~300 MB) for meaning and
**zvec** for storage, HNSW, BM25 and fusion. Nothing leaves the machine.

## What was removed

Hosted and optional providers: OpenAI, Gemini, NVIDIA, Ollama, Anthropic, the Dhee-hosted
model, sqlite-vec, and the NVIDIA/Qwen/OpenRouter rerankers. Passing one of those names to
`Dhee(provider=...)` raises `RemovedProviderError` with the fix. Extras `[openai]`, `[gemini]`,
`[ollama]`, `[nvidia]`, `[sqlite_vec]` are gone; `[gemma]` and `[zvec]` stay as empty aliases.
`provider="mock"` (hash vectors) stays for tests.

## What zvec does now

| Before (7.6) | Now |
|---|---|
| Vector query, then a separate BM25 query, result boost `1 + 0.1/(rank+1)` | One zvec hybrid query with `RrfReRanker` (or `WeightedReRanker` via `DHEE_FUSION=weighted`); `DHEE_FUSION=none` restores the old boost |
| Nothing called `optimize()` | Called every 200 writes (`DHEE_OPTIMIZE_EVERY`) before a read |
| zvec default HNSW (m=50, ef_construction=500, ef=300) | m=24, ef_construction=200, ef=100 (`DHEE_HNSW_*`) |
| Date and tag filters in Python | `created_ts` INT64 field with a range index, filtered inside zvec |

`MemoryResult.score` stays the true cosine. Fusion adds `payload["fusion_score"]` (0..1).
Existing collections are rebuilt once on open to add `created_ts`.

## Query parsing without an LLM

`dhee.query_parse.parse_query` turns "what did I decide about pricing last week" into the text
`pricing` and a `created_ts` range. It understands today, yesterday, last/this week, month, year,
"N days/weeks/months ago", "in the last N days", "in March [2026]", "last Friday", `YYYY-MM-DD`.
`Dhee.recall(..., parse=True)` uses it, and repeats the search without the date range if the range
finds nothing. Entity and tag dictionaries are not in this PR (see follow-ups).

## What each LLM step became

| Step | Dhee 8, no LLM |
|---|---|
| Echo (paraphrases, questions) | Shallow echo: rule-based keywords only, `echo_depth="shallow"` |
| Categories | No semantic categories. Every memory gets `context` (confidence 0.3). Not replaced yet: embedding-nearest seed categories are a follow-up |
| `infer=True` fact extraction | Split into sentences by rule; questions and fragments under 3 words skipped. Before this PR it stored nothing without an LLM |
| Scene summaries, narrative rollups | Extractive only; no hosted rollup model |
| Profile extraction, graph extraction | Off (`use_llm_extraction=False`) |
| Conflict resolution, fusion of similar memories, distillation, skill mining, cognition | No-ops. Not replaced |
| Reranking | zvec fusion only. No reranker model |

## Upgrading from 7.x

- Stores with other vector sizes (for example 2048 from NVIDIA) are left alone; a new
  `dhee_memories_gemma_768` collection is used beside them. Re-embed with
  `dhee memory-quality reindex-vectors --apply`.
- Python 3.11+ is required (zvec).
- Dependants that import `dhee.llms.{openai,gemini,nvidia,ollama}`, `dhee.embeddings.*` hosted
  modules or `dhee.vector_stores.sqlite_vec` will fail to import.
