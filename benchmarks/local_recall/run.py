"""Recall benchmark for local Dhee: EmbeddingGemma 2 + zvec, no network, no key.

    python -m benchmarks.local_recall.run --label old --distractors 600

Stores the gold memories plus N generic distractors through the public Dhee
API, asks every gold question with Dhee.recall(), and reports recall@1,
recall@3, recall@5 and MRR per question kind (sem / lex / mix) and overall.
The run is deterministic apart from model arithmetic. Use the same corpus and
seed to compare two settings.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any, Dict, List

from benchmarks.local_recall.corpus import GOLD, distractors


def build(dhee_kwargs: Dict[str, Any], n_distractors: int, seed: int, data_dir: str):
    from dhee import Dhee

    mem = Dhee(data_dir=data_dir, user_id="bench", **dhee_kwargs)
    texts = [m for m, _ in GOLD] + distractors(n_distractors, seed)
    random.Random(seed).shuffle(texts)
    t0 = time.time()
    for text in texts:
        mem.remember(text)
    return mem, time.time() - t0


def evaluate(mem, limit: int = 10) -> Dict[str, Any]:
    ranks: Dict[str, List[int]] = defaultdict(list)
    latencies: List[float] = []
    misses: List[Dict[str, Any]] = []
    for memory, queries in GOLD:
        for query, kind in queries:
            t = time.time()
            hits = mem.recall(query, limit=limit)
            latencies.append(time.time() - t)
            rank = next((i + 1 for i, h in enumerate(hits) if h["memory"] == memory), 0)
            ranks[kind].append(rank)
            ranks["all"].append(rank)
            if rank != 1:
                misses.append({"q": query, "kind": kind, "rank": rank})

    def stats(values: List[int]) -> Dict[str, float]:
        n = len(values)
        return {
            "n": n,
            "r@1": round(sum(1 for r in values if r == 1) / n, 3),
            "r@3": round(sum(1 for r in values if 0 < r <= 3) / n, 3),
            "r@5": round(sum(1 for r in values if 0 < r <= 5) / n, 3),
            "mrr": round(sum(1 / r for r in values if r) / n, 3),
        }

    latencies.sort()
    return {
        "by_kind": {k: stats(v) for k, v in sorted(ranks.items())},
        "latency_ms_p50": round(latencies[len(latencies) // 2] * 1000, 1),
        "latency_ms_p95": round(latencies[int(len(latencies) * 0.95) - 1] * 1000, 1),
        "misses": misses,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--distractors", type=int, default=600)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--provider", default=None, help="passed to Dhee(provider=...) when set")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    kwargs: Dict[str, Any] = {}
    if args.provider:
        kwargs["provider"] = args.provider
    data_dir = tempfile.mkdtemp(prefix="dhee-bench-")
    try:
        mem, build_s = build(kwargs, args.distractors, args.seed, data_dir)
        result = evaluate(mem)
        result.update(
            label=args.label,
            distractors=args.distractors,
            memories=len(GOLD) + args.distractors,
            questions=sum(len(q) for _, q in GOLD),
            build_seconds=round(build_s, 1),
        )
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)
    print(json.dumps(result, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
