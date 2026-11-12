"""Reranking in Dhee 8 is zvec's own fusion (RRF or weighted) inside the store query.

There is no separate reranker model. ``create_reranker`` is kept so old imports
resolve; it always returns None.
"""

from typing import Any, Dict, Optional


def create_reranker(config: Optional[Dict[str, Any]] = None):
    return None
