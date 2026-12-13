"""Turn Mongo documents into JSON the API and logs can show.

Embeddings stay in the database. A 384-number list is not useful on screen,
and we do not want every response to carry it.
"""

from __future__ import annotations

from datetime import datetime

VECTOR_FIELDS = {"interest_embedding", "embedding"}


def to_public(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        public = {}
        for key, item in value.items():
            if key in VECTOR_FIELDS:
                public["embedding_dimensions"] = len(item) if isinstance(item, list) else None
                continue
            public[key] = to_public(item)
        return public
    if isinstance(value, list):
        return [to_public(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    return value
