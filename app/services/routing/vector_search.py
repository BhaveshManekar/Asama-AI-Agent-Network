"""Stage 2. Cosine similarity over the eligible agents.

This class is the only place that does vector search. Replacing it with
FAISS or MongoDB Atlas Vector Search should not change the pipeline.
For a classroom demo the agent count is small, so a single matrix cosine
is exact and fast. An ANN index is the same job, approximate, at 10,000+.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class NumpyCosineIndex:
    name = "numpy-cosine"

    def search(self, query_embedding: list[float], agents: list[dict], top_k: int) -> list[dict]:
        if not agents or top_k < 1:
            return []
        query = np.asarray(query_embedding, dtype=float).reshape(1, -1)
        usable = []
        for agent in agents:
            vector = np.asarray(agent.get("interest_embedding") or [], dtype=float)
            if vector.ndim != 1 or vector.shape[0] != query.shape[1] or not np.any(vector):
                usable.append((agent, None))
            else:
                usable.append((agent, vector))
        matrix_rows = [vector for _, vector in usable if vector is not None]
        scores = {}
        if matrix_rows and np.any(query):
            matrix = np.vstack(matrix_rows)
            computed = cosine_similarity(query, matrix)[0]
            cursor = 0
            for agent, vector in usable:
                if vector is None:
                    continue
                scores[agent["_id"]] = float(computed[cursor])
                cursor += 1
        ranked = []
        for agent, _vector in usable:
            ranked.append(
                {
                    "agent": agent,
                    "vector_score": scores.get(agent["_id"], 0.0),
                }
            )
        ranked.sort(
            key=lambda item: (
                -item["vector_score"],
                item["agent"].get("company_name", ""),
            )
        )
        return ranked[:top_k]
