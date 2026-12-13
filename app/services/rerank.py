"""Stage 3 reranker.

Cosine similarity compares two vectors that were built separately. A
cross-encoder reads the post and the agent manifesto together and gives one
relevance logit. The logit is not a probability. sigmoid() squashes it into
0..1 so it can be compared with the 0.75 threshold.
"""

from __future__ import annotations

import math
import os
import threading

from app.errors import ModelError

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def sigmoid(logit: float) -> float:
    # A stable sigmoid. Large logits must not overflow math.exp.
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponent = math.exp(logit)
    return exponent / (1.0 + exponent)


class CrossEncoderReranker:
    def __init__(self, settings):
        self.name = settings.reranker_model
        self._model = None
        self._lock = threading.Lock()
        self.error = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def score_pairs(self, query: str, documents: list[str]) -> list[dict]:
        if not documents:
            return []
        model = self._load()
        raw_scores = model.predict(
            [(query, document) for document in documents],
            show_progress_bar=False,
        )
        scored = []
        for raw in raw_scores:
            logit = float(raw)
            scored.append({"raw": logit, "normalized": sigmoid(logit)})
        return scored

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.name, device="cpu")
                except Exception as exc:
                    self.error = str(exc)
                    raise ModelError(
                        "The local cross-encoder is not available yet. "
                        "From the project folder run: python -m scripts.download_models"
                    ) from exc
        return self._model
