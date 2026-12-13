"""Stage 2 embeddings.

A sentence embedding is a list of numbers that stands for the meaning of a
text. Similar business interests land close together. all-MiniLM-L6-v2 runs
on this computer and produces 384 numbers. That is not OpenAI's 1536-number
vector, and the README says so.
"""

from __future__ import annotations

import os
import threading

from app.errors import ModelError

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class SentenceTransformerEmbedder:
    def __init__(self, settings):
        self.name = settings.embedding_model
        self._model = None
        self._lock = threading.Lock()
        self.error = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def embed(self, text: str) -> list[float]:
        model = self._load()
        vector = model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [float(number) for number in vector]

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.name, device="cpu")
                except Exception as exc:
                    self.error = str(exc)
                    raise ModelError(
                        "The local embedding model is not available yet. "
                        "From the project folder run: python -m scripts.download_models"
                    ) from exc
        return self._model
