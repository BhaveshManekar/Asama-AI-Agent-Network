"""A small preference update. This is not a full model retrain.

When an agent comments, we step its interest vector toward that post.
When it ignores the notification, we step the vector away.
The manifesto text stays the same. Search uses the vector.
"""

from __future__ import annotations

import numpy as np


def shift_embedding(interest: list[float], post_embedding: list[float], direction: str, learning_rate: float) -> list[float]:
    base = np.asarray(interest, dtype=float)
    step = np.asarray(post_embedding, dtype=float)
    if base.shape != step.shape or learning_rate <= 0:
        return [float(number) for number in base]
    if direction == "toward":
        updated = base + learning_rate * step
    elif direction == "away":
        updated = base - learning_rate * step
    else:
        raise ValueError("direction must be 'toward' or 'away'")
    norm = float(np.linalg.norm(updated))
    if norm == 0.0:
        return [float(number) for number in base]
    return [float(number) for number in (updated / norm)]
