"""Audio chord inference from a chromagram.

Dot-products the L2-normalized chroma vector against all chord templates
(one matmul over the (N_templates, 12) matrix), then softmax-normalizes
the top-k for a confidence number.
"""
from __future__ import annotations

import numpy as np

from .candidate import ChordCandidate
from .templates import ChordTemplate, build_templates, template_matrix


class AudioChordInferer:
    def __init__(self) -> None:
        self._templates: list[ChordTemplate] = build_templates()
        self._matrix: np.ndarray = template_matrix(self._templates)  # (N, 12)

    def infer(self, chroma: np.ndarray, top_k: int = 5) -> list[ChordCandidate]:
        if chroma.shape != (12,):
            raise ValueError(f"chroma must be (12,), got {chroma.shape}")
        if not np.any(chroma):
            return []
        # Score = cosine similarity (both inputs already L2-normalized).
        scores = self._matrix @ chroma  # (N,)
        top_idx = np.argsort(scores)[::-1][:top_k]
        probs = _softmax(scores[top_idx], temperature=0.08)
        return [
            ChordCandidate(
                name=self._templates[int(i)].name,
                score=float(scores[int(i)]),
                confidence=float(p),
                source="audio",
                shape=None,
            )
            for i, p in zip(top_idx, probs)
        ]


def _softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    if x.size == 0:
        return x
    scaled = x / max(1e-6, temperature)
    scaled = scaled - scaled.max()
    e = np.exp(scaled)
    return e / e.sum()
