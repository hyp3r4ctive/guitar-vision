"""Pitch-class chord templates for audio chord identification.

Each template is a 12-d binary vector indicating which pitch classes are
required by that chord. The audio chord matcher dot-products the
chromagram against every template; the highest scores are the most likely
chords being heard.

Pitch class indexing: C=0, C#=1, D=2, D#=3, E=4, F=5, F#=6, G=7, G#=8,
A=9, A#=10, B=11.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


# Chord intervals relative to the root, in semitones. Order doesn't matter.
_QUALITIES: dict[str, tuple[int, ...]] = {
    "":      (0, 4, 7),       # major triad — empty suffix (e.g., "C")
    "m":     (0, 3, 7),       # minor triad
    "7":     (0, 4, 7, 10),   # dominant 7
    "m7":    (0, 3, 7, 10),   # minor 7
    "maj7":  (0, 4, 7, 11),   # major 7
    "sus2":  (0, 2, 7),
    "sus4":  (0, 5, 7),
    "dim":   (0, 3, 6),
    "5":     (0, 7),          # power chord (root + 5th)
}


@dataclass(frozen=True)
class ChordTemplate:
    name: str
    root_pc: int             # 0..11
    quality: str             # key from _QUALITIES
    vector: np.ndarray       # (12,) float32; L2-normalized


def build_templates() -> list[ChordTemplate]:
    templates: list[ChordTemplate] = []
    for root_pc, root_name in enumerate(PITCH_NAMES):
        for quality, intervals in _QUALITIES.items():
            v = np.zeros(12, dtype=np.float32)
            for interval in intervals:
                v[(root_pc + interval) % 12] = 1.0
            norm = float(np.linalg.norm(v))
            if norm > 0:
                v = v / norm
            templates.append(
                ChordTemplate(
                    name=f"{root_name}{quality}",
                    root_pc=root_pc,
                    quality=quality,
                    vector=v,
                )
            )
    return templates


def template_matrix(templates: list[ChordTemplate]) -> np.ndarray:
    """Stack templates into an (N, 12) float32 matrix for fast batch scoring."""
    return np.stack([t.vector for t in templates], axis=0)
