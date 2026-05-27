from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .shapes import ChordShape


Source = Literal["cv", "audio", "fused"]


@dataclass
class ChordCandidate:
    """One scored chord hypothesis.

    Produced by both CV and audio pipelines, then re-emitted by fusion. The
    `source` field tells consumers which pipeline this came from.

    `shape` is only meaningful for CV candidates (which know the actual
    fingering). Audio candidates leave it None.
    """

    name: str
    score: float          # raw matcher score; semantics differ per source
    confidence: float     # softmax-normalized, in [0, 1]
    source: Source
    shape: ChordShape | None = None
