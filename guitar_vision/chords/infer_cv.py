from __future__ import annotations

import numpy as np

from ..vision.fingers import FingerContact
from .candidate import ChordCandidate
from .shapes import ALL_SHAPES, ChordShape


# Scoring weights — calibrated on a small synthetic test set in
# tests/test_chord_infer.py; tune as live data accumulates.
_W_MATCH = 1.0       # reward for a pressed finger landing in a chord cell
_W_EXTRA = 0.6       # penalty per pressed finger that doesn't match any cell
_W_MISSING = 0.4     # penalty per required cell with no finger on it
_FRET_TOLERANCE = 0  # set >0 to forgive off-by-one fret errors


def infer_chord(
    contacts: list[FingerContact],
    capo_fret: int = 0,
    press_threshold: float = 0.5,
    top_k: int = 5,
) -> list[ChordCandidate]:
    """Match the detected fingertip set against every known shape.

    contacts    : fingertip → (string, fret) mapping from vision.fingers.map_fingers.
    capo_fret   : if non-zero, subtract this offset from observed frets so that
                  open-position shapes still match when a capo is on. The chord
                  *name* returned is the fingered name; capo_math separately
                  computes the sounding name.
    """
    pressed: list[tuple[int, int, float]] = []  # (string, fret_relative_to_capo, confidence)
    for c in contacts:
        if not c.on_fretboard or c.press_confidence < press_threshold:
            continue
        relative_fret = c.fret - capo_fret
        if relative_fret <= 0:
            # Behind the capo (or open) — treat as no contribution to a pressed shape.
            continue
        pressed.append((c.string, relative_fret, c.press_confidence))

    raw_scores: list[tuple[ChordShape, float]] = []
    for shape in ALL_SHAPES:
        raw_scores.append((shape, _score_shape(shape, pressed)))

    raw_scores.sort(key=lambda kv: kv[1], reverse=True)
    top = raw_scores[:top_k]

    # Softmax across the top-k for a clean confidence number.
    scores = np.array([s for _, s in top], dtype=np.float32)
    probs = _softmax(scores, temperature=0.5)
    return [
        ChordCandidate(
            name=shape.name,
            shape=shape,
            score=float(s),
            confidence=float(p),
            source="cv",
        )
        for (shape, s), p in zip(top, probs)
    ]


def _score_shape(shape: ChordShape, pressed: list[tuple[int, int, float]]) -> float:
    required = {(s, f) for s, f in shape.pressed_cells}
    matched_required: set[tuple[int, int]] = set()
    extras = 0.0

    for s, f, conf in pressed:
        # Forgive off-by-one fret errors when tolerance > 0.
        hit = None
        for rs, rf in required:
            if rs == s and abs(rf - f) <= _FRET_TOLERANCE:
                hit = (rs, rf)
                break
        if hit is not None:
            matched_required.add(hit)
        else:
            extras += conf

    matched_count = sum(
        max((conf for s, f, conf in pressed if (s, f) == cell), default=0.0)
        for cell in matched_required
    )
    missing = len(required) - len(matched_required)

    return (
        _W_MATCH * matched_count
        - _W_EXTRA * extras
        - _W_MISSING * missing
    )


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if x.size == 0:
        return x
    scaled = x / max(1e-6, temperature)
    scaled = scaled - scaled.max()
    e = np.exp(scaled)
    return e / e.sum()
