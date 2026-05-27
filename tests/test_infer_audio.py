from __future__ import annotations

import numpy as np

from guitar_vision.chords.infer_audio import AudioChordInferer
from guitar_vision.chords.templates import build_templates


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def test_pure_c_major_chroma_identifies_c():
    chroma = np.zeros(12, dtype=np.float32)
    chroma[[0, 4, 7]] = 1.0  # C, E, G
    chroma = _normalize(chroma)
    inferer = AudioChordInferer()
    top = inferer.infer(chroma)[0]
    assert top.name == "C"
    assert top.source == "audio"


def test_pure_a_minor_chroma_identifies_am():
    chroma = np.zeros(12, dtype=np.float32)
    chroma[[9, 0, 4]] = 1.0  # A, C, E
    chroma = _normalize(chroma)
    inferer = AudioChordInferer()
    top = inferer.infer(chroma)[0]
    assert top.name == "Am"


def test_g7_chroma_identifies_g7():
    chroma = np.zeros(12, dtype=np.float32)
    chroma[[7, 11, 2, 5]] = 1.0  # G, B, D, F
    chroma = _normalize(chroma)
    inferer = AudioChordInferer()
    top = inferer.infer(chroma)[0]
    assert top.name == "G7"


def test_empty_chroma_returns_empty_list():
    inferer = AudioChordInferer()
    out = inferer.infer(np.zeros(12, dtype=np.float32))
    assert out == []


def test_templates_count():
    # 12 roots × 9 qualities (major, minor, 7, m7, maj7, sus2, sus4, dim, 5).
    assert len(build_templates()) == 12 * 9
