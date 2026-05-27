from __future__ import annotations

import numpy as np

from guitar_vision.audio.chroma import ChromaExtractor
from guitar_vision.config import AudioConfig


def _tone(freq: float, n_samples: int, sample_rate: int) -> np.ndarray:
    t = np.arange(n_samples) / sample_rate
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_silence_returns_zero_chroma():
    cfg = AudioConfig()
    chroma_fn = ChromaExtractor(cfg)
    silence = np.zeros(cfg.window_samples, dtype=np.float32)
    chroma, rms = chroma_fn(silence)
    assert rms == 0.0
    assert chroma.sum() == 0.0


def test_a4_lights_up_a_pitch_class():
    cfg = AudioConfig()
    chroma_fn = ChromaExtractor(cfg)
    samples = _tone(440.0, cfg.window_samples, cfg.sample_rate) * 0.3
    chroma, rms = chroma_fn(samples)
    assert rms > 0.01
    # A = pitch class 9. The strongest bin should be at index 9.
    assert int(np.argmax(chroma)) == 9
    # And A should hold the vast majority of the energy.
    assert chroma[9] > 0.8


def test_c_major_triad_lights_up_c_e_g():
    cfg = AudioConfig()
    chroma_fn = ChromaExtractor(cfg)
    # C4 ≈ 261.63 Hz, E4 ≈ 329.63, G4 ≈ 392.00
    samples = (
        _tone(261.63, cfg.window_samples, cfg.sample_rate)
        + _tone(329.63, cfg.window_samples, cfg.sample_rate)
        + _tone(392.0, cfg.window_samples, cfg.sample_rate)
    ) * 0.2
    chroma, _ = chroma_fn(samples)
    # Top three pitch classes should be C(0), E(4), G(7).
    top3 = set(np.argsort(chroma)[-3:].tolist())
    assert top3 == {0, 4, 7}


def test_l2_normalized_output():
    cfg = AudioConfig()
    chroma_fn = ChromaExtractor(cfg)
    samples = _tone(330.0, cfg.window_samples, cfg.sample_rate) * 0.4
    chroma, _ = chroma_fn(samples)
    assert abs(float(np.linalg.norm(chroma)) - 1.0) < 1e-4
