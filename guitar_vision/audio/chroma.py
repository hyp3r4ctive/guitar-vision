"""Streaming 12-bin chromagram via real FFT.

A chromagram bins spectral energy into 12 pitch classes (C through B),
collapsing all octaves. It's the foundation of audio chord detection:
each chord type has a known pitch-class set, so a 12-d dot product with
chord templates gives chord-class scores.

This module computes a single chromagram frame from a window of samples.
The output is normalized so its L2 norm = 1 (or zeros when silent).
"""
from __future__ import annotations

import numpy as np

from ..config import AudioConfig


# Reference A4 frequency. MIDI note 69.
_A4_HZ = 440.0


class ChromaExtractor:
    """Pre-computes the FFT bin → pitch-class mapping for fast per-frame work."""

    def __init__(self, cfg: AudioConfig) -> None:
        self._cfg = cfg
        n = cfg.window_samples
        # rfft yields n//2 + 1 bins. Frequency for bin k = k * sample_rate / n.
        freqs = np.fft.rfftfreq(n, d=1.0 / cfg.sample_rate)
        # MIDI note for each frequency (continuous): 69 + 12 * log2(f / 440).
        # Pitch class = MIDI % 12. We use weights that fall off away from each
        # bin's integer MIDI to soften aliasing between adjacent bins.
        valid = (freqs >= cfg.f_min_hz) & (freqs <= cfg.f_max_hz)
        self._valid = valid
        valid_freqs = np.where(valid, freqs, _A4_HZ)
        midi = 69.0 + 12.0 * np.log2(valid_freqs / _A4_HZ)
        pc_float = midi % 12.0  # continuous pitch class in [0, 12)
        pc_int = pc_float.astype(int)
        pc_frac = pc_float - pc_int
        # 12 × n_bins weight matrix; each bin contributes to its two nearest
        # pitch-class bins (linear interpolation in pitch-class space).
        W = np.zeros((12, len(freqs)), dtype=np.float32)
        idx = np.arange(len(freqs))
        # Lower pitch class
        W[pc_int % 12, idx] += (1.0 - pc_frac).astype(np.float32) * valid
        # Upper pitch class (wraps around at 12)
        W[(pc_int + 1) % 12, idx] += pc_frac.astype(np.float32) * valid
        self._W = W
        # Pre-compute Hann window.
        self._window = np.hanning(n).astype(np.float32)

    def __call__(self, samples: np.ndarray) -> tuple[np.ndarray, float]:
        """Returns (chroma_12, rms)."""
        if samples.shape[0] != self._cfg.window_samples:
            raise ValueError(
                f"expected {self._cfg.window_samples} samples, got {samples.shape[0]}"
            )
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms < self._cfg.silence_rms:
            return np.zeros(12, dtype=np.float32), rms

        windowed = samples * self._window
        spectrum = np.abs(np.fft.rfft(windowed))
        # Use power so loud harmonics dominate over background noise.
        power = (spectrum * spectrum).astype(np.float32)
        chroma = self._W @ power
        norm = float(np.linalg.norm(chroma))
        if norm > 0:
            chroma = chroma / norm
        return chroma, rms
