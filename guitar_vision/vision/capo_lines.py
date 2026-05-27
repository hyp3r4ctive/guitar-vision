"""Classical capo detection by direct fretboard sampling.

The fretboard mapping is non-linear (frets follow the 2^(-1/12) ratio), so
we cannot use a single cv2.warpPerspective to flatten it. Instead, we
sample the gray frame at canonical (fret, string) positions directly via
the geometry's `canonical_to_image`, then look for a fret slot whose
brightness is:

  - anomalous compared to the median across all frets (capo is darker than
    wood, or chrome-bright), AND
  - uniform across the strings (the capo covers all six strings with the
    same material).

A sliding-window majority vote across frames smooths the per-frame
decision so a hand briefly occluding the capo doesn't drop the lock.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class CapoTracker:
    def __init__(self, history: int = 15, min_votes: int = 8) -> None:
        self._history: deque[int] = deque(maxlen=history)
        self._min_votes = min_votes

    def update(self, frame_bgr: np.ndarray, fretboard) -> int | None:
        """Update with a new frame; returns the smoothed capo fret (0 = none)."""
        if fretboard is None:
            return self._smoothed()
        fret_guess = _detect_capo(frame_bgr, fretboard)
        self._history.append(fret_guess if fret_guess is not None else 0)
        return self._smoothed()

    def _smoothed(self) -> int | None:
        if not self._history:
            return None
        values, counts = np.unique(np.array(self._history), return_counts=True)
        idx = int(np.argmax(counts))
        if counts[idx] < self._min_votes:
            return None
        return int(values[idx])


def _detect_capo(frame_bgr: np.ndarray, fretboard) -> int | None:
    """Sample each fret slot's brightness and return the most anomalous one."""
    num_frets = int(fretboard.num_frets)
    num_strings = int(fretboard.num_strings)
    if num_frets < 4:
        return None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Per fret-slot k (1..num_frets): sample on a canonical strip at
    # (k - 0.5, string=0..num_strings-1).
    num_samples_perp = 12
    string_samples = np.linspace(0.0, num_strings - 1, num_samples_perp).astype(np.float32)

    means = np.zeros(num_frets, dtype=np.float32)
    stds = np.zeros(num_frets, dtype=np.float32)
    valid_mask = np.zeros(num_frets, dtype=bool)

    for k in range(1, num_frets + 1):
        fret_center = max(0.0, k - 0.5)
        canonical = np.column_stack([
            np.full(num_samples_perp, fret_center, dtype=np.float32),
            string_samples,
        ])
        pts = fretboard.canonical_to_image(canonical)
        xs = pts[:, 0].astype(int)
        ys = pts[:, 1].astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if ok.sum() < 4:
            continue
        values = gray[ys[ok], xs[ok]].astype(np.float32)
        means[k - 1] = float(values.mean())
        stds[k - 1] = float(values.std())
        valid_mask[k - 1] = True

    if valid_mask.sum() < 4:
        return None

    valid_means = means[valid_mask]
    valid_stds = stds[valid_mask]
    bg_mean = float(np.median(valid_means))
    bg_std = float(np.median(valid_stds)) + 1e-3

    brightness_anomaly = np.abs(means - bg_mean) / (bg_mean + 1e-3)
    uniformity_bonus = bg_std / (stds + 1e-3)
    score = brightness_anomaly * uniformity_bonus
    score[~valid_mask] = -np.inf

    best = int(np.argmax(score))
    if brightness_anomaly[best] < 0.2:
        return 0
    return best + 1
