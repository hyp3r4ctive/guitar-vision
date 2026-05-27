"""Geometric guitar fretboard model.

A guitar's fret positions follow the equal-temperament rule: the distance
from the nut to fret N is `scale_length * (1 - 2^(-N/12))`. Consecutive
fret spacings shrink by a factor of `2^(-1/12) ≈ 0.9439`. We can recover
the *absolute* fret index of every visible fret line just by detecting a
few consecutive frets and verifying their spacings against this ratio.

This module provides:

- `GuitarGeometry`: a 6-string fretboard model expressed in pixel coords
  with non-linear fret-index math, used as a drop-in replacement for the
  linear-homography `Fretboard` in downstream consumers (fingers.py,
  capo_lines.py, pipeline.py — all of which only call
  `image_to_canonical`, `canonical_to_image`, and `fret_string_for_pixel`).

- `fit_geometry`: given detected string segments and detected fret line
  positions, fits a `GuitarGeometry` if the fret spacings are consistent
  with the equal-temperament rule. Returns None when the detections are
  too sparse or inconsistent for a confident fit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# Ratio of two consecutive fret spacings on an equal-temperament guitar.
# spacing(n+1) / spacing(n) = 2^(-1/12) ≈ 0.9439
_FRET_RATIO = 2.0 ** (-1.0 / 12.0)


@dataclass(frozen=True)
class GuitarGeometry:
    """Geometric fretboard model in image-pixel coordinates.

    nut_pos          : (x, y) of the nut center (midline between low E and high e).
    direction        : Unit vector along the strings, pointing from nut → body.
    scale_length     : Pixel distance from the nut to the saddle (bridge).
                       Many of those pixels are off-screen (covered by the
                       guitar body), but the value lets us compute the
                       *absolute* position of any fret via the equal-
                       temperament rule.
    bass_perp        : Signed perpendicular offset of the low-E string from
                       the nut center, in pixels.
    treble_perp      : Signed perpendicular offset of the high-e string from
                       the nut center, in pixels.
    visible_max_fret : Highest fret index with direct visual evidence (max of
                       the detected fret indices in the geometric fit). Used
                       by the renderer to clip the on-screen outline so it
                       doesn't extend past the body where there are no frets.
    """

    nut_pos: tuple[float, float]
    direction: tuple[float, float]
    scale_length: float
    bass_perp: float
    treble_perp: float
    num_frets: int = 22
    num_strings: int = 6
    visible_max_fret: int = 22

    # ------------------------------------------------------------------ #
    # Coordinate transforms — same surface as the legacy Fretboard class.
    # ------------------------------------------------------------------ #
    def image_to_canonical(self, points_xy: np.ndarray) -> np.ndarray:
        """Map image pixels → (fret_float, string_float).

        `fret_float` is the continuous fret index, so `int(ceil(...))` of
        a positive value gives the fret number the player is pressing.
        Behind the nut yields 0.
        `string_float` is linear in [0, num_strings - 1] from low E (0) to
        high e (num_strings - 1).
        """
        pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
        rel = pts - np.array(self.nut_pos, dtype=np.float32)
        dx, dy = self.direction
        nx, ny = -dy, dx
        d_along = rel[:, 0] * dx + rel[:, 1] * dy
        d_perp = rel[:, 0] * nx + rel[:, 1] * ny

        # Geometric inversion: 1 - d_along/L = 2^(-n/12) → n = -12 * log2(...)
        L = max(self.scale_length, 1e-3)
        ratio = 1.0 - d_along / L
        ratio = np.clip(ratio, 1e-6, 10.0)
        fret_float = -12.0 * np.log2(ratio)
        # Behind the nut (d_along < 0) → fret 0.
        fret_float = np.where(d_along < 0, 0.0, fret_float)

        # Strings are linearly spaced between bass_perp and treble_perp.
        span = self.treble_perp - self.bass_perp
        if abs(span) < 1e-6:
            string_float = np.zeros_like(d_perp)
        else:
            t = (d_perp - self.bass_perp) / span
            string_float = t * (self.num_strings - 1)

        return np.stack([fret_float, string_float], axis=-1).astype(np.float32)

    def canonical_to_image(self, canonical_xy: np.ndarray) -> np.ndarray:
        """Map (fret_float, string_float) → image pixels."""
        pts = np.asarray(canonical_xy, dtype=np.float32).reshape(-1, 2)
        fret_float = pts[:, 0]
        string_float = pts[:, 1]

        d_along = self.scale_length * (1.0 - np.power(2.0, -fret_float / 12.0))
        span = self.treble_perp - self.bass_perp
        t = string_float / max(self.num_strings - 1, 1)
        d_perp = self.bass_perp + t * span

        dx, dy = self.direction
        nx, ny = -dy, dx
        x = self.nut_pos[0] + d_along * dx + d_perp * nx
        y = self.nut_pos[1] + d_along * dy + d_perp * ny
        return np.stack([x, y], axis=-1).astype(np.float32)

    def fret_string_for_pixel(self, x: float, y: float) -> tuple[int, int]:
        canonical = self.image_to_canonical(np.array([[x, y]], dtype=np.float32))[0]
        fx, sy = float(canonical[0]), float(canonical[1])
        fret = max(0, int(np.ceil(fx))) if fx > 0 else 0
        string = int(np.clip(round(sy), 0, self.num_strings - 1))
        return fret, string


# ---------------------------------------------------------------------- #
# Fitting the geometry from detected line projections
# ---------------------------------------------------------------------- #

def fit_geometry(
    detected_fret_positions: list[float],
    bass_perp: float,
    treble_perp: float,
    string_angle: float,
    num_frets: int,
    num_strings: int,
    nut_hint: float | None = None,
    nut_tolerance_px: float = 80.0,
    expected_scale_length: float | None = None,
) -> GuitarGeometry | None:
    """Fit a GuitarGeometry from detected fret line projections.

    Verifies the equal-temperament spacing ratio, then tries each candidate
    starting fret index and picks the one whose fitted scale length is most
    consistent with the optional `expected_scale_length` (typically derived
    from the string spread — scale_length ≈ 16 × string_spread on a typical
    guitar). Without that constraint, multiple (starting_fret, scale_length)
    combinations can fit the same spacings.

    Returns None when the fit is unreliable.
    """
    if len(detected_fret_positions) < 3:
        return None

    positions = np.array(sorted(detected_fret_positions), dtype=np.float64)
    spacings = np.diff(positions)
    if np.any(spacings <= 0):
        return None
    ratios = spacings[1:] / spacings[:-1]
    if np.any(np.abs(ratios - _FRET_RATIO) > 0.03):
        return None

    best_n0 = None
    best_cost = float("inf")
    best_L = 0.0
    best_nut_proj = 0.0
    for n0 in range(1, 18):
        n_indices = np.arange(len(positions)) + n0
        e = 1.0 - np.power(2.0, -n_indices / 12.0)
        A = np.column_stack([e, np.ones_like(e)])
        sol, *_ = np.linalg.lstsq(A, positions, rcond=None)
        L_fit, nut_fit = float(sol[0]), float(sol[1])
        if L_fit < 100.0 or L_fit > 8000.0:
            continue
        if nut_fit > positions[0] - 2.0:
            continue
        if nut_hint is not None and abs(nut_fit - nut_hint) > nut_tolerance_px:
            continue
        position_residual = float(np.sum((positions - A @ sol) ** 2))
        nut_penalty = 0.0
        if nut_hint is not None:
            nut_penalty = ((nut_fit - nut_hint) ** 2) * 0.1
        scale_multiplier = 1.0
        if expected_scale_length is not None and expected_scale_length > 0:
            rel_dev = abs(L_fit - expected_scale_length) / expected_scale_length
            if rel_dev > 0.5:
                continue  # outright reject scale length more than 50% off
            scale_multiplier = 1.0 + 6.0 * rel_dev * rel_dev
        cost = (position_residual + nut_penalty) * scale_multiplier
        if cost < best_cost:
            best_cost = cost
            best_n0 = n0
            best_L = L_fit
            best_nut_proj = nut_fit

    if best_n0 is None:
        return None
    visible_max_fret = best_n0 + len(positions) - 1

    # Build the geometry. Anchor the nut center at (best_nut_proj along the
    # string direction, mid_perp perpendicular to it).
    dx = math.cos(string_angle)
    dy = math.sin(string_angle)
    nx, ny = -dy, dx
    mid_perp = (bass_perp + treble_perp) / 2.0
    nut_x = best_nut_proj * dx + mid_perp * nx
    nut_y = best_nut_proj * dy + mid_perp * ny

    return GuitarGeometry(
        nut_pos=(float(nut_x), float(nut_y)),
        direction=(float(dx), float(dy)),
        scale_length=float(best_L),
        bass_perp=float(bass_perp - mid_perp),
        treble_perp=float(treble_perp - mid_perp),
        num_frets=num_frets,
        num_strings=num_strings,
        visible_max_fret=int(min(num_frets, visible_max_fret)),
    )


def fallback_geometry_from_extents(
    extent_min: float,
    extent_max: float,
    bass_perp: float,
    treble_perp: float,
    string_angle: float,
    num_frets: int,
    num_strings: int,
) -> GuitarGeometry | None:
    """Construct a `GuitarGeometry` when fret-line fitting fails.

    Assumes the detected string extent spans from the nut to roughly the
    body-side end of the fretboard, and the body-side end is at the
    configured `num_frets` position. Less accurate than `fit_geometry` but
    keeps the app running when fret detection is sparse.
    """
    if extent_max - extent_min < 50.0:
        return None
    visible_fraction = 1.0 - _FRET_RATIO ** num_frets  # 1 - 2^(-num_frets/12)
    if visible_fraction < 1e-3:
        return None
    L = (extent_max - extent_min) / visible_fraction

    dx = math.cos(string_angle)
    dy = math.sin(string_angle)
    nx, ny = -dy, dx
    mid_perp = (bass_perp + treble_perp) / 2.0
    nut_x = extent_min * dx + mid_perp * nx
    nut_y = extent_min * dy + mid_perp * ny

    return GuitarGeometry(
        nut_pos=(float(nut_x), float(nut_y)),
        direction=(float(dx), float(dy)),
        scale_length=float(L),
        bass_perp=float(bass_perp - mid_perp),
        treble_perp=float(treble_perp - mid_perp),
        num_frets=num_frets,
        num_strings=num_strings,
    )
