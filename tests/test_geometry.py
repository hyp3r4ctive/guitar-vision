from __future__ import annotations

import math

import numpy as np
import pytest

from guitar_vision.vision.geometry import (
    GuitarGeometry,
    fallback_geometry_from_extents,
    fit_geometry,
)


_FRET_RATIO = 2.0 ** (-1.0 / 12.0)


def _synth_fret_positions(
    nut_proj: float, scale_length: float, frets: list[int]
) -> list[float]:
    """Build the exact image-space projections that frets `frets` would have."""
    return [nut_proj + scale_length * (1.0 - 2.0 ** (-n / 12.0)) for n in frets]


# ---------------------------------------------------------------------- #
# GuitarGeometry math
# ---------------------------------------------------------------------- #

def test_canonical_to_image_round_trip():
    g = GuitarGeometry(
        nut_pos=(100.0, 200.0),
        direction=(1.0, 0.0),
        scale_length=800.0,
        bass_perp=-25.0,
        treble_perp=25.0,
    )
    canon = np.array([[5.0, 0.0], [5.0, 5.0], [12.0, 2.5], [0.0, 3.0]], dtype=np.float32)
    img = g.canonical_to_image(canon)
    back = g.image_to_canonical(img)
    np.testing.assert_allclose(back, canon, atol=1e-3)


def test_fret_12_is_at_half_scale_length():
    """Fret 12 sits at exactly half the scale length from the nut."""
    g = GuitarGeometry(
        nut_pos=(0.0, 0.0),
        direction=(1.0, 0.0),
        scale_length=600.0,
        bass_perp=-30.0,
        treble_perp=30.0,
    )
    pt = g.canonical_to_image(np.array([[12.0, 2.5]], dtype=np.float32))[0]
    # x should be 600 * (1 - 2^(-12/12)) = 600 * 0.5 = 300
    assert abs(pt[0] - 300.0) < 0.5


def test_fret_string_for_pixel_at_known_fret_position():
    g = GuitarGeometry(
        nut_pos=(0.0, 0.0),
        direction=(1.0, 0.0),
        scale_length=600.0,
        bass_perp=-30.0,
        treble_perp=30.0,
    )
    # The exact image position of fret 3 from nut:
    # 600 * (1 - 2^(-3/12)) ≈ 600 * 0.1591 ≈ 95.46
    x_fret3 = 600.0 * (1.0 - 2.0 ** (-3.0 / 12.0))
    fret, string = g.fret_string_for_pixel(x=x_fret3 - 1.0, y=0.0)
    # Just behind the fret 3 line means we're pressing fret 3.
    assert fret == 3


def test_behind_nut_returns_open_string():
    g = GuitarGeometry(
        nut_pos=(100.0, 0.0),
        direction=(1.0, 0.0),
        scale_length=600.0,
        bass_perp=-30.0,
        treble_perp=30.0,
    )
    fret, _ = g.fret_string_for_pixel(x=50.0, y=0.0)
    assert fret == 0


# ---------------------------------------------------------------------- #
# fit_geometry — the absolute-fret-index anchor
# ---------------------------------------------------------------------- #

def test_fit_geometry_recovers_known_scale_and_offset():
    true_L = 750.0
    true_nut = 80.0
    positions = _synth_fret_positions(true_nut, true_L, [3, 4, 5, 6, 7, 8])
    g = fit_geometry(
        positions,
        bass_perp=-20.0,
        treble_perp=20.0,
        string_angle=0.0,
        num_frets=22,
        num_strings=6,
        nut_hint=true_nut,
    )
    assert g is not None
    assert abs(g.scale_length - true_L) < 5.0
    assert abs(g.nut_pos[0] - true_nut) < 5.0


def test_fit_geometry_works_for_low_frets():
    """Fitting should succeed even when the detected frets are low (e.g., 1..5)."""
    positions = _synth_fret_positions(50.0, 700.0, [1, 2, 3, 4, 5])
    g = fit_geometry(
        positions,
        bass_perp=-20.0,
        treble_perp=20.0,
        string_angle=0.0,
        num_frets=22,
        num_strings=6,
        nut_hint=50.0,
    )
    assert g is not None
    x_fret3 = 50.0 + 700.0 * (1.0 - 2.0 ** (-3.0 / 12.0))
    fret, _ = g.fret_string_for_pixel(x_fret3 - 1.0, 0.0)
    assert fret == 3


def test_fit_geometry_rejects_non_geometric_spacing():
    """Equally spaced lines aren't valid frets — the ratio is wrong."""
    positions = [100.0, 130.0, 160.0, 190.0]  # constant spacing
    g = fit_geometry(positions, -20.0, 20.0, 0.0, num_frets=22, num_strings=6)
    assert g is None


def test_fit_geometry_needs_at_least_three_frets():
    positions = _synth_fret_positions(0.0, 700.0, [3, 4])
    assert fit_geometry(positions, -20.0, 20.0, 0.0, 22, 6) is None


def test_fit_geometry_rejects_when_nut_hint_far_off():
    """If the nut hint disagrees with the fittable nut by a lot, fit fails."""
    positions = _synth_fret_positions(50.0, 700.0, [1, 2, 3, 4, 5])
    g = fit_geometry(
        positions,
        -20.0,
        20.0,
        0.0,
        22,
        6,
        nut_hint=-2000.0,  # way off
    )
    assert g is None


# ---------------------------------------------------------------------- #
# Fallback (no good fret-line fit)
# ---------------------------------------------------------------------- #

def test_fallback_geometry_from_extents():
    g = fallback_geometry_from_extents(
        extent_min=0.0,
        extent_max=500.0,
        bass_perp=-30.0,
        treble_perp=30.0,
        string_angle=0.0,
        num_frets=22,
        num_strings=6,
    )
    assert g is not None
    # The image distance from nut to fret 22 equals extent_max - extent_min.
    pt = g.canonical_to_image(np.array([[22.0, 2.5]], dtype=np.float32))[0]
    assert abs(pt[0] - 500.0) < 1.0
