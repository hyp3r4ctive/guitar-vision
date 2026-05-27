from __future__ import annotations

import numpy as np
import pytest

from guitar_vision.vision.homography import (
    build_from_quad,
    order_quad,
    quad_from_mask,
)


def _axis_aligned_quad(x0: float, y0: float, w: float, h: float) -> np.ndarray:
    """Returns a quad ordered as (nut_lowE, body_lowE, body_highE, nut_highE)
    for an axis-aligned fretboard at (x0, y0) extending (w, h) pixels.
    """
    return np.array(
        [
            [x0, y0],
            [x0 + w, y0],
            [x0 + w, y0 + h],
            [x0, y0 + h],
        ],
        dtype=np.float32,
    )


def test_round_trip_known_corners():
    quad = _axis_aligned_quad(100, 200, 800, 100)
    fb = build_from_quad(quad, num_frets=22, num_strings=6)

    # The four canonical corners should round-trip exactly.
    canonical_corners = np.array(
        [[0, 0], [22, 0], [22, 5], [0, 5]],
        dtype=np.float32,
    )
    img_corners = fb.canonical_to_image(canonical_corners)
    np.testing.assert_allclose(img_corners, quad, atol=1e-3)

    back = fb.image_to_canonical(img_corners)
    np.testing.assert_allclose(back, canonical_corners, atol=1e-3)


def test_fret_string_for_pixel_axis_aligned():
    quad = _axis_aligned_quad(0, 0, 220, 50)  # 10 px per fret, 10 px per string gap
    fb = build_from_quad(quad, num_frets=22, num_strings=6)

    # Center of the 4th fret cell (between fret 3 and fret 4 lines) on string 2.
    fret, string = fb.fret_string_for_pixel(x=35.0, y=20.0)
    # canonical x = 3.5 → ceil = 4. canonical y = 2.0 → string 2.
    assert fret == 4
    assert string == 2


def test_fret_string_for_pixel_open_string():
    quad = _axis_aligned_quad(0, 0, 220, 50)
    fb = build_from_quad(quad, num_frets=22, num_strings=6)
    # x = -5 → behind the nut, should be open.
    fret, string = fb.fret_string_for_pixel(x=-5.0, y=0.0)
    assert fret == 0
    assert string == 0


def test_order_quad_nut_on_left():
    # Build a rotated quad with corners deliberately out of order.
    raw = np.array(
        [
            [80, 60],   # body, high e
            [10, 60],   # nut, high e
            [10, 10],   # nut, low E
            [80, 10],   # body, low E
        ],
        dtype=np.float32,
    )
    ordered = order_quad(raw, nut_on_left=True)
    # (nut_lowE, body_lowE, body_highE, nut_highE)
    np.testing.assert_array_equal(ordered[0], [10, 10])
    np.testing.assert_array_equal(ordered[1], [80, 10])
    np.testing.assert_array_equal(ordered[2], [80, 60])
    np.testing.assert_array_equal(ordered[3], [10, 60])


def test_order_quad_mirrored_camera():
    raw = np.array(
        [[10, 60], [80, 60], [80, 10], [10, 10]],
        dtype=np.float32,
    )
    ordered = order_quad(raw, nut_on_left=False)
    # With nut on the right, "nut_lowE" sits at the right-top corner.
    np.testing.assert_array_equal(ordered[0], [80, 10])
    np.testing.assert_array_equal(ordered[3], [80, 60])


def test_quad_from_mask_axis_aligned():
    mask = np.zeros((300, 600), dtype=np.uint8)
    mask[100:160, 50:550] = 255  # rectangle 60 tall × 500 wide
    quad = quad_from_mask(mask)
    assert quad is not None
    # The four corners (in any order) should match the rectangle's bounds.
    xs = sorted(quad[:, 0].tolist())
    ys = sorted(quad[:, 1].tolist())
    # Allow a 1 px tolerance — OpenCV's contour pixels are inclusive on one side.
    assert abs(xs[0] - 50) <= 1 and abs(xs[-1] - 549) <= 1
    assert abs(ys[0] - 100) <= 1 and abs(ys[-1] - 159) <= 1


def test_quad_from_empty_mask_returns_none():
    mask = np.zeros((100, 100), dtype=np.uint8)
    assert quad_from_mask(mask) is None
