from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Fretboard:
    """Canonical fretboard model.

    The canonical coordinate system places the nut at x = 0 and the body-side
    fret line (the `num_frets`-th fret) at x = num_frets. The low E string is
    at y = 0 and the high e string is at y = num_strings - 1, so an integer
    y is a string index.

    A pixel at canonical (fx, sy) means:
        - fingered fret = ceil(fx) when fx > 0 (i.e., between frets ceil(fx)-1
          and ceil(fx)), open string when fx <= 0
        - nearest string = round(sy)
    """

    num_frets: int
    num_strings: int
    H_img_to_canonical: np.ndarray  # 3x3
    H_canonical_to_img: np.ndarray  # 3x3

    def image_to_canonical(self, points_xy: np.ndarray) -> np.ndarray:
        return _apply_homography(self.H_img_to_canonical, points_xy)

    def canonical_to_image(self, points_xy: np.ndarray) -> np.ndarray:
        return _apply_homography(self.H_canonical_to_img, points_xy)

    def fret_string_for_pixel(self, x: float, y: float) -> tuple[int, int]:
        """Returns (fret_index, string_index). Fret 0 means open string."""
        canonical = self.image_to_canonical(np.array([[x, y]], dtype=np.float32))[0]
        fx, sy = float(canonical[0]), float(canonical[1])
        fret = max(0, int(np.ceil(fx))) if fx > 0 else 0
        string = int(np.clip(round(sy), 0, self.num_strings - 1))
        return fret, string


def _apply_homography(H: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    """points_xy: (N, 2) array → (N, 2) array."""
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H)
    return out.reshape(-1, 2)


def order_quad(corners: np.ndarray, nut_on_left: bool = True) -> np.ndarray:
    """Reorders a 4-point quad to: (nut, low E), (body, low E), (body, high e), (nut, high e).

    The convention assumes a right-handed player viewed from the front of the
    guitar, in which case the nut is on the LEFT of the fretboard in the
    camera image and the low E string is on TOP.

    Pass nut_on_left=False if the camera sees the guitar mirrored.
    """
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    # Sort by x to split left/right halves, then by y inside each.
    by_x = pts[np.argsort(pts[:, 0])]
    left_pair, right_pair = by_x[:2], by_x[2:]
    left_sorted = left_pair[np.argsort(left_pair[:, 1])]   # top, bottom
    right_sorted = right_pair[np.argsort(right_pair[:, 1])]
    if nut_on_left:
        nut_lowE, nut_highE = left_sorted
        body_lowE, body_highE = right_sorted
    else:
        nut_lowE, nut_highE = right_sorted
        body_lowE, body_highE = left_sorted
    return np.stack([nut_lowE, body_lowE, body_highE, nut_highE], axis=0)


def build_from_quad(
    quad_img: np.ndarray, num_frets: int, num_strings: int
) -> Fretboard:
    """Build a Fretboard from a 4-corner quad already ordered as:
    (nut, low E), (body, low E), (body, high e), (nut, high e).
    """
    src = np.asarray(quad_img, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [
            [0.0, 0.0],
            [float(num_frets), 0.0],
            [float(num_frets), float(num_strings - 1)],
            [0.0, float(num_strings - 1)],
        ],
        dtype=np.float32,
    )
    H_img_to_can = cv2.getPerspectiveTransform(src, dst)
    H_can_to_img = cv2.getPerspectiveTransform(dst, src)
    return Fretboard(
        num_frets=num_frets,
        num_strings=num_strings,
        H_img_to_canonical=H_img_to_can,
        H_canonical_to_img=H_can_to_img,
    )


def quad_from_mask(mask: np.ndarray) -> np.ndarray | None:
    """Extract a 4-corner quad from a binary mask via minAreaRect.

    Returns 4 corners in the order produced by cv2.boxPoints (clockwise from
    the lowest point). Caller should pass the result through `order_quad` to
    canonicalize.
    """
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(biggest)
    box = cv2.boxPoints(rect)
    return box.astype(np.float32)
