"""Hough-line-based fretboard tracker — v2.

No training data required. Improvements over v1:

1. **Downsampled detection.** Hough runs on a 0.5x frame for ~4x speedup;
   results scale back to native resolution.
2. **Cached homography.** We redetect every N frames (default 12 ≈ 0.4s
   at 30fps) and reuse the last good fretboard in between.
3. **String-extent bounds.** The canonical horizontal axis spans the full
   length of the detected string segments (where the strings actually
   reach), not just the area between the outermost detected fret lines.
   This makes the (string, fret) mapping much closer to physically correct.

If detection fails for `stale_frame_limit` consecutive frames the tracker
falls back to the manually calibrated quad if one exists.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import FretboardConfig
from .geometry import GuitarGeometry, fallback_geometry_from_extents, fit_geometry
from .homography import Fretboard, build_from_quad


@dataclass
class _LineCluster:
    segments: np.ndarray  # (N, 4) [x1, y1, x2, y2] in *native* image coordinates
    angle: float          # radians, in [0, π)


class FretboardLineTracker:
    def __init__(self, cfg: FretboardConfig) -> None:
        self._cfg = cfg
        self._last_good: GuitarGeometry | Fretboard | None = None
        self._frames_since_detect = 0
        self._stale_frames = 0

        from ..config import load_manual_quad

        manual = load_manual_quad(cfg.manual_quad_path)
        if manual is not None:
            quad = np.array(manual, dtype=np.float32)
            self._manual_fretboard = build_from_quad(quad, cfg.num_frets, cfg.num_strings)
        else:
            self._manual_fretboard = None

    def track(self, frame_bgr: np.ndarray) -> GuitarGeometry | Fretboard | None:
        # Reuse the cached fretboard during the redetect interval.
        if self._last_good is not None and self._frames_since_detect < self._cfg.redetect_interval:
            self._frames_since_detect += 1
            return self._last_good

        self._frames_since_detect = 0
        result = self._detect(frame_bgr)
        if result is not None:
            self._last_good = result
            self._stale_frames = 0
            return result

        self._stale_frames += 1
        if self._stale_frames > self._cfg.stale_frame_limit:
            self._last_good = None
            return self._manual_fretboard
        return self._last_good

    # ------------------------------------------------------------------ #
    def _detect(self, frame_bgr: np.ndarray) -> GuitarGeometry | None:
        scale = max(0.1, min(1.0, self._cfg.detect_scale))
        if scale < 1.0:
            small = cv2.resize(
                frame_bgr,
                (int(frame_bgr.shape[1] * scale), int(frame_bgr.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, self._cfg.canny_low, self._cfg.canny_high)

        # Scale the min-line-length by the downsample so we look for lines of
        # equivalent physical length.
        min_len = max(20, int(self._cfg.hough_min_line_len * scale))
        max_gap = max(2, int(self._cfg.hough_max_line_gap * scale))

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 360,
            threshold=40,
            minLineLength=min_len,
            maxLineGap=max_gap,
        )
        if lines is None:
            return None

        # Convert detected line endpoints back to native resolution.
        segs = lines.reshape(-1, 4).astype(np.float32) / scale
        if len(segs) < 8:
            return None

        strings_cluster, frets_cluster = _split_orthogonal_clusters(segs)
        if strings_cluster is None or frets_cluster is None:
            return None
        if len(strings_cluster.segments) < 6 or len(frets_cluster.segments) < 2:
            return None

        return _build_geometry_from_clusters(
            strings_cluster,
            frets_cluster,
            num_frets=self._cfg.num_frets,
            num_strings=self._cfg.num_strings,
        )


# ---------------------------------------------------------------------- #
# Geometry helpers
# ---------------------------------------------------------------------- #

def _segment_angle(seg: np.ndarray) -> float:
    dx = seg[2] - seg[0]
    dy = seg[3] - seg[1]
    return float(np.arctan2(dy, dx) % np.pi)


def _segment_length(seg: np.ndarray) -> float:
    return float(np.hypot(seg[2] - seg[0], seg[3] - seg[1]))


def _split_orthogonal_clusters(
    segs: np.ndarray,
) -> tuple[_LineCluster | None, _LineCluster | None]:
    """Find the two largest orthogonal angle clusters.

    The cluster with the most TOTAL segment length is treated as strings
    (they're long, plentiful, and high-contrast). The perpendicular cluster
    are the fret lines.
    """
    angles = np.array([_segment_angle(s) for s in segs])
    lengths = np.array([_segment_length(s) for s in segs])

    bins = 36  # 5° bins
    hist, edges = np.histogram(angles, bins=bins, range=(0.0, np.pi), weights=lengths)
    if hist.max() == 0:
        return None, None

    s_bin = int(np.argmax(hist))
    string_angle = float((edges[s_bin] + edges[s_bin + 1]) / 2)
    fret_angle = (string_angle + np.pi / 2) % np.pi

    tol = np.deg2rad(8.0)
    string_mask = _angle_close(angles, string_angle, tol)
    fret_mask = _angle_close(angles, fret_angle, tol)
    if string_mask.sum() == 0 or fret_mask.sum() == 0:
        return None, None

    s_len = lengths[string_mask].sum()
    f_len = lengths[fret_mask].sum()
    if s_len < f_len:
        string_mask, fret_mask = fret_mask, string_mask
        string_angle, fret_angle = fret_angle, string_angle

    return (
        _LineCluster(segments=segs[string_mask], angle=string_angle),
        _LineCluster(segments=segs[fret_mask], angle=fret_angle),
    )


def _angle_close(angles: np.ndarray, target: float, tol: float) -> np.ndarray:
    d = np.abs(((angles - target + np.pi / 2) % np.pi) - np.pi / 2)
    return d < tol


def _string_lines(cluster: _LineCluster, num_strings: int) -> list[float] | None:
    """Cluster nearly-collinear string segments by perpendicular distance.

    Returns a sorted list of signed perpendicular distances (one per detected
    string), keeping the `num_strings` most-supported clusters.
    """
    if len(cluster.segments) == 0:
        return None
    nx = -np.sin(cluster.angle)
    ny = np.cos(cluster.angle)
    mids = (cluster.segments[:, :2] + cluster.segments[:, 2:]) / 2.0
    d = mids[:, 0] * nx + mids[:, 1] * ny
    order = np.argsort(d)
    d_sorted = d[order]
    w_sorted = np.array([_segment_length(s) for s in cluster.segments[order]])

    # Merge clusters whose perpendicular distance is within `merge`.
    merge = 6.0
    centers: list[float] = []
    weights: list[float] = []
    cur_dw = d_sorted[0] * w_sorted[0]
    cur_w = w_sorted[0]
    cur_d = d_sorted[0]
    for i in range(1, len(d_sorted)):
        if d_sorted[i] - cur_d < merge:
            cur_dw += d_sorted[i] * w_sorted[i]
            cur_w += w_sorted[i]
            cur_d = cur_dw / cur_w
        else:
            centers.append(cur_dw / cur_w)
            weights.append(cur_w)
            cur_d = d_sorted[i]
            cur_w = w_sorted[i]
            cur_dw = d_sorted[i] * w_sorted[i]
    centers.append(cur_dw / cur_w)
    weights.append(cur_w)

    pairs = list(zip(centers, weights))
    if len(pairs) < 2:
        return None
    if len(pairs) > num_strings:
        # Keep the highest-weighted ones, then re-sort by distance.
        pairs.sort(key=lambda p: p[1], reverse=True)
        pairs = pairs[:num_strings]
    pairs.sort(key=lambda p: p[0])
    return [p[0] for p in pairs]


def _string_extent(cluster: _LineCluster) -> tuple[float, float]:
    """Min/max projection of every string segment endpoint along the string
    direction. This is the length of the playable neck region we can see."""
    dx = np.cos(cluster.angle)
    dy = np.sin(cluster.angle)
    xs = np.concatenate([cluster.segments[:, 0], cluster.segments[:, 2]])
    ys = np.concatenate([cluster.segments[:, 1], cluster.segments[:, 3]])
    proj = xs * dx + ys * dy
    return float(proj.min()), float(proj.max())


def _fret_line_positions(frets: _LineCluster, string_angle: float) -> list[float]:
    """Project each detected fret segment to a single position along the string
    direction (its midpoint), then merge near-duplicates.
    """
    if len(frets.segments) == 0:
        return []
    dx = np.cos(string_angle)
    dy = np.sin(string_angle)
    mids = (frets.segments[:, :2] + frets.segments[:, 2:]) / 2.0
    proj = np.sort(mids[:, 0] * dx + mids[:, 1] * dy)

    merge_px = 6.0
    out: list[float] = []
    cur = float(proj[0])
    n = 1
    for p in proj[1:]:
        p = float(p)
        if p - cur < merge_px:
            cur = (cur * n + p) / (n + 1)
            n += 1
        else:
            out.append(cur)
            cur = p
            n = 1
    out.append(cur)
    return out


def _build_geometry_from_clusters(
    strings: _LineCluster,
    frets: _LineCluster,
    num_frets: int,
    num_strings: int,
) -> GuitarGeometry | None:
    """Build a GuitarGeometry from detected strings + fret lines.

    First we try to anchor absolute fret indices by fitting the equal-temperament
    fret-spacing rule against the detected fret line positions. This yields a
    correct geometric mapping (canonical fret index == real fret number).

    If too few frets are visible (or their spacings don't match the rule), we
    fall back to estimating the scale length from the string extent — less
    precise, but keeps tracking alive.
    """
    string_perps = _string_lines(strings, num_strings)
    if string_perps is None or len(string_perps) < 2:
        return None
    bass_perp = string_perps[0]
    treble_perp = string_perps[-1]

    fret_positions = _fret_line_positions(frets, strings.angle)
    extent_min, extent_max = _string_extent(strings)

    # Scale length ≈ 16 × string spread is a robust geometric ratio on
    # acoustic and electric guitars (645 mm / 36 mm = 17.9; classical guitars
    # come in lower, around 13). This anchors the fit without relying on any
    # visual feature of the nut itself.
    string_spread = abs(treble_perp - bass_perp)
    expected_scale = 16.0 * string_spread if string_spread > 10.0 else None

    geom = fit_geometry(
        fret_positions,
        bass_perp=bass_perp,
        treble_perp=treble_perp,
        string_angle=strings.angle,
        num_frets=num_frets,
        num_strings=num_strings,
        nut_hint=extent_min,
        nut_tolerance_px=120.0,
        expected_scale_length=expected_scale,
    )
    if geom is not None:
        return geom

    # Fallback: when fret-line fitting fails, anchor at string extents.
    return fallback_geometry_from_extents(
        extent_min=extent_min,
        extent_max=extent_max,
        bass_perp=bass_perp,
        treble_perp=treble_perp,
        string_angle=strings.angle,
        num_frets=num_frets,
        num_strings=num_strings,
    )
