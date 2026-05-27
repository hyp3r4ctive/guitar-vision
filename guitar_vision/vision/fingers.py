from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import GuitarGeometry
from .hands import FINGERTIP_INDICES, FINGERTIP_NAMES, HandDetection
from .homography import Fretboard


# Per-finger joint chains (MCP, PIP, DIP, TIP) used for the curl heuristic.
# A pressing fretting finger is meaningfully curled at the PIP joint; a
# resting or hovering finger is closer to straight.
_FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "thumb":  (1, 2, 3, 4),
    "index":  (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring":   (13, 14, 15, 16),
    "pinky":  (17, 18, 19, 20),
}

# Curl is computed as the cosine of the angle between (MCP→PIP) and
# (PIP→TIP). 1.0 = fully extended; 0.0 = right-angle bend. We treat any
# finger curl tighter than ~25° as a candidate press, and gate the press
# confidence with a soft window between fully extended and tightly curled.
_CURL_COS_EXTENDED = 0.95   # straighter than this → not pressing
_CURL_COS_CURLED = 0.6      # curled at least this much → fully credited

# In image space, a fingertip must be within this many pixels of the
# snapped (fret-center, string) point to count as "on" that string.
# Tighter than v1 to reject fingers floating above the strings.
_STRING_PROXIMITY_PX = 12.0

# Fingers excluded from chord matching by default. The thumb sits behind
# the neck in standard fretting and isn't used by any shape in the DB.
_EXCLUDED_FINGERS: tuple[str, ...] = ("thumb",)


@dataclass
class FingerContact:
    """A fingertip and where it appears to be on the fretboard."""

    finger: str          # "thumb" | "index" | "middle" | "ring" | "pinky"
    fret: int            # 0 = open string (i.e., behind the nut or not on board)
    string: int          # 0 = low E … num_strings-1 = high e
    press_confidence: float  # [0, 1]; high = likely pressing, low = likely hovering
    on_fretboard: bool   # whether the projected point lies within the fretboard rect


def map_fingers(
    hands: list[HandDetection],
    fretboard: Fretboard | GuitarGeometry,
    string_proximity_px: float = _STRING_PROXIMITY_PX,
) -> tuple[list[FingerContact], HandDetection | None]:
    """Map each fingertip of the fretting hand to a (string, fret) cell.

    Returns:
        contacts          : FingerContact for each finger of the fretting hand
                            (with `on_fretboard=False` and fret=0 when off-board).
                            Thumb is reported but never assigned press_confidence.
        fretting_hand     : the chosen hand, or None if no hand has any pressing
                            fingertips on the fretboard.

    Fretting hand selection is based on which hand has the most fingertips
    *actually pressing* (curled and on a string line), not just projected
    into the fretboard quad. This rejects strumming-hand fingertips that
    happen to overlap the fretboard region.
    """
    if not hands:
        return [], None

    best_hand: HandDetection | None = None
    best_press_score = -1.0
    best_contacts: list[FingerContact] = []
    for hand in hands:
        contacts = _map_hand(hand, fretboard, string_proximity_px)
        # Total press evidence — sum of press_confidence over pressing fingers.
        score = sum(c.press_confidence for c in contacts if c.on_fretboard)
        if score > best_press_score:
            best_press_score = score
            best_hand = hand
            best_contacts = contacts

    if best_press_score <= 0:
        return [], None
    return best_contacts, best_hand


def _map_hand(
    hand: HandDetection,
    fretboard: Fretboard | GuitarGeometry,
    string_proximity_px: float,
) -> list[FingerContact]:
    tips_px = hand.landmarks_px[list(FINGERTIP_INDICES)]
    tips_canonical = fretboard.image_to_canonical(tips_px)

    contacts: list[FingerContact] = []
    for i, name in enumerate(FINGERTIP_NAMES):
        fx, sy = float(tips_canonical[i, 0]), float(tips_canonical[i, 1])
        on_board = (
            0.0 <= fx <= fretboard.num_frets
            and -0.5 <= sy <= (fretboard.num_strings - 0.5)
        )
        string = int(np.clip(round(sy), 0, fretboard.num_strings - 1))
        fret = max(0, int(np.ceil(fx))) if fx > 0 else 0

        # String-proximity in pixel space — re-project the snapped
        # (fret_center, string) and measure the gap to the actual fingertip.
        fret_center_x = max(0.0, fret - 0.5) if fret > 0 else 0.0
        snapped_img = fretboard.canonical_to_image(np.array([[fret_center_x, string]]))[0]
        d_string = float(np.linalg.norm(tips_px[i] - snapped_img))
        string_score = float(np.exp(-d_string / max(1e-3, string_proximity_px)))

        # Curl at the PIP joint — pressing fingers are curled, hovering ones
        # are nearly straight. This is more reliable than MediaPipe's noisy
        # relative-z signal.
        curl_score = _curl_press_score(hand.landmarks_3d, name)

        # Exclude fingers we don't credit at all (e.g., the thumb).
        if name in _EXCLUDED_FINGERS or not on_board:
            press = 0.0
        else:
            press = string_score * curl_score

        contacts.append(
            FingerContact(
                finger=name,
                fret=fret if on_board else 0,
                string=string,
                press_confidence=float(press),
                on_fretboard=on_board,
            )
        )
    return contacts


def _curl_press_score(landmarks_3d: np.ndarray, finger: str) -> float:
    """Map the PIP-joint curl to a press-likelihood in [0, 1].

    1.0 when the finger is curled at least as tight as `_CURL_COS_CURLED`;
    0.0 when straighter than `_CURL_COS_EXTENDED`; linear in between.
    """
    chain = _FINGER_CHAINS.get(finger)
    if chain is None:
        return 0.0
    mcp, pip, _, tip = chain
    v1 = landmarks_3d[pip] - landmarks_3d[mcp]
    v2 = landmarks_3d[tip] - landmarks_3d[pip]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    if cos >= _CURL_COS_EXTENDED:
        return 0.0
    if cos <= _CURL_COS_CURLED:
        return 1.0
    return (_CURL_COS_EXTENDED - cos) / (_CURL_COS_EXTENDED - _CURL_COS_CURLED)
