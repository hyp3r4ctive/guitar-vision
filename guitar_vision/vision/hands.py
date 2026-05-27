"""Hand landmark tracking via the modern mediapipe.tasks API.

`mediapipe` 0.10.35+ removed the legacy `mp.solutions.hands` namespace.
This module uses `mediapipe.tasks.python.vision.HandLandmarker` which
requires a downloaded `.task` model file. We auto-download it on first
construction if it isn't already present in `models/`.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import MODELS_DIR


# MediaPipe Hands landmark indices (21 per hand) — same as the legacy API.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

FINGERTIP_INDICES = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
FINGERTIP_NAMES = ("thumb", "index", "middle", "ring", "pinky")


_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"


@dataclass
class HandDetection:
    """One detected hand with image-space and normalized-3D landmarks.

    landmarks_px : (21, 2) array of (x, y) in image pixels.
    landmarks_3d : (21, 3) array of (x, y, z) in normalized space. The z
                   component is depth relative to the wrist — smaller
                   (more negative) means closer to the camera.
    handedness   : "Left" or "Right" (MediaPipe convention — mirrored
                   from the user's perspective when the webcam sees them
                   face-on).
    score        : Handedness confidence in [0, 1].
    """

    landmarks_px: np.ndarray
    landmarks_3d: np.ndarray
    handedness: str
    score: float


def _ensure_model(model_path: Path = _MODEL_PATH) -> Path:
    """Download the hand_landmarker.task model on first use."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[guitar-vision] Downloading hand landmarker model to {model_path}")
    tmp = model_path.with_suffix(".task.partial")
    try:
        urllib.request.urlretrieve(_MODEL_URL, tmp)
        tmp.replace(model_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return model_path


class HandTracker:
    """Per-frame hand landmark extractor with internal monotonic timestamps."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "mediapipe is required for hand tracking. "
                "Install with: pip install mediapipe"
            ) from e

        model_path = _ensure_model()
        self._mp = mp
        options = mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._frame_counter = 0

    def process(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # `detect_for_video` needs monotonically increasing timestamps in ms.
        # A simple frame counter at the typical 33ms/frame cadence keeps it
        # monotonic and avoids any wall-clock weirdness.
        self._frame_counter += 1
        ts_ms = self._frame_counter * 33
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.hand_landmarks:
            return []

        h, w, _ = frame_bgr.shape
        detections: list[HandDetection] = []
        for hand_lms, handedness_list in zip(
            result.hand_landmarks, result.handedness
        ):
            lm_3d = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32
            )
            lm_px = np.stack([lm_3d[:, 0] * w, lm_3d[:, 1] * h], axis=-1).astype(np.float32)
            top_handedness = handedness_list[0] if handedness_list else None
            label = top_handedness.category_name if top_handedness else "Unknown"
            score = float(top_handedness.score) if top_handedness else 0.0
            detections.append(
                HandDetection(landmarks_px=lm_px, landmarks_3d=lm_3d, handedness=label, score=score)
            )
        return detections

    def draw(self, frame_bgr: np.ndarray, detections: list[HandDetection]) -> None:
        """Draw skeleton overlays for debugging. Mutates frame in place."""
        import cv2

        for det in detections:
            for x, y in det.landmarks_px.astype(int):
                cv2.circle(frame_bgr, (int(x), int(y)), 3, (0, 255, 0), -1)
            for tip_idx in FINGERTIP_INDICES:
                x, y = det.landmarks_px[tip_idx].astype(int)
                cv2.circle(frame_bgr, (int(x), int(y)), 6, (0, 200, 255), 2)

    def close(self) -> None:
        # HandLandmarker has a .close() in newer mediapipe; older versions don't.
        close = getattr(self._landmarker, "close", None)
        if callable(close):
            close()
