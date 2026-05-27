from __future__ import annotations

import time

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from ..config import CameraConfig


_BACKEND_MAP = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}


def _open_camera(index: int, backend: int) -> cv2.VideoCapture | None:
    """Open a camera and verify it actually produces frames.

    On Windows there are routinely "phantom" indices that open successfully
    but never deliver a frame (virtual driver placeholders, NDI devices, etc.).
    A successful open is not enough — we read once to confirm.
    """
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    return cap


def _find_working_camera(
    preferred_index: int, preferred_backend: int
) -> tuple[cv2.VideoCapture, int, int] | None:
    """Try the user's preferred camera first, then walk indices/backends until
    we find one that opens AND produces a frame."""
    # Preferred combination first.
    cap = _open_camera(preferred_index, preferred_backend)
    if cap is not None:
        return cap, preferred_index, preferred_backend

    # Then sweep nearby indices with the preferred backend.
    for idx in range(0, 5):
        if idx == preferred_index:
            continue
        cap = _open_camera(idx, preferred_backend)
        if cap is not None:
            return cap, idx, preferred_backend

    # Last resort: try a different backend.
    fallback_backends = [b for b in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY) if b != preferred_backend]
    for backend in fallback_backends:
        for idx in range(0, 5):
            cap = _open_camera(idx, backend)
            if cap is not None:
                return cap, idx, backend
    return None


class CaptureThread(QThread):
    """Pulls BGR frames from a webcam and emits them as numpy arrays.

    Owns its OpenCV VideoCapture. Stop with `stop()` and wait for join.
    """

    frame_ready = pyqtSignal(np.ndarray, float)  # frame, capture_timestamp_seconds
    error = pyqtSignal(str)
    info = pyqtSignal(str)

    def __init__(self, cfg: CameraConfig, parent=None) -> None:
        super().__init__(parent)
        self._cfg = cfg
        self._running = False

    def run(self) -> None:
        preferred_backend = _BACKEND_MAP.get(self._cfg.backend, cv2.CAP_ANY)
        chosen = _find_working_camera(self._cfg.device_index, preferred_backend)
        if chosen is None:
            self.error.emit(
                "No working camera found. Check Windows camera privacy "
                "settings (allow desktop apps to access camera) and that no "
                "other app is holding the camera."
            )
            return

        cap, idx, backend = chosen
        if idx != self._cfg.device_index:
            self.info.emit(f"using camera index {idx} (configured {self._cfg.device_index} unavailable)")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)
        # Small buffer keeps latency low — we always want the freshest frame.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._running = True
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    # Brief hiccup; try again rather than tearing down.
                    self.msleep(5)
                    continue
                self.frame_ready.emit(frame, time.perf_counter())
        finally:
            cap.release()

    def stop(self) -> None:
        self._running = False
        self.wait(2000)
