from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QSizePolicy


class VideoWidget(QLabel):
    """Displays BGR numpy frames as QPixmap with letterboxed aspect ratio."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background-color: #111;")
        self._last_frame: np.ndarray | None = None

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        self._last_frame = frame_bgr
        self._render()

    def resizeEvent(self, event) -> None:  # noqa: N802 — Qt naming
        super().resizeEvent(event)
        if self._last_frame is not None:
            self._render()

    def _render(self) -> None:
        if self._last_frame is None:
            return
        # Convert BGR (OpenCV) → RGB (Qt) without an extra copy.
        rgb = self._last_frame[..., ::-1]
        h, w, _ = rgb.shape
        qimg = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(pix)
