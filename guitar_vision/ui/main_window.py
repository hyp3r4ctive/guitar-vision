from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QMainWindow, QWidget

from .chord_panel import ChordPanel
from .video_widget import VideoWidget


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Guitar Vision")
        self.resize(1440, 810)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.video = VideoWidget()
        self.panel = ChordPanel()
        self.panel.setFixedWidth(360)
        self.panel.setStyleSheet("background-color: #1a1a1a;")

        layout.addWidget(self.video, 1)
        layout.addWidget(self.panel, 0)

        self.setCentralWidget(central)

    # Convenience slots so callers don't have to reach into children.
    def on_frame(self, frame_bgr: np.ndarray) -> None:
        self.video.set_frame(frame_bgr)

    def on_chord(self, fingered: str | None, sounding: str | None = None) -> None:
        self.panel.set_chord(fingered, sounding)

    def on_capo(self, fret: int | None) -> None:
        self.panel.set_capo(fret)

    def on_status(self, text: str) -> None:
        self.panel.set_status(text)

    def keyPressEvent(self, event) -> None:  # noqa: N802 — Qt naming
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)
