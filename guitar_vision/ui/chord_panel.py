from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget


class ChordPanel(QWidget):
    """Right-hand readout: fingered chord, sounding chord, detected capo fret."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        self._fingered = QLabel("—")
        self._fingered.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._fingered.setStyleSheet("font-size: 72px; font-weight: 700; color: #fff;")

        self._sounding = QLabel("")
        self._sounding.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sounding.setStyleSheet("font-size: 36px; color: #9cf;")

        self._capo = QLabel("no capo")
        self._capo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._capo.setStyleSheet("font-size: 18px; color: #aaa;")

        self._status = QLabel("waiting for fretboard…")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status.setStyleSheet("font-size: 14px; color: #777;")

        layout.addStretch(1)
        layout.addWidget(self._fingered)
        layout.addWidget(self._sounding)
        layout.addWidget(self._capo)
        layout.addStretch(2)
        layout.addWidget(self._status)

    def set_chord(self, fingered: str | None, sounding: str | None = None) -> None:
        self._fingered.setText(fingered or "—")
        if sounding and sounding != fingered:
            self._sounding.setText(f"sounds as {sounding}")
        else:
            self._sounding.setText("")

    def set_capo(self, fret: int | None) -> None:
        if fret is None or fret == 0:
            self._capo.setText("no capo")
        else:
            self._capo.setText(f"capo · fret {fret} (auto)")

    def set_status(self, text: str) -> None:
        self._status.setText(text)
