"""Per-frame orchestration: capture → CV → audio fuse → render → emit.

Lives on the capture QThread (via DirectConnection). The audio pipeline
runs on sounddevice's callback thread; we read its latest candidate list
non-blockingly each video frame and fuse with the CV result.
"""
from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QObject, Qt, pyqtSignal

from ..audio.chroma import ChromaExtractor
from ..audio.mic import MicStream
from ..chords.candidate import ChordCandidate
from ..chords.fusion import FusedResult, TemporalFuser
from ..chords.infer_audio import AudioChordInferer
from ..chords.infer_cv import infer_chord
from ..config import AppConfig
from .capo_lines import CapoTracker
from .capture import CaptureThread
from .fingers import map_fingers
from .fretboard_lines import FretboardLineTracker
from .geometry import GuitarGeometry
from .hands import HandTracker
from .homography import Fretboard


class Pipeline(QObject):
    frame_ready = pyqtSignal(np.ndarray)
    chord_ready = pyqtSignal(str, str)   # (fingered, sounding)
    capo_ready = pyqtSignal(int)
    status = pyqtSignal(str)

    def __init__(self, cfg: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self._cfg = cfg

        self._tracker = FretboardLineTracker(cfg.fretboard)
        self._hands = HandTracker()
        self._capo = CapoTracker()
        self._capture = CaptureThread(cfg.camera)
        self._fuser = TemporalFuser()

        # Audio pipeline lives on the sounddevice callback thread.
        self._mic = MicStream(cfg.audio)
        self._chroma = ChromaExtractor(cfg.audio)
        self._audio_inferer = AudioChordInferer()
        self._audio_lock = threading.Lock()
        self._audio_candidates: list[ChordCandidate] = []

        self._capture.frame_ready.connect(self._on_frame, Qt.ConnectionType.DirectConnection)
        self._capture.error.connect(self._on_capture_error, Qt.ConnectionType.QueuedConnection)
        self._capture.info.connect(self.status, Qt.ConnectionType.QueuedConnection)

        self._latency_csv: csv.writer | None = None
        self._latency_file = None
        if cfg.latency_csv is not None:
            self._open_latency_log(cfg.latency_csv)

        # Spawn a daemon thread to refresh audio candidates from the mic.
        self._audio_thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._audio_thread_stop = threading.Event()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        try:
            self._mic.start()
            self._audio_thread.start()
            audio_ok = True
        except Exception as e:
            audio_ok = False
            self.status.emit(f"audio unavailable: {e}")

        self._capture.start()
        if audio_ok:
            self.status.emit("running · CV + audio")

    def stop(self) -> None:
        self._audio_thread_stop.set()
        if self._audio_thread.is_alive():
            self._audio_thread.join(timeout=1.0)
        self._capture.stop()
        self._mic.stop()
        self._hands.close()
        if self._latency_file is not None:
            self._latency_file.close()
            self._latency_file = None

    # ------------------------------------------------------------------ #
    # CV thread: per-frame work
    # ------------------------------------------------------------------ #
    def _on_frame(self, frame_bgr: np.ndarray, capture_ts: float) -> None:
        t0 = time.perf_counter()
        annotated = frame_bgr.copy()

        fretboard: Fretboard | GuitarGeometry | None = self._tracker.track(frame_bgr)
        if fretboard is not None:
            # Clip the on-screen outline to the highest *detected* fret so
            # we don't draw past the body where there are no real frets.
            visible_max = getattr(
                fretboard, "visible_max_fret", self._cfg.fretboard.num_frets
            )
            _draw_fretboard_outline(
                annotated, fretboard, int(visible_max), self._cfg.fretboard.num_strings
            )

        capo_fret = self._capo.update(frame_bgr, fretboard) or 0

        hands = self._hands.process(frame_bgr)
        if self._cfg.debug_landmarks:
            self._hands.draw(annotated, hands)

        cv_candidates: list[ChordCandidate] = []
        if fretboard is not None and hands:
            contacts, _ = map_fingers(hands, fretboard)
            cv_candidates = infer_chord(contacts, capo_fret=capo_fret)
            if cv_candidates and fretboard is not None:
                _draw_finger_dots(annotated, contacts, fretboard)

        with self._audio_lock:
            audio_candidates = list(self._audio_candidates)

        fused = self._fuser.update(cv_candidates, audio_candidates, capo_fret=capo_fret)

        fingered = fused.fingered if fused else None
        sounding = fused.sounding if fused else None
        _draw_chord_label(annotated, fingered, sounding, capo_fret, fused)

        self.frame_ready.emit(annotated)
        self.chord_ready.emit(fingered or "—", sounding or "—")
        self.capo_ready.emit(capo_fret)

        if self._latency_csv is not None:
            self._latency_csv.writerow(
                [
                    f"{capture_ts:.6f}",
                    f"{(time.perf_counter() - t0) * 1000:.2f}",
                    fingered or "",
                    sounding or "",
                    capo_fret,
                    fused.source if fused else "",
                ]
            )

    def _on_capture_error(self, msg: str) -> None:
        self.status.emit(f"capture error: {msg}")

    # ------------------------------------------------------------------ #
    # Audio thread
    # ------------------------------------------------------------------ #
    def _audio_loop(self) -> None:
        # Read at the hop rate. sounddevice runs the buffer fill in its own
        # thread; we just pull the latest window and run the chord inference.
        hop_interval_s = self._cfg.audio.hop_samples / self._cfg.audio.sample_rate
        while not self._audio_thread_stop.is_set():
            try:
                samples = self._mic.read_window()
                chroma, rms = self._chroma(samples)
                candidates: list[ChordCandidate] = []
                if rms >= self._cfg.audio.silence_rms:
                    raw = self._audio_inferer.infer(chroma, top_k=5)
                    candidates = [
                        c for c in raw if c.confidence >= self._cfg.audio.min_chord_confidence
                    ]
                with self._audio_lock:
                    self._audio_candidates = candidates
            except Exception:
                # Audio is best-effort; never let it kill the thread.
                pass
            self._audio_thread_stop.wait(hop_interval_s)

    # ------------------------------------------------------------------ #
    # Misc
    # ------------------------------------------------------------------ #
    def _open_latency_log(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._latency_file = path.open("w", newline="", encoding="utf-8")
        self._latency_csv = csv.writer(self._latency_file)
        self._latency_csv.writerow(
            ["capture_ts_s", "frame_latency_ms", "fingered", "sounding", "capo", "source"]
        )


# ---------------------------------------------------------------------- #
# Drawing helpers
# ---------------------------------------------------------------------- #

def _draw_fretboard_outline(
    frame: np.ndarray, fretboard, num_frets: int, num_strings: int
) -> None:
    corners = fretboard.canonical_to_image(
        np.array(
            [
                [0, 0],
                [num_frets, 0],
                [num_frets, num_strings - 1],
                [0, num_strings - 1],
            ],
            dtype=np.float32,
        )
    )
    pts = corners.astype(int).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 220, 120), thickness=2)


def _draw_finger_dots(frame: np.ndarray, contacts, fretboard) -> None:
    for c in contacts:
        if not c.on_fretboard:
            continue
        fret_center = max(0.0, c.fret - 0.5) if c.fret > 0 else 0.0
        pt = fretboard.canonical_to_image(np.array([[fret_center, c.string]]))[0]
        intensity = int(255 * max(0.0, min(1.0, c.press_confidence)))
        cv2.circle(frame, (int(pt[0]), int(pt[1])), 9, (0, intensity, 255), -1)
        cv2.circle(frame, (int(pt[0]), int(pt[1])), 9, (255, 255, 255), 2)


def _draw_chord_label(
    frame: np.ndarray,
    fingered: str | None,
    sounding: str | None,
    capo_fret: int,
    fused: FusedResult | None,
) -> None:
    h, w = frame.shape[:2]
    box_w, box_h = 280, 110
    pad = 16
    x0, y0 = pad, pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Top line: sounding chord (the one that's actually heard).
    cv2.putText(
        frame,
        sounding or "—",
        (x0 + 16, y0 + 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    # Subline: fingered shape (if different) and source tag.
    sub_bits = []
    if fingered and sounding and fingered != sounding:
        sub_bits.append(f"shape {fingered}")
    if capo_fret > 0:
        sub_bits.append(f"capo {capo_fret}")
    if fused is not None:
        sub_bits.append(fused.source + ("⚠" if fused.conflict else ""))
    if sub_bits:
        cv2.putText(
            frame,
            " · ".join(sub_bits),
            (x0 + 16, y0 + 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 220, 180),
            1,
            cv2.LINE_AA,
        )
