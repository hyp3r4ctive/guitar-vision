from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


@dataclass
class CameraConfig:
    device_index: int = 0
    # 640x480 is universally native on USB webcams (no software format
    # conversion overhead). The Brio 100 was downscaling 960x540 in
    # software, which tanked FPS.
    width: int = 640
    height: int = 480
    fps: int = 30
    backend: str = "dshow"  # DirectShow on Windows
    # User-selected camera saved by scripts/select_camera.py. Loaded at
    # startup by default_config() so we use the right webcam without
    # editing code.
    selection_path: Path | None = MODELS_DIR / "camera.json"


@dataclass
class FretboardConfig:
    num_frets: int = 22
    num_strings: int = 6
    # Standard tuning, low E to high e. String index 0 = low E.
    tuning_midi: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
    # Hough-based tracker tunables.
    canny_low: int = 40
    canny_high: int = 120
    hough_min_line_len: int = 60
    hough_max_line_gap: int = 8
    # Downsample factor for the Hough pass — line detection doesn't need
    # full webcam resolution. 0.5 = 4× speedup with minimal accuracy loss.
    detect_scale: float = 0.5
    # Redetect the fretboard every N frames. Between redetections we reuse
    # the cached homography. Lower = more responsive, higher = faster.
    redetect_interval: int = 8
    # Frames without a successful detection before falling back to the
    # last known good fretboard (or manual quad if available).
    stale_frame_limit: int = 30
    # Optional manual quad fallback for tough lighting. JSON file with
    # {"quad": [[x,y], ...]} in (nut,lowE), (body,lowE), (body,highE), (nut,highE) order.
    manual_quad_path: Path | None = MODELS_DIR / "manual_quad.json"


@dataclass
class AudioConfig:
    sample_rate: int = 44100
    window_samples: int = 4096
    hop_samples: int = 1024
    # Frequency range for the chromagram. The low E on guitar is ~82 Hz; the
    # high e at fret 22 is ~1175 Hz. Include harmonics up to ~3 kHz for
    # template matching robustness.
    f_min_hz: float = 70.0
    f_max_hz: float = 3000.0
    # Energy below this RMS triggers "silent / no audio" → audio path emits
    # nothing rather than templating against noise.
    silence_rms: float = 0.005
    # Audio chord confidence below this is treated as "no clear chord."
    min_chord_confidence: float = 0.35


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    fretboard: FretboardConfig = field(default_factory=FretboardConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    # When True, draw MediaPipe hand landmarks for debugging.
    debug_landmarks: bool = False
    # When True, log per-frame latency to this CSV for the M2 baseline comparison.
    latency_csv: Path | None = None


def default_config() -> AppConfig:
    cfg = AppConfig()
    _apply_camera_selection(cfg.camera)
    return cfg


def _apply_camera_selection(cam: CameraConfig) -> None:
    """Override device_index/backend from the saved camera picker output."""
    if cam.selection_path is None or not Path(cam.selection_path).exists():
        return
    import json as _json

    try:
        data = _json.loads(Path(cam.selection_path).read_text(encoding="utf-8"))
    except Exception:
        return
    idx = data.get("index")
    backend = data.get("backend")
    if isinstance(idx, int):
        cam.device_index = idx
    if isinstance(backend, str):
        cam.backend = backend


def load_manual_quad(path: Path | None) -> list[tuple[float, float]] | None:
    """Load the saved 4-corner quad from disk, or None if the file isn't there."""
    if path is None or not Path(path).exists():
        return None
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    quad = data.get("quad")
    if not quad or len(quad) != 4:
        return None
    return [(float(x), float(y)) for x, y in quad]
