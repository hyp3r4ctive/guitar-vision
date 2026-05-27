"""Interactive camera picker.

Lists every DirectShow capture device by name, then shows a live preview
from each candidate OpenCV index in turn. Press SPACE to accept the
current one, N for next, Q to abort. The selected index + name are saved
to models/camera.json so the app uses it from then on.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "models" / "camera.json"


def list_dshow_devices() -> list[str]:
    try:
        from pygrabber.dshow_graph import FilterGraph
    except ImportError:
        return []
    try:
        return list(FilterGraph().get_input_devices())
    except Exception:
        return []


def probe_opencv(max_index: int = 6) -> list[tuple[int, int, str]]:
    """Return list of (opencv_index, backend, label) that actually yield frames."""
    backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
    working: list[tuple[int, int, str]] = []
    for backend_name, backend_id in backends:
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, backend_id)
            if not cap.isOpened():
                continue
            ok, _ = cap.read()
            cap.release()
            if ok:
                working.append((idx, backend_id, backend_name))
    return working


def preview_and_pick(devices: list[str], candidates: list[tuple[int, int, str]]) -> dict | None:
    if not candidates:
        print("No working cameras found.")
        return None

    print("\nDirectShow device names (for reference):")
    for i, name in enumerate(devices):
        print(f"  [{i}] {name}")
    print(
        "\nA preview window will open for each working OpenCV camera.\n"
        "Press SPACE to accept · N for next · Q to abort.\n"
    )

    for idx, backend_id, backend_name in candidates:
        cap = cv2.VideoCapture(idx, backend_id)
        if not cap.isOpened():
            continue
        win = f"Camera idx={idx} backend={backend_name}  (SPACE=accept, N=next, Q=quit)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 800, 600)
        decision = "next"
        while True:
            ok, frame = cap.read()
            if not ok:
                decision = "next"
                break
            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                decision = "accept"
                break
            if key in (ord("n"), ord("N")):
                decision = "next"
                break
            if key in (ord("q"), ord("Q")):
                decision = "quit"
                break
        cap.release()
        cv2.destroyWindow(win)
        if decision == "accept":
            label = devices[idx] if idx < len(devices) else f"OpenCV index {idx}"
            return {"index": idx, "backend": backend_name.lower(), "name": label}
        if decision == "quit":
            return None
    print("Reached end of camera list without a selection.")
    return None


def main() -> int:
    devices = list_dshow_devices()
    candidates = probe_opencv()
    choice = preview_and_pick(devices, candidates)
    if choice is None:
        return 1
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(choice, indent=2))
    print(f"\nSaved {OUT_PATH}: {choice}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
