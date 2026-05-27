"""One-time fretboard calibration.

Opens the webcam, lets you click 4 corners of the fretboard, saves them so
the pipeline can run without a trained YOLO model. Use this to validate
the rest of the pipeline (homography, MediaPipe hands, chord inference)
before investing in training data.

Click order:
    1. NUT side, LOW E string  (top-left for a right-handed player)
    2. BODY side, LOW E string (top-right)
    3. BODY side, HIGH e string (bottom-right)
    4. NUT side, HIGH e string  (bottom-left)

Press 'r' to reset, 's' to save, 'q' to quit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "models" / "manual_quad.json"


def main(camera_index: int = 0) -> int:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Failed to open camera index {camera_index}", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    points: list[tuple[int, int]] = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calibrate", on_click)

    print("Click 4 corners: (nut, lowE) → (body, lowE) → (body, highE) → (nut, highE).")
    print("Press 's' to save, 'r' to reset, 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        for i, (x, y) in enumerate(points):
            cv2.circle(frame, (x, y), 6, (0, 220, 120), -1)
            cv2.putText(
                frame, str(i + 1), (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 120), 2,
            )
        if len(points) == 4:
            pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 220, 120), thickness=2)
            cv2.putText(
                frame, "Press 's' to save", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 120), 2,
            )

        cv2.imshow("calibrate", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            points.clear()
        elif key == ord("s") and len(points) == 4:
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUT_PATH.write_text(json.dumps({"quad": points}, indent=2))
            print(f"Saved {OUT_PATH}")
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
