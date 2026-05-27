from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from .config import default_config
from .ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    cfg = default_config()

    window = MainWindow()
    window.show()

    # Pipeline is wired in vision/pipeline.py (Task #9). For now the window
    # comes up empty so we can verify the shell renders before plugging in
    # capture + CV. Pipeline import is deferred so PyQt-only smoke testing
    # doesn't require OpenCV/MediaPipe to be installed yet.
    try:
        from .vision.pipeline import Pipeline

        pipeline = Pipeline(cfg)
        pipeline.frame_ready.connect(window.on_frame)
        pipeline.chord_ready.connect(window.on_chord)
        pipeline.capo_ready.connect(window.on_capo)
        pipeline.status.connect(window.on_status)
        pipeline.start()
        app.aboutToQuit.connect(pipeline.stop)
    except ImportError as e:
        window.on_status(f"pipeline not available: {e}")

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
