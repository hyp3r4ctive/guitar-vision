"""Low-latency microphone capture into a ring buffer.

A `sounddevice.InputStream` runs in its own callback thread; we copy each
chunk into a circular numpy buffer. The audio chord pipeline (which lives
on the Pipeline's worker) reads the most-recent window via
`read_window()` without blocking the audio callback.
"""
from __future__ import annotations

import threading

import numpy as np

from ..config import AudioConfig


class MicStream:
    def __init__(self, cfg: AudioConfig) -> None:
        self._cfg = cfg
        # Buffer holds enough samples for one window plus a bit of slack.
        self._buf = np.zeros(cfg.window_samples * 2, dtype=np.float32)
        self._write = 0
        self._lock = threading.Lock()
        self._stream = None

    def start(self) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            # Mono-mix if stereo, then copy into the ring buffer.
            if indata.ndim > 1 and indata.shape[1] > 1:
                samples = indata.mean(axis=1)
            else:
                samples = indata[:, 0] if indata.ndim > 1 else indata
            with self._lock:
                n = len(samples)
                end = self._write + n
                if end <= len(self._buf):
                    self._buf[self._write:end] = samples
                else:
                    split = len(self._buf) - self._write
                    self._buf[self._write:] = samples[:split]
                    self._buf[: end - len(self._buf)] = samples[split:]
                self._write = end % len(self._buf)

        self._stream = sd.InputStream(
            samplerate=self._cfg.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self._cfg.hop_samples,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def read_window(self) -> np.ndarray:
        """Return the most recent `window_samples` samples as a fresh array."""
        n = self._cfg.window_samples
        with self._lock:
            start = (self._write - n) % len(self._buf)
            if start + n <= len(self._buf):
                return self._buf[start:start + n].copy()
            head = len(self._buf) - start
            out = np.empty(n, dtype=np.float32)
            out[:head] = self._buf[start:]
            out[head:] = self._buf[: n - head]
            return out
