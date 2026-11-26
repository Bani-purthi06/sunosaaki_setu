"""Phone audio helpers. Audio is raw 16-bit mono little-endian PCM."""
from __future__ import annotations

import wave
from collections import deque
from pathlib import Path

import numpy as np

SAMPLE_WIDTH = 2
FRAME_MS = 20
# Exotel: outbound chunks are multiples of 320 bytes, at least 3.2 KB, at most 100 KB.
CHUNK_BYTES = 3200


def duration_seconds(pcm: bytes, rate: int) -> float:
    return len(pcm) / (rate * SAMPLE_WIDTH)


def chunks(pcm: bytes, size: int = CHUNK_BYTES):
    """Split audio into equal chunks, padding the last one with silence."""
    for start in range(0, len(pcm), size):
        yield pcm[start:start + size].ljust(size, b"\x00")


def read_wav(path: str | Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != SAMPLE_WIDTH:
            raise ValueError("Use a mono 16-bit WAV file.")
        return handle.readframes(handle.getnframes()), handle.getframerate()


def write_wav(path: str | Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(rate)
        handle.writeframes(pcm)


class UtteranceDetector:
    """Cut the caller's audio into sentences using loudness.

    Simple on purpose. `threshold` must be tuned with real phone calls, because
    background noise differs between phones.
    """

    def __init__(self, rate: int = 8000, threshold: float = 500.0, end_silence_ms: int = 900,
                 min_speech_ms: int = 300, max_ms: int = 20000, pre_roll_ms: int = 200) -> None:
        self.frame_bytes = rate * SAMPLE_WIDTH * FRAME_MS // 1000
        self.threshold = threshold
        self.end_frames = end_silence_ms // FRAME_MS
        self.min_frames = min_speech_ms // FRAME_MS
        self.max_frames = max_ms // FRAME_MS
        self.pre_roll: deque[bytes] = deque(maxlen=pre_roll_ms // FRAME_MS)
        self.pending = b""
        self.reset()

    def reset(self) -> None:
        self.frames: list[bytes] = []
        self.loud = 0
        self.quiet = 0
        self.pre_roll.clear()
        self.pending = b""

    def feed(self, pcm: bytes) -> bytes | None:
        """Add audio. Return one finished utterance, or None if the caller is not done."""
        self.pending += pcm
        while len(self.pending) >= self.frame_bytes:
            frame, self.pending = self.pending[:self.frame_bytes], self.pending[self.frame_bytes:]
            finished = self._add(frame)
            if finished is not None:
                self.reset()
                return finished
        return None

    def _add(self, frame: bytes) -> bytes | None:
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float64)
        is_loud = float(np.sqrt(np.mean(samples ** 2))) >= self.threshold
        if not self.frames:
            if not is_loud:
                self.pre_roll.append(frame)
                return None
            self.frames = list(self.pre_roll)
        self.frames.append(frame)
        self.loud += is_loud
        self.quiet = 0 if is_loud else self.quiet + 1
        if self.quiet < self.end_frames and len(self.frames) < self.max_frames:
            return None
        if self.loud < self.min_frames:  # a click or cough, not a sentence
            self.reset_keep_pending()
            return None
        return b"".join(self.frames)

    def reset_keep_pending(self) -> None:
        pending = self.pending
        self.reset()
        self.pending = pending
