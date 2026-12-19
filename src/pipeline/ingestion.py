"""1. Read integer PCM without changing its amplitude, channels or rate."""
from dataclasses import dataclass
from pathlib import Path
import struct
import wave

import numpy as np


@dataclass(frozen=True)
class Metadata:
    sample_rate: int
    channels: int
    sample_width: int  # bytes per sample, not per frame
    frames: int

    @property
    def duration(self):
        return self.frames / self.sample_rate


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray  # (frames,) or (frames, channels)
    metadata: Metadata


def decode_pcm(data: bytes, width: int, channels: int) -> np.ndarray:
    if width not in (1, 2, 3, 4) or channels < 1 or len(data) % (width * channels):
        raise ValueError("Invalid PCM format or incomplete frame")
    if width == 3:
        # NumPy has no int24. Assemble the bytes and extend the sign bit.
        b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        raw = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        values = (raw ^ 0x800000) - 0x800000
    else:
        values = np.frombuffer(data, {1: "u1", 2: "<i2", 4: "<i4"}[width])
    return values if channels == 1 else values.reshape(-1, channels)


def _read(path, header_only):
    try:
        with wave.open(str(path), "rb") as wav:
            meta = Metadata(wav.getframerate(), wav.getnchannels(),
                            wav.getsampwidth(), wav.getnframes())
            if meta.frames == 0 or meta.sample_rate <= 0:
                raise ValueError("Empty WAV or invalid rate")
            if header_only:
                return meta
            data = wav.readframes(meta.frames + 1)
            if len(data) != meta.frames * meta.channels * meta.sample_width:
                raise ValueError("Truncated WAV or partial frame")
            return Audio(decode_pcm(data, meta.sample_width, meta.channels), meta)
    except (wave.Error, EOFError, struct.error, RuntimeError) as error:
        raise ValueError(f"Invalid WAV: {path}") from error


def read_metadata(path: str | Path) -> Metadata:
    return _read(path, True)


def read_wav(path: str | Path) -> Audio:
    return _read(path, False)
