"""1. Read integer PCM without changing its amplitude, channels or rate."""

import struct
import wave
from pathlib import Path
from typing import Literal, overload

import numpy as np

from .domain import Audio, Metadata


def read_wav(path: str | Path) -> Audio:
    return _read(path, header_only=False)


def read_metadata(path: str | Path) -> Metadata:
    return _read(path, header_only=True)


def decode_pcm(data: bytes, bytes_per_sample: int, channel_count: int) -> np.ndarray:
    if (
        bytes_per_sample not in (1, 2, 3, 4)
        or channel_count < 1
        or len(data) % (bytes_per_sample * channel_count)
    ):
        raise ValueError("Invalid PCM format or incomplete frame")
    if bytes_per_sample == 3:
        # NumPy has no int24. Assemble the bytes and extend the sign bit.
        b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        raw = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        values = (raw ^ 0x800000) - 0x800000
    else:
        values = np.frombuffer(data, {1: "u1", 2: "<i2", 4: "<i4"}[bytes_per_sample])
    return values if channel_count == 1 else values.reshape(-1, channel_count)


@overload
def _read(path: str | Path, header_only: Literal[True]) -> Metadata: ...


@overload
def _read(path: str | Path, header_only: Literal[False]) -> Audio: ...


def _read(path: str | Path, header_only: bool) -> Metadata | Audio:
    try:
        with wave.open(str(path), "rb") as wav:
            meta = Metadata(
                sample_rate=wav.getframerate(),
                channel_count=wav.getnchannels(),
                bytes_per_sample=wav.getsampwidth(),
                frame_count=wav.getnframes(),
            )
            if meta.frame_count == 0 or meta.sample_rate <= 0:
                raise ValueError("Empty WAV or invalid rate")
            if header_only:
                return meta
            data = wav.readframes(meta.frame_count + 1)
            expected_bytes = meta.frame_count * meta.channel_count * meta.bytes_per_sample
            if len(data) != expected_bytes:
                raise ValueError("Truncated WAV or partial frame")
            return Audio(decode_pcm(data, meta.bytes_per_sample, meta.channel_count), meta)
    except (wave.Error, EOFError, struct.error, RuntimeError) as error:
        raise ValueError(f"Invalid WAV: {path}") from error
