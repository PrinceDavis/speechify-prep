import wave
from typing import Literal

import numpy as np


def write_wav(path: str, waveform: np.ndarray, sample_rate: int) -> None:
    """Write a waveform to a WAV file"""

    channel_count = 1
    axis = get_axis(waveform, "channels")
    if axis is not None:
        channel_count = waveform.shape[axis]
    pcm = encode_pcm16(waveform)
    serialized_pcm = serialize_pcm16(pcm)
    with wave.open(path, "wb") as wav:
        wav.setnchannels(channel_count)
        wav.setsampwidth(pcm.itemsize)
        wav.setframerate(sample_rate)
        wav.writeframes(serialized_pcm)


def calculate_duration(audio_signal: np.ndarray, sample_rate: int) -> float:
    """Calculate the duration of an audio signal in seconds"""

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    axis = get_axis(audio_signal, "time")
    if axis is None:
        raise ValueError("Cannot calculate duration of audio signal with no time axis")
    return audio_signal.shape[axis] / sample_rate


def encode_pcm16(waveform: np.ndarray) -> np.ndarray:
    """Encode a waveform to PCM16"""
    scale_factor = 32768.0
    pcm_waveform = waveform * scale_factor
    return np.clip(pcm_waveform, -32768, 32767).astype(np.int16)


def serialize_pcm16(pcm: np.ndarray) -> bytes:
    """Serialize a PCM16 waveform to a bytes object"""
    axis = get_axis(pcm, "time")
    if axis is None:
        raise ValueError("Cannot serialize audio signal with no time axis")
    if axis == 1:
        pcm = pcm.T
    return pcm.astype("<i2", copy=False).tobytes()


def get_axis(audio_signal: np.ndarray, dimension: Literal["time", "channels"]) -> int | None:
    if dimension not in ("time", "channels"):
        raise ValueError(f"Invalid dimension: {dimension}")

    if audio_signal.ndim == 1:
        return 0 if dimension == "time" else None

    if audio_signal.ndim != 2:
        raise ValueError("Expected a 1D or 2D audio signal")

    rows, cols = audio_signal.shape

    if rows == cols:
        raise ValueError("Cannot infer axes from equal dimensions")

    if rows == 0 or cols == 0:
        raise ValueError("Cannot infer axes from empty audio")

    time_axis = 0 if rows > cols else 1

    return time_axis if dimension == "time" else 1 - time_axis
