from typing import Literal

import numpy as np


def get_axis(
    audio_signal: np.ndarray, dimension: Literal["time", "channels"]
) -> int | None:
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


def encode_pcm16(waveform: np.ndarray) -> np.ndarray:
    # if waveform.dtype != np.float32:
    #     raise ValueError("Expected a float32 waveform")
    # if waveform.ndim != 1:
    #     raise ValueError("waveform must be a 1D array")
    # current_scale = np.max(np.abs(waveform))
    # if current_scale < 0.0 or current_scale > 1.0:
    #     raise ValueError("Waveform must be between -1.0 and 1.0")

    scale_factor = 32768.0
    pcm_waveform = waveform * scale_factor
    return np.clip(pcm_waveform, -32768, 32767).astype(np.int16)
    return np.array([])
