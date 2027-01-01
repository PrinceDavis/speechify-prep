"""5. Trim edge silence and normalize audio amplitude."""

import numpy as np

from .config import DEFAULT_AUDIO_QUALITY_LIMITS
from .domain import AudioSegment
from .quality import rms


def remove_leading_and_trailing_silence(
    segment: AudioSegment, quiet_threshold: float = DEFAULT_AUDIO_QUALITY_LIMITS.quiet
) -> AudioSegment:
    """Preserve internal pauses and keep frame positions relative to the episode."""
    active_indices = np.flatnonzero(np.abs(segment.samples) > quiet_threshold)
    if active_indices.size:
        start_offset = int(active_indices[0])
        stop_offset = int(active_indices[-1]) + 1
    else:
        start_offset = stop_offset = 0
    return AudioSegment(
        samples=segment.samples[start_offset:stop_offset].copy(),
        start_frame=segment.start_frame + start_offset,
        sample_rate=segment.sample_rate,
    )


def normalize_amplitude(samples, mode="peak", target=0.95):
    if mode not in ("peak", "rms") or not 0 < target <= 1:
        raise ValueError("Invalid normalization policy")
    normalized = samples.astype(np.float64)
    if not np.isfinite(normalized).all():
        raise ValueError("Nonfinite samples")
    peak = np.abs(normalized).max(initial=0)
    if peak:
        level = peak if mode == "peak" else rms(normalized)
        # RMS targets are best effort. Do not clip a high peak to reach one.
        normalized *= min(target / level, 1 / peak)
    return normalized.astype(np.float32)
