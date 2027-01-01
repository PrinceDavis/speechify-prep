"""2. Scale PCM samples, mix channels to mono, then resample."""

import numpy as np

from .config import DEFAULT_AUDIO_CONFIG
from .domain import Audio


def standardize(audio: Audio, target_sample_rate: int = DEFAULT_AUDIO_CONFIG.target_sample_rate):
    meta = audio.metadata
    samples = scale_pcm(audio.samples, meta.bytes_per_sample)
    samples = to_mono(samples).astype(np.float32)
    return resample(samples, meta.sample_rate, target_sample_rate)


def scale_pcm(samples: np.ndarray, bytes_per_sample: int) -> np.ndarray:
    """Scale integer PCM to floating-point amplitudes without changing the channels."""
    if bytes_per_sample not in (1, 2, 3, 4) or not samples.size:
        raise ValueError("Invalid PCM input")

    bits_per_sample = bytes_per_sample * 8
    scale_factor = 2 ** (bits_per_sample - 1)

    x = samples.astype(np.float64)
    if bits_per_sample == 8:
        # WAV stores 8-bit PCM unsigned, with silence at 128 instead of zero.
        x -= scale_factor

    # Scale by the format's range, not the recording's peak (e.g. PCM16: 16384 → 0.5).
    x /= scale_factor

    return x


def to_mono(samples: np.ndarray, channel_axis: int = 1) -> np.ndarray:
    """Average the channels of each frame, leaving mono samples unchanged."""
    if samples.ndim not in (1, 2) or not samples.size:
        raise ValueError("Expected nonempty mono or multichannel audio")
    if samples.ndim == 1:
        return samples
    return samples.mean(axis=channel_axis)


def resample(
    samples,
    source_sample_rate: int,
    target_sample_rate: int = DEFAULT_AUDIO_CONFIG.target_sample_rate,
):
    """Interpolate with a windowed sinc. Lower the cutoff when downsampling."""
    if min(source_sample_rate, target_sample_rate) <= 0 or samples.ndim != 1 or not samples.size:
        raise ValueError("Expected nonempty mono audio and positive rates")
    if source_sample_rate == target_sample_rate:
        return samples.astype(np.float32, copy=True)
    ratio = target_sample_rate / source_sample_rate
    output_sample_count = max(1, round(len(samples) * ratio))
    cutoff = min(1.0, ratio)
    radius = int(np.ceil(12 / cutoff))
    if radius > 4096:
        raise ValueError("Unsupported rate ratio")
    offsets = np.arange(-radius + 1, radius + 1)
    result = np.empty(output_sample_count, np.float32)
    # Only build a small batch of filter weights at once.
    batch = max(1, 65536 // len(offsets))
    for start in range(0, output_sample_count, batch):
        times = np.arange(start, min(start + batch, output_sample_count)) / ratio
        indices = times.astype(np.int64)[:, None] + offsets
        distance = times[:, None] - indices
        weights = np.sinc(cutoff * distance) * np.sinc(distance / radius)
        values = samples[np.clip(indices, 0, len(samples) - 1)]
        result[start:start + batch] = (values * weights).sum(1) / weights.sum(1)
    return result
