"""2. Convert PCM to mono before resampling. Preserve the source time scale."""
import numpy as np

from .ingestion import Audio


def to_mono(samples, width, channel_axis=1):
    if width not in (1, 2, 3, 4) or samples.ndim not in (1, 2) or not samples.size:
        raise ValueError("Invalid PCM input")
    # Widen before subtracting the unsigned midpoint or combining channels.
    x = samples.astype(np.float64)
    if width == 1:
        x -= 128
    x /= 2 ** (8 * width - 1)
    if x.ndim == 2:
        x = x.mean(axis=channel_axis)
    return x.astype(np.float32)


def resample(x, source_rate, target_rate=16000):
    """Interpolate with a windowed sinc. Lower the cutoff when downsampling."""
    if min(source_rate, target_rate) <= 0 or x.ndim != 1 or not x.size:
        raise ValueError("Expected nonempty mono audio and positive rates")
    if source_rate == target_rate:
        return x.astype(np.float32, copy=True)
    ratio = target_rate / source_rate
    count = max(1, round(len(x) * ratio))
    cutoff = min(1.0, ratio)
    radius = int(np.ceil(12 / cutoff))
    if radius > 4096:
        raise ValueError("Unsupported rate ratio")
    offsets = np.arange(-radius + 1, radius + 1)
    result = np.empty(count, np.float32)
    # Only build a small batch of filter weights at once.
    batch = max(1, 65536 // len(offsets))
    for start in range(0, count, batch):
        times = np.arange(start, min(start + batch, count)) / ratio
        indices = times.astype(np.int64)[:, None] + offsets
        distance = times[:, None] - indices
        weights = np.sinc(cutoff * distance) * np.sinc(distance / radius)
        values = x[np.clip(indices, 0, len(x) - 1)]
        result[start:start + batch] = (values * weights).sum(1) / weights.sum(1)
    return result


def standardize(audio: Audio, rate=16000):
    meta = audio.metadata
    return resample(to_mono(audio.samples, meta.sample_width), meta.sample_rate, rate)
