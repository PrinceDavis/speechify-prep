"""4. Measure the original standardized mono clip before changing its gain."""

import numpy as np

from .config import DEFAULT_AUDIO_QUALITY_LIMITS, AudioQualityLimits
from .domain import AudioQualityMeasurements, AudioSegment


def validate_audio_quality(
    segment: AudioSegment, limits: AudioQualityLimits = DEFAULT_AUDIO_QUALITY_LIMITS
) -> list[str]:
    """Return every failed quality check on the untrimmed, unnormalized segment."""
    try:
        measurements = measure_audio_quality(segment.samples, segment.sample_rate, limits.quiet)
    except ValueError:
        return ["invalid_audio"]

    quality_violations = {
        "duration": not limits.min_seconds <= measurements.duration_seconds <= limits.max_seconds,
        "long_silence": measurements.longest_silence_seconds > limits.max_silence,
        "clipping": measurements.clipping_fraction > limits.max_clipping,
        "high_zcr": measurements.zero_crossing_rate > limits.max_zcr,
        "low_rms": measurements.rms < limits.min_rms,
    }
    return [reason for reason, violated in quality_violations.items() if violated]


def measure_audio_quality(
    samples: np.ndarray,
    sample_rate: int,
    quiet_threshold: float = DEFAULT_AUDIO_QUALITY_LIMITS.quiet,
) -> AudioQualityMeasurements:
    """Measure the signal without deciding whether to reject it."""
    if sample_rate <= 0 or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Invalid mono samples or rate")

    nonzero_samples = samples[samples != 0]
    zero_crossing_count = np.count_nonzero(np.diff(np.signbit(nonzero_samples)))
    longest_silence_count = longest_silence_sample_count(samples, quiet_threshold)
    return AudioQualityMeasurements(
        duration_seconds=len(samples) / sample_rate,
        longest_silence_seconds=longest_silence_count / sample_rate,
        clipping_fraction=float(np.mean(np.abs(samples) >= 0.999)),
        zero_crossing_rate=zero_crossing_count / max(1, len(samples) - 1),
        rms=rms(samples),
    )


def longest_silence_sample_count(samples: np.ndarray, quiet_threshold: float) -> int:
    is_silent = np.abs(samples) <= quiet_threshold

    # Detect silence even when it touches either end of the recording.
    padded_silence = np.r_[False, is_silent, False]
    transitions = np.diff(padded_silence)
    transition_indices = np.flatnonzero(transitions)

    silence_starts = transition_indices[::2]
    silence_stops = transition_indices[1::2]
    silence_lengths = silence_stops - silence_starts

    return int(silence_lengths.max(initial=0))


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
