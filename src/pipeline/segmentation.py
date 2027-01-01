"""3. Boundaries use decimal seconds and half-open intervals [start, end)."""
import math
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

from .domain import AudioSegment, Cue


def extract_audio_segment(
    samples: np.ndarray, cue: Cue, sample_rate: int, *, source_duration: float | None = None
) -> AudioSegment:
    """Locate the cue and return a view of its audio without changing the samples."""
    frame_start, frame_stop = cue_times_to_frame_indices(
        cue, sample_rate, frame_count=len(samples), source_duration=source_duration
    )
    return AudioSegment(
        samples=samples[frame_start:frame_stop], start_frame=frame_start, sample_rate=sample_rate
    )


def extract_cue_samples(samples, cue, sample_rate):
    """Return an independent copy for callers that only need the waveform."""
    return extract_audio_segment(samples, cue, sample_rate).samples.copy()


def cue_times_to_frame_indices(
    cue: Cue, sample_rate: int, frame_count: int, *, source_duration: float | None = None
) -> tuple[int, int]:
    """Convert cue times in seconds to a start frame and an exclusive stop frame."""
    if sample_rate <= 0 or not all(map(math.isfinite, (cue.start, cue.end))):
        raise ValueError("Invalid timestamp or sample rate")
    audio_duration = frame_count / sample_rate
    end = cue.end
    if source_duration is not None:
        if end > source_duration:
            raise ValueError("Timestamp past source end")
        # Resampling can round a valid source endpoint down by half a frame.
        end = min(end, audio_duration)
    if not 0 <= cue.start < end <= audio_duration:
        raise ValueError("Timestamp outside recording or reversed")
    # Use the same rounding rule on both sides of a shared boundary.
    start_frame = _seconds_to_frame_index(cue.start, sample_rate)
    stop_frame = _seconds_to_frame_index(end, sample_rate)
    if start_frame == stop_frame:
        raise ValueError("Empty segment after rounding")
    return start_frame, stop_frame


def _seconds_to_frame_index(seconds: float, sample_rate: int) -> int:
    decimal_seconds = Decimal(str(seconds))
    frame_position = decimal_seconds * sample_rate
    rounded_position = frame_position.to_integral_value(ROUND_HALF_UP)
    return int(rounded_position)
