"""3. Boundaries use decimal seconds and half-open intervals [start, end)."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str
    speaker: str = ""


def bounds(cue, rate, frames):
    if rate <= 0 or not all(map(math.isfinite, (cue.start, cue.end))):
        raise ValueError("Invalid timestamp or sample rate")
    if not 0 <= cue.start < cue.end <= frames / rate:
        raise ValueError("Timestamp outside recording or reversed")
    # Use the same rounding rule on both sides of a shared boundary.
    first, stop = (int((Decimal(str(t)) * rate).to_integral_value(ROUND_HALF_UP))
                   for t in (cue.start, cue.end))
    if first == stop:
        raise ValueError("Empty segment after rounding")
    return first, stop


def segment(samples, cue, rate):
    first, stop = bounds(cue, rate, len(samples))
    return samples[first:stop].copy()
