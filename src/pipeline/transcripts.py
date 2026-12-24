"""6. Clean transcript text and estimate speech rate from whitespace-separated words."""

import math
import unicodedata

from .config import DEFAULT_SPEECH_RATE_LIMITS, SpeechRateLimits


def clean_transcript(text: object) -> str:
    if not isinstance(text, str):
        raise ValueError("invalid_text")
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if not any(c.isalnum() for c in text) or any(
        unicodedata.category(c) in {"Cc", "Cs"} or c == "\ufffd" for c in text
    ):
        raise ValueError("invalid_text")
    return text


def validate_speech_rate(
    transcript: str,
    duration_seconds: float,
    limits: SpeechRateLimits = DEFAULT_SPEECH_RATE_LIMITS,
) -> list[str]:
    """Return rejection reasons for the transcript at the trimmed audio duration."""
    try:
        words_per_minute = calculate_words_per_minute(transcript, duration_seconds)
    except ValueError:
        return ["invalid_duration"]

    if not limits.min_wpm <= words_per_minute <= limits.max_wpm:
        return ["speech_rate"]
    return []


def calculate_words_per_minute(transcript: str, duration_seconds: float) -> float:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("invalid_duration")
    word_count = len(transcript.split())
    return word_count * 60 / duration_seconds
