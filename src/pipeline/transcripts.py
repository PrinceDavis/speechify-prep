"""6. Whitespace-based speech-rate heuristic for English transcripts."""
import math
import unicodedata


def clean_text(text):
    if not isinstance(text, str):
        raise ValueError("invalid_text")
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if not any(c.isalnum() for c in text) or any(
        unicodedata.category(c) in {"Cc", "Cs"} or c == "\ufffd" for c in text
    ):
        raise ValueError("invalid_text")
    return text


def check_transcript(text, seconds, min_wpm=30, max_wpm=350):
    text = clean_text(text)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid_duration")
    wpm = len(text.split()) * 60 / seconds
    if not min_wpm <= wpm <= max_wpm:
        raise ValueError("speech_rate")
    return text
