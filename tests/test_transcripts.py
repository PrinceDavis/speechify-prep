import pytest

from pipeline.config import SpeechRateLimits
from pipeline.transcripts import calculate_words_per_minute, clean_transcript, validate_speech_rate


def test_spacing_and_unicode():
    assert clean_transcript("  Cafe\u0301\t today\n") == "Café today"


@pytest.mark.parametrize("bad", [None, "  ", "...", "hello\x00", "bad\ufffd"])
def test_invalid(bad):
    with pytest.raises(ValueError, match="invalid_text"):
        clean_transcript(bad)


def test_calculate_words_per_minute():
    assert calculate_words_per_minute("Hello how are you", 2) == 120


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_invalid_duration(seconds):
    with pytest.raises(ValueError, match="invalid_duration"):
        calculate_words_per_minute("two words", seconds)
    assert validate_speech_rate("two words", seconds) == ["invalid_duration"]


@pytest.mark.parametrize("seconds", [.1, 10])
def test_unlikely_rate(seconds):
    assert validate_speech_rate("two words", seconds) == ["speech_rate"]


def test_default_speech_rate_limits_are_inclusive():
    assert validate_speech_rate("hello", 2) == []  # 30 WPM
    assert validate_speech_rate("one two three four five six seven", 1.2) == []  # 350 WPM


def test_custom_speech_rate_limits_do_not_change_defaults():
    limits = SpeechRateLimits(min_wpm=60, max_wpm=100)
    assert validate_speech_rate("hello", 1, limits) == []
    assert validate_speech_rate("two words", 1, limits) == ["speech_rate"]
    assert validate_speech_rate("two words", 1) == []


@pytest.mark.parametrize("minimum,maximum", [(-1, 100), (100, 90)])
def test_invalid_speech_rate_limits(minimum, maximum):
    with pytest.raises(ValueError, match="min_wpm"):
        SpeechRateLimits(min_wpm=minimum, max_wpm=maximum)
