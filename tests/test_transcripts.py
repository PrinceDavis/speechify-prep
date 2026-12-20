import pytest

from pipeline.transcripts import check_transcript


def test_spacing_and_unicode():
    assert check_transcript("  Cafe\u0301\t today\n", 1) == "Café today"


@pytest.mark.parametrize("bad", [None, "  ", "...", "hello\x00", "bad\ufffd"])
def test_invalid(bad):
    with pytest.raises(ValueError, match="invalid_text"):
        check_transcript(bad, 1)


@pytest.mark.parametrize("seconds", [.1, 10])
def test_unlikely_rate(seconds):
    with pytest.raises(ValueError, match="speech_rate"):
        check_transcript("two words", seconds)
