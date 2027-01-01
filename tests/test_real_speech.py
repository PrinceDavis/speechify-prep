"""Optional public reference recording. No network calls during tests."""
import os

import pytest

from pipeline.domain import Metadata
from pipeline.ingestion import read_wav
from pipeline.quality import measure_audio_quality
from pipeline.standardization import standardize


@pytest.mark.skipif(not os.getenv("ENGLISH_WAV"), reason="See README for the reference WAV")
def test_reference_speech():
    audio = read_wav(os.environ["ENGLISH_WAV"])
    assert audio.metadata == Metadata(44100, 1, 2, 121052)
    result = standardize(audio)
    assert len(result) == 43919
    assert abs(len(result)/16000 - audio.metadata.duration) <= .5/16000
    assert 0.05 < measure_audio_quality(result, 16000).rms < 0.08
