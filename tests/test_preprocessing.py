import numpy as np
import pytest

from pipeline.domain import AudioSegment
from pipeline.preprocessing import normalize_amplitude, remove_leading_and_trailing_silence
from pipeline.quality import rms, validate_audio_quality


def test_silence_removal_preserves_internal_pauses_and_cue_offsets():
    source = np.array([0.001, 0.2, 0.0005, 0, 0.3, -0.001, 0])
    segment = AudioSegment(source, start_frame=20, sample_rate=10)
    trimmed = remove_leading_and_trailing_silence(segment, quiet_threshold=0.001)
    assert (trimmed.start_frame, trimmed.stop_frame) == (21, 25)
    assert trimmed.duration == 0.4
    np.testing.assert_array_equal(trimmed.samples, [0.2, 0.0005, 0, 0.3])
    assert not np.shares_memory(trimmed.samples, source)


def test_all_silent_cue_leaves_no_samples():
    segment = AudioSegment(np.zeros(4), start_frame=20, sample_rate=10)
    trimmed = remove_leading_and_trailing_silence(segment)
    assert trimmed.samples.size == 0
    assert (trimmed.start_frame, trimmed.stop_frame) == (20, 20)


def test_amplitude_normalization_can_hide_low_rms():
    samples = np.full(10, 0.002)
    assert "low_rms" in validate_audio_quality(AudioSegment(samples, start_frame=0, sample_rate=10))
    normalized = normalize_amplitude(samples)
    assert max(normalized) == pytest.approx(0.95)
    assert not validate_audio_quality(AudioSegment(normalized, start_frame=0, sample_rate=10))
    assert rms(normalize_amplitude(samples, "rms", 0.1)) == pytest.approx(0.1)
    assert max(normalize_amplitude(np.eye(10)[0], "rms", 0.9)) <= 1
    assert not normalize_amplitude(np.zeros(5)).any()
    assert (samples == 0.002).all()
