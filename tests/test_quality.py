import numpy as np
import pytest

from pipeline.config import AudioQualityLimits
from pipeline.domain import AudioQualityMeasurements, AudioSegment
from pipeline.quality import (
    longest_silence_sample_count,
    measure_audio_quality,
    rms,
    validate_audio_quality,
)


def test_rms_avoids_integer_overflow():
    assert rms(np.array([-30000, 30000], np.int16)) == 30000


def test_measure_audio_quality():
    samples = np.array([0., 1, 0, 0, -1, 0])
    measurements = measure_audio_quality(samples, sample_rate=10)
    assert isinstance(measurements, AudioQualityMeasurements)
    assert measurements.duration_seconds == 0.6
    assert measurements.longest_silence_seconds == 0.2
    assert measurements.clipping_fraction == 2 / 6
    assert measurements.zero_crossing_rate == 0.2
    assert measurements.rms == pytest.approx((2 / 6) ** 0.5)


@pytest.mark.parametrize("samples,expected_count", [
    ([0.2, -0.3], 0),
    ([0.0, 0.01, -0.01], 3),
    ([0.0, 0.0, 0.5, 0.0, -0.3, 0.0, 0.0, 0.0], 3),
    ([0.0, 0.0, 0.5, 0.0], 2),
])
def test_longest_silence_sample_count(samples, expected_count):
    assert longest_silence_sample_count(np.array(samples), quiet_threshold=0.01) == expected_count


@pytest.mark.parametrize("values,reason", [
    ([], "invalid_audio"), ([np.nan], "invalid_audio"), ([np.inf], "invalid_audio"),
    ([.1], "duration"), ([.1]*301, "duration"), ([0]*12, "long_silence"),
    ([.002]*10, "low_rms"), ([1]*10, "clipping"), ([.1,-.1]*5, "high_zcr"),
])
def test_audio_quality_rejection_reasons(values, reason):
    segment = AudioSegment(np.array(values), start_frame=0, sample_rate=10)
    assert reason in validate_audio_quality(segment)


def test_audio_quality_reports_all_violations_in_order():
    segment = AudioSegment(np.zeros(20), start_frame=0, sample_rate=10)
    assert validate_audio_quality(segment) == ["long_silence", "low_rms"]


def test_custom_limits_do_not_change_defaults():
    segment = AudioSegment(np.full(10, 0.1), start_frame=0, sample_rate=10)
    limits = AudioQualityLimits(min_seconds=2.0)
    assert validate_audio_quality(segment, limits) == ["duration"]
    assert validate_audio_quality(segment) == []
