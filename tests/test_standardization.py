import numpy as np
import pytest

from pipeline.domain import Audio, Metadata
from pipeline.standardization import resample, scale_pcm, standardize, to_mono


@pytest.mark.parametrize("bytes_per_sample", [1, 2, 3, 4])
def test_scale_pcm(bytes_per_sample):
    limit = 2 ** (bytes_per_sample * 8 - 1)
    if bytes_per_sample == 1:
        values = np.array([0, 128, 255], np.uint8)
    else:
        values = np.array([-limit, 0, limit - 1])
    scaled = scale_pcm(values, bytes_per_sample)
    np.testing.assert_array_equal(scaled, [-1, 0, 1 - 1 / limit])


def test_scale_pcm_preserves_channels_and_input():
    samples = np.array([[0, 128], [192, 64]], dtype=np.uint8)
    scaled = scale_pcm(samples, bytes_per_sample=1)
    np.testing.assert_array_equal(scaled, [[-1, 0], [0.5, -0.5]])
    np.testing.assert_array_equal(samples, [[0, 128], [192, 64]])


def test_to_mono_only_averages_channels():
    stereo = np.array([[0.5, 0.25], [1.0, -1.0]])
    mono = np.array([0.375, 0.0])
    np.testing.assert_array_equal(to_mono(stereo), mono)
    np.testing.assert_array_equal(to_mono(stereo.T, channel_axis=0), mono)
    np.testing.assert_array_equal(to_mono(mono), mono)


def test_standardize_mixes_before_rounding_to_float32():
    samples = np.array([[2**31 - 1, -(2**31)]], dtype=np.int32)
    audio = Audio(samples, Metadata(16000, 2, 4, 1))
    result = standardize(audio)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [-1 / 2**32])


@pytest.mark.parametrize("sample_rate", [8000, 16000, 44100, 48000])
def test_tone_and_duration(sample_rate):
    x = np.sin(2 * np.pi * 440 * np.arange(sample_rate // 10) / sample_rate)
    y = resample(x, source_sample_rate=sample_rate)
    assert y.shape == (1600,)
    assert y.dtype == np.float32
    expected = np.sin(2*np.pi*440*np.arange(1600)/16000)
    np.testing.assert_allclose(y[40:-40], expected[40:-40], atol=0.002)


def test_downsampling_suppresses_alias():
    x = np.sin(2*np.pi*12000*np.arange(4800)/48000)
    assert np.max(np.abs(resample(x, 48000)[40:-40])) < 0.01
