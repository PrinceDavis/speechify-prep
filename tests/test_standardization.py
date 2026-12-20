import numpy as np
import pytest

from pipeline.standardization import resample, to_mono


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_scale(width):
    limit = 2 ** (width * 8 - 1)
    values = np.array([0, 128, 255], np.uint8) if width == 1 else np.array([-limit, 0, limit-1])
    x = to_mono(values, width)
    assert x.dtype == np.float32
    np.testing.assert_allclose(x, [-1, 0, 1 - 1/limit])


def test_mix_without_overflow():
    a = np.array([[30000, 30000], [1, -1]], np.int16)
    for x, axis in [(a, 1), (a.T, 0)]:
        np.testing.assert_allclose(to_mono(x, 2, axis), [30000/32768, 0])


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_tone_and_duration(rate):
    x = np.sin(2*np.pi*440*np.arange(rate//10)/rate)
    y = resample(x, rate)
    assert y.shape == (1600,)
    assert y.dtype == np.float32
    expected = np.sin(2*np.pi*440*np.arange(1600)/16000)
    np.testing.assert_allclose(y[40:-40], expected[40:-40], atol=0.002)


def test_downsampling_suppresses_alias():
    x = np.sin(2*np.pi*12000*np.arange(4800)/48000)
    assert np.max(np.abs(resample(x, 48000)[40:-40])) < 0.01
