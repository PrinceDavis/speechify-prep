import numpy as np
import pytest


def test_sine_wave_sample_count(sine_wave_factory):
    sine_wave = sine_wave_factory(440, 16000, 2.0, 0.5)
    assert isinstance(sine_wave, np.ndarray)
    assert sine_wave.shape == (32000,)


def test_sine_wave_dtype(sine_wave_factory):
    sine_wave = sine_wave_factory(440, 16000, 2.0, 0.5)
    assert sine_wave.dtype == np.float32


def test_sine_wave_amplitude(sine_wave_factory):
    sine_wave = sine_wave_factory(440, 16000, 2.0, 0.5)
    assert np.max(np.abs(sine_wave)) == pytest.approx(0.5, abs=0.001)


def test_sine_wave_frequency(sine_wave_factory):
    sine_wave = sine_wave_factory(440, 16000, 2.0, 0.5)
    duration = 2.0
    wave_without_zero = sine_wave[sine_wave != 0]
    sign_diffs = np.diff(np.sign(wave_without_zero))
    zero_crossing = np.sum(np.abs(sign_diffs) == 2)
    estimated_frequency = zero_crossing / (2.0 * duration)
    assert estimated_frequency == pytest.approx(440, abs=0.5)


@pytest.mark.parametrize("sample_rate", [-1, 0, -16000])
def test_invalid_sample_rate(sine_wave_factory, sample_rate):
    with pytest.raises(ValueError):
        sine_wave_factory(440, sample_rate, 2.0, 0.5)


@pytest.mark.parametrize("duration", [-2.0, -0.5, 0.0])
def test_invalid_duration(sine_wave_factory, duration):
    with pytest.raises(ValueError):
        sine_wave_factory(440, 16000, duration, 0.5)


@pytest.mark.parametrize("amplitude", [-1.0, -0.01, 1.01, 2.0])
def test_invalid_amplitude(sine_wave_factory, amplitude):
    with pytest.raises(ValueError):
        sine_wave_factory(440, 16000, 2.0, amplitude)


@pytest.mark.parametrize("amplitude", [0.0, 0.5, 1.0])
def test_valid_amplitude(sine_wave_factory, amplitude):
    sine_wave = sine_wave_factory(440, 16000, 2.0, amplitude)
    assert np.max(np.abs(sine_wave)) == pytest.approx(amplitude, abs=0.001)


@pytest.mark.parametrize("frequency", [-440, 0, 8000, 8001, 12000])
def test_invalid_frequency(sine_wave_factory, frequency):
    with pytest.raises(ValueError):
        sine_wave_factory(frequency, 16000, 2.0, 0.5)


@pytest.mark.parametrize(
    "case",
    [
        (12000, 48000, 96000),
        (7999, 16000, 32000),
        (440, 16000, 32000),
    ],
)
def test_valid_frequency(sine_wave_factory, case):
    frequency, sample_rate, expected_sample_count = case
    sine_wave = sine_wave_factory(frequency, sample_rate, 2.0, 0.5)
    assert len(sine_wave) == expected_sample_count
