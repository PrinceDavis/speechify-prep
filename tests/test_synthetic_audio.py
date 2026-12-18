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
    assert np.max(np.abs(sine_wave)) == pytest.approx(0.5, abs=0.01)
