import numpy as np


def test_sine_wave_sample_count(sine_wave_factory):
    sine_wave = sine_wave_factory(440, 48000, 2.0, 0.5)
    assert isinstance(sine_wave, np.ndarray)
    assert sine_wave.shape == (230400,)
