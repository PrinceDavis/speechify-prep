import numpy as np
import pytest


@pytest.fixture
def sine_wave_factory():
    def sine_wave(frequency, sample_rate, duration, amplitude=1.0):
        t = np.arange(duration * sample_rate) / sample_rate
        return amplitude * np.sin(2 * np.pi * frequency * t)

    return sine_wave
