import numpy as np
import pytest


@pytest.fixture
def sine_wave_factory():
    def sine_wave(frequency, sample_rate, duration, amplitude=1.0):
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        if duration <= 0:
            raise ValueError("Duration must be positive")
        t = np.arange(duration * sample_rate) / sample_rate
        wave = amplitude * np.sin(2 * np.pi * frequency * t)
        return wave.astype(np.float32)

    return sine_wave
