import pytest


@pytest.fixture
def sine_wave_factory():
    def sine_wave(frequency, sample_rate, duration, amplitude=1.0):
        pass

    return sine_wave
