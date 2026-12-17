import numpy as np


def calculate_duration(samples: np.ndarray, sample_rate: int) -> float:
    return len(samples) / sample_rate


def test_audio_duration():
    samples = np.zeros((16000, 2), dtype=np.int16)
    sample_rate = 16000

    duration = calculate_duration(samples, sample_rate)
    assert duration == 1.0
