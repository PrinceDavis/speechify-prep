import numpy as np

from pipeline.utils.audio import get_axis


def test_get_axis():
    signal = np.array(
        [
            [1, 2, 3, 4, 5],
            [4, 5, 6, 7, 8],
        ]
    )
    assert get_axis(signal, "time") == 1
    assert get_axis(signal, "channels") == 0

    signal = np.array(
        [
            [1, 2],
            [3, 4],
            [5, 6],
            [7, 8],
            [9, 10],
        ]
    )
    assert get_axis(signal, "time") == 0
    assert get_axis(signal, "channels") == 1
