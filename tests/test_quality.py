import numpy as np
import pytest

from pipeline.quality import measure, rejection_reasons, rms


def test_measure():
    assert rms(np.array([-30000, 30000], np.int16)) == 30000
    m = measure(np.array([0., 1, 0, 0, -1, 0]), 10)
    assert m["zcr"] == .2
    assert m["silence"] == .2
    assert m["clipping"] == 2/6


@pytest.mark.parametrize("values,reason", [
    ([], "invalid_audio"), ([np.nan], "invalid_audio"), ([np.inf], "invalid_audio"),
    ([.1], "duration"), ([.1]*301, "duration"), ([0]*12, "long_silence"),
    ([.002]*10, "low_rms"), ([1]*10, "clipping"), ([.1,-.1]*5, "high_zcr"),
])
def test_reasons(values, reason):
    assert reason in rejection_reasons(np.array(values), 10)
