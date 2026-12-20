import numpy as np
import pytest

from pipeline.preprocessing import normalize, trim_edges
from pipeline.quality import rejection_reasons, rms


def test_offsets():
    source = np.array([0, .2, 0, .3, 0, 0])
    clip, first, stop = trim_edges(source)
    assert (first, stop) == (1, 4)
    np.testing.assert_array_equal(clip, [.2, 0, .3])
    assert not np.shares_memory(clip, source)
    assert trim_edges(np.zeros(4))[0].size == 0


def test_gain_and_order():
    x = np.full(10, .002)
    assert "low_rms" in rejection_reasons(x, 10)
    y = normalize(x)
    assert max(y) == pytest.approx(.95)
    assert not rejection_reasons(y, 10)
    assert rms(normalize(x, "rms", .1)) == pytest.approx(.1)
    assert max(normalize(np.eye(10)[0], "rms", .9)) <= 1
    assert not normalize(np.zeros(5)).any()
    assert (x == .002).all()
