import numpy as np
import pytest

from pipeline.segmentation import Cue, segment


def test_shared_half_sample_and_overlap():
    x = np.arange(10)
    a = segment(x, Cue(0, .25, "a"), 10)
    b = segment(x, Cue(.25, 1, "b"), 10)
    assert len(a) == 3
    np.testing.assert_array_equal(np.concatenate([a, b]), x)
    np.testing.assert_array_equal(segment(x, Cue(.2, .4, "c"), 10), [2, 3])
    a[0] = 99
    assert x[0] == 0


@pytest.mark.parametrize("start,end", [(-1, 0), (0, 2), (.5, .2), (0, .01), (0, float("nan"))])
def test_bad_bounds(start, end):
    with pytest.raises(ValueError):
        segment(np.zeros(10), Cue(start, end, ""), 10)
