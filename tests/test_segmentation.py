import numpy as np
import pytest

from pipeline.domain import Cue
from pipeline.segmentation import (
    cue_times_to_frame_indices,
    extract_audio_segment,
    extract_cue_samples,
)


def test_extraction_preserves_position_and_leaves_silent_audio_for_validation():
    samples = np.zeros(10)
    segment = extract_audio_segment(
        samples, Cue(0.4, 1.04, ""), sample_rate=10, source_duration=1.04
    )
    assert (segment.start_frame, segment.stop_frame) == (4, 10)
    assert segment.sample_rate == 10
    assert segment.duration == 0.6
    assert np.shares_memory(segment.samples, samples)
    np.testing.assert_array_equal(segment.samples, samples[4:10])


def test_frame_indices_distinguish_resampling_rounding_from_an_invalid_cue():
    cue = Cue(0, 1.04, "hello")
    indices = cue_times_to_frame_indices(cue, sample_rate=10, frame_count=10, source_duration=1.04)
    assert indices == (0, 10)
    with pytest.raises(ValueError, match="Timestamp past source end"):
        cue_times_to_frame_indices(cue, 10, 10, source_duration=1.03)


def test_shared_half_sample_and_overlap():
    x = np.arange(10)
    a = extract_cue_samples(x, Cue(0, .25, "a"), 10)
    b = extract_cue_samples(x, Cue(.25, 1, "b"), 10)
    assert len(a) == 3
    np.testing.assert_array_equal(np.concatenate([a, b]), x)
    np.testing.assert_array_equal(extract_cue_samples(x, Cue(.2, .4, "c"), 10), [2, 3])
    a[0] = 99
    assert x[0] == 0


@pytest.mark.parametrize("start,end", [(-1, 0), (0, 2), (.5, .2), (0, .01), (0, float("nan"))])
def test_invalid_cue_times(start, end):
    with pytest.raises(ValueError):
        extract_cue_samples(np.zeros(10), Cue(start, end, ""), 10)
