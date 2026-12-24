import wave

import numpy as np
import pytest

from pipeline.domain import Metadata
from pipeline.ingestion import decode_pcm, read_metadata, read_wav


@pytest.mark.parametrize("channel_count", [1, 2])
def test_known_recording(tmp_path, channel_count):
    path = tmp_path / "speech.wav"
    expected = np.arange(-4, 4, dtype="<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((channel_count, 2, 8000, 0, "NONE", ""))
        f.writeframes(expected.tobytes())
    m = read_metadata(path)
    frame_count = len(expected) // channel_count
    assert m == Metadata(
        sample_rate=8000, channel_count=channel_count, bytes_per_sample=2, frame_count=frame_count
    )
    assert m.duration == frame_count / 8000
    a = read_wav(path)
    assert a.samples.dtype == np.int16
    np.testing.assert_array_equal(
        a.samples, expected if channel_count == 1 else expected.reshape(-1, 2)
    )
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="Truncated"):
        read_wav(path)


@pytest.mark.parametrize("bytes_per_sample", [1, 2, 3, 4])
def test_pcm_boundaries(bytes_per_sample):
    limit = 2 ** (bytes_per_sample * 8 - 1)
    values = [0, 128, 255] if bytes_per_sample == 1 else [-limit, -1, 0, limit - 1]
    data = b"".join(
        v.to_bytes(bytes_per_sample, "little", signed=bytes_per_sample != 1) for v in values
    )
    decoded = decode_pcm(data, bytes_per_sample=bytes_per_sample, channel_count=1)
    np.testing.assert_array_equal(decoded, values)


def test_invalid(tmp_path):
    path = tmp_path / "bad.wav"
    path.write_bytes(b"not audio")
    with pytest.raises(ValueError):
        read_wav(path)
    with pytest.raises(ValueError):
        decode_pcm(b"abc", 2, 2)
