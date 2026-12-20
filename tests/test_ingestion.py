import wave

import numpy as np
import pytest

from pipeline.ingestion import Metadata, decode_pcm, read_metadata, read_wav


@pytest.mark.parametrize("channels", [1, 2])
def test_known_recording(tmp_path, channels):
    path = tmp_path / "speech.wav"
    expected = np.arange(-4, 4, dtype="<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, 2, 8000, 0, "NONE", ""))
        f.writeframes(expected.tobytes())
    m = read_metadata(path)
    assert m == Metadata(8000, channels, 2, 8 // channels)
    assert m.duration == 8 / channels / 8000
    a = read_wav(path)
    assert a.samples.dtype == np.int16
    np.testing.assert_array_equal(a.samples, expected if channels == 1 else expected.reshape(-1, 2))
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="Truncated"):
        read_wav(path)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_boundaries(width):
    limit = 2 ** (width * 8 - 1)
    values = [0, 128, 255] if width == 1 else [-limit, -1, 0, limit - 1]
    data = b"".join(v.to_bytes(width, "little", signed=width != 1) for v in values)
    np.testing.assert_array_equal(decode_pcm(data, width, 1), values)


def test_invalid(tmp_path):
    path = tmp_path / "bad.wav"
    path.write_bytes(b"not audio")
    with pytest.raises(ValueError):
        read_wav(path)
    with pytest.raises(ValueError):
        decode_pcm(b"abc", 2, 2)
