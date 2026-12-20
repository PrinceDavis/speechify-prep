import os
import wave

import numpy as np
import pytest

from pipeline.utils.audio import (
    calculate_duration,
    encode_pcm16,
    get_axis,
    serialize_pcm16,
    write_wav,
)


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


@pytest.mark.parametrize(
    "case",
    [
        (np.array([-1.0], dtype=np.float32), np.array([-32768], dtype=np.int16)),
        (np.array([-0.75], dtype=np.float32), np.array([-24576], dtype=np.int16)),
        (np.array([-0.5], dtype=np.float32), np.array([-16384], dtype=np.int16)),
        (np.array([0.0], dtype=np.float32), np.array([0], dtype=np.int16)),
        (np.array([0.5], dtype=np.float32), np.array([16384], dtype=np.int16)),
        (np.array([0.75], dtype=np.float32), np.array([24576], dtype=np.int16)),
        (np.array([1.0], dtype=np.float32), np.array([32767], dtype=np.int16)),
    ],
)
def test_encode_pcm16(case):
    waveform, expected = case
    encoded = encode_pcm16(waveform)
    np.testing.assert_array_equal(encoded, expected)
    assert encoded.dtype == np.int16


def test_encoding_pcm16_preserves_original_waveform():
    waveform = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
    original_waveform = waveform.copy()
    encode_pcm16(waveform)
    np.testing.assert_array_equal(waveform, original_waveform)


@pytest.mark.parametrize(
    "cases",
    [
        (np.zeros(32000, dtype=np.int16), 16000, 2.0),
        (np.zeros((32000, 2), dtype=np.int16), 16000, 2.0),
        (np.zeros((2, 32000), dtype=np.int16), 16000, 2.0),
        (np.zeros(8000, dtype=np.int16), 16000, 0.5),
        (np.zeros((48000, 2), dtype=np.int16), 48000, 1.0),
    ],
)
def test_calculate_duration(cases):
    audio_signal, sample_rate, expected = cases
    duration = calculate_duration(audio_signal, sample_rate)
    assert pytest.approx(duration) == expected


@pytest.mark.parametrize(
    "pcm, expected",
    [
        (
            np.array([1, 2, 3], dtype=np.int16),
            bytes([1, 0, 2, 0, 3, 0]),
        ),
        (
            np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int16),
            bytes([1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]),
        ),
        (
            np.array([[1, 3, 5], [2, 4, 6]], dtype=np.int16),
            bytes([1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]),
        ),
    ],
    ids=["mono", "stereo_channel_last", "stereo_channel_first"],
)
def test_serialize_pcm16(pcm, expected):
    result = serialize_pcm16(pcm)

    assert isinstance(result, bytes)
    assert len(result) == pcm.nbytes
    assert result == expected


def test_write_mono_wav(tmp_path, sine_wave_factory):
    sample_rate = 16000
    waveform = sine_wave_factory(
        frequency=440, sample_rate=sample_rate, duration=2.0, amplitude=0.5
    )
    path = str(tmp_path / "test.wav")

    write_wav(path, waveform, sample_rate)

    assert os.path.exists(path)
    with wave.open(path, "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == sample_rate
        assert wav.getnframes() == 32000


@pytest.mark.parametrize("axis", [0, 1], ids=["channel_first", "channel_last"])
def test_write_stereo_wav(tmp_path, sine_wave_factory, axis):
    sample_rate = 16000
    duration = 2.0
    left = sine_wave_factory(440, sample_rate, duration, 0.5)
    right = sine_wave_factory(880, sample_rate, duration, 0.5)
    waveform = np.stack([left, right], axis=axis)
    path = str(tmp_path / "stereo.wav")

    write_wav(path, waveform, sample_rate)

    assert os.path.exists(path)
    with wave.open(path, "rb") as wav:
        assert wav.getnchannels() == 2
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == sample_rate
        assert wav.getnframes() == 32000
