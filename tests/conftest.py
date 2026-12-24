import numpy as np
import pytest

from pipeline.records import ClipRecord


@pytest.fixture
def clip_record_factory():
    def make_clip(
        clip_id: str, *, episode="one", speaker="sam", text="hello", digest="audio"
    ) -> ClipRecord:
        return ClipRecord(
            id=clip_id,
            episode=episode,
            speaker=speaker,
            text=text,
            source=f"{episode}.wav",
            source_rate=16000,
            source_channels=1,
            source_bytes_per_sample=2,
            start=0,
            end=1,
            start_frame=0,
            stop_frame=16000,
            path=f"clips/{clip_id}.wav",
            sample_rate=16000,
            frames=16000,
            duration=1,
            audio_sha256=digest,
        )

    return make_clip


@pytest.fixture
def sine_wave_factory():
    def sine_wave(frequency, sample_rate, duration, amplitude=1.0):
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        if duration <= 0:
            raise ValueError("Duration must be positive")
        if amplitude < 0.0 or amplitude > 1.0:
            raise ValueError("Amplitude must be between 0.0 and 1.0")
        if frequency <= 0 or frequency >= sample_rate / 2:
            raise ValueError("Frequency must be between 0 and sample rate / 2")
        t = np.arange(duration * sample_rate) / sample_rate
        wave = amplitude * np.sin(2 * np.pi * frequency * t)
        return wave.astype(np.float32)

    return sine_wave
