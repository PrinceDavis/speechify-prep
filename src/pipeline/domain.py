"""Speech dataset concepts shared by the pipeline stages, independent of file I/O."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Cue:
    """A transcript segment timed in seconds from the start of its episode."""

    start: float
    end: float
    text: str
    speaker: str = ""


@dataclass(frozen=True)
class Episode:
    id: str
    path: Path
    cues: tuple[Cue, ...]


@dataclass(frozen=True)
class Metadata:
    """Audio format and length before standardization."""

    sample_rate: int
    channel_count: int
    bytes_per_sample: int
    frame_count: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.sample_rate


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray  # (frame_count,) or (frame_count, channel_count)
    metadata: Metadata


@dataclass(frozen=True)
class AudioSegment:
    """Mono samples positioned in the standardized episode, with an exclusive stop frame."""

    samples: np.ndarray
    start_frame: int
    sample_rate: int

    @property
    def stop_frame(self) -> int:
        return self.start_frame + len(self.samples)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True)
class AudioQualityMeasurements:
    """Measurements of a mono segment before trimming or changing gain."""

    duration_seconds: float
    longest_silence_seconds: float
    clipping_fraction: float
    zero_crossing_rate: float
    rms: float


@dataclass(frozen=True, slots=True)
class ClipCandidate:
    """Keep just enough information to compare a cue with the final winner."""

    episode: str
    cue_index: int
    text: str
    audio_sha256: str
