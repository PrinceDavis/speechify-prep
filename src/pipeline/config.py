"""Configuration for the speech dataset pipeline."""

from dataclasses import dataclass
from typing import Literal

GroupBy = Literal["speaker", "episode"]


@dataclass(frozen=True)
class AudioConfig:
    """Output audio format shared by all clips in a dataset."""

    target_sample_rate: int = 16_000  # Hz

    def __post_init__(self) -> None:
        sample_rate = self.target_sample_rate
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("Target sample rate must be a positive integer in Hz")


@dataclass(frozen=True)
class AudioQualityLimits:
    min_seconds: float = 0.25
    max_seconds: float = 30
    min_rms: float = 0.005
    max_silence: float = 1.0
    max_clipping: float = 0.01
    max_zcr: float = 0.45
    quiet: float = 0.001


@dataclass(frozen=True)
class SpeechRateLimits:
    """Inclusive words-per-minute range for the trimmed audio."""

    min_wpm: int = 30
    max_wpm: int = 350

    def __post_init__(self) -> None:
        if not 0 <= self.min_wpm <= self.max_wpm:
            raise ValueError("Expected 0 <= min_wpm <= max_wpm")


@dataclass(frozen=True)
class SplitConfig:
    """Assign whole groups, not individual clips, to evaluation."""

    group_by: GroupBy = "episode"
    evaluation_fraction: float = 0.2
    seed: int = 42

    def __post_init__(self) -> None:
        if self.group_by not in ("speaker", "episode"):
            raise ValueError("Expected group_by to be 'speaker' or 'episode'")
        if not 0 < self.evaluation_fraction < 1:
            raise ValueError("Expected evaluation_fraction strictly between 0 and 1")


DEFAULT_AUDIO_CONFIG = AudioConfig()
DEFAULT_AUDIO_QUALITY_LIMITS = AudioQualityLimits()
DEFAULT_SPEECH_RATE_LIMITS = SpeechRateLimits()
DEFAULT_SPLIT_CONFIG = SplitConfig()
