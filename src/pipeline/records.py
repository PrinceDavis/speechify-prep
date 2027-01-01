"""Dataset record formats and the mapping from audio and transcript data."""

from typing import Literal, TypedDict

from .domain import AudioSegment, Cue, Episode, Metadata


class ClipSource(TypedDict):
    episode: str
    speaker: str
    text: str
    source: str
    source_rate: int
    source_channels: int
    source_bytes_per_sample: int
    start: float
    end: float
    start_frame: int
    stop_frame: int


class ClipRecord(ClipSource):
    id: str
    path: str
    sample_rate: int
    frames: int
    duration: float
    audio_sha256: str


class ManifestRecord(ClipRecord):
    split: Literal["train", "eval"]


class RejectionRecord(TypedDict):
    episode: str
    cue: int | None  # Zero-based cue index, or None for the whole episode.
    reasons: list[str]
    detail: str | None


def build_clip_source_metadata(
    episode: Episode, cue: Cue, metadata: Metadata, trimmed: AudioSegment, transcript: str
) -> ClipSource:
    """Keep the original cue times alongside the frame offsets after removing edge silence."""
    return ClipSource(
        episode=episode.id,
        speaker=cue.speaker,
        text=transcript,
        source=str(episode.path),
        source_rate=metadata.sample_rate,
        source_channels=metadata.channel_count,
        source_bytes_per_sample=metadata.bytes_per_sample,
        start=cue.start,
        end=cue.end,
        start_frame=trimmed.start_frame,
        stop_frame=trimmed.stop_frame,
    )
