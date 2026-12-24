"""Choose one clip per exported waveform without reading or writing files."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from .domain import ClipCandidate
from .records import ClipRecord, RejectionRecord


@dataclass(frozen=True)
class SelectedClip:
    """A newly selected winner may displace a previous source of the same audio."""

    replaced: ClipRecord | None


class ClipRegistry:
    """Track candidate identities and winning clips for one dataset build."""

    def __init__(self):
        self._candidates_by_id: dict[str, ClipCandidate] = {}
        self._clips_by_audio_hash: dict[str, ClipRecord] = {}

    def register(
        self, clip: ClipRecord, cue_index: int
    ) -> SelectedClip | Literal["duplicate_id", "keep_existing"]:
        clip_id = clip["id"]
        if clip_id in self._candidates_by_id:
            return "duplicate_id"

        digest = clip["audio_sha256"]
        self._candidates_by_id[clip_id] = ClipCandidate(
            clip["episode"], cue_index, clip["text"], digest
        )
        winner = self._clips_by_audio_hash.get(digest)
        if winner is not None and winner["id"] < clip_id:
            return "keep_existing"

        self._clips_by_audio_hash[digest] = clip
        return SelectedClip(replaced=winner)

    def winning_clips(self) -> list[ClipRecord]:
        return list(self._clips_by_audio_hash.values())

    def duplicate_rejections(self) -> Iterator[RejectionRecord]:
        """Compare transcripts only after all candidates have been registered."""
        for clip_id, candidate in self._candidates_by_id.items():
            winner = self._clips_by_audio_hash[candidate.audio_sha256]
            if clip_id == winner["id"]:
                continue
            reason = "duplicate_audio" if candidate.text == winner["text"] else "conflicting_text"
            yield RejectionRecord(
                episode=candidate.episode, cue=candidate.cue_index, reasons=[reason], detail=None
            )
