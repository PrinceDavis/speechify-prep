"""7. Build clip records and persist the selected recordings."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .records import ClipRecord, ClipSource
from .utils.audio import encode_pcm16, write_wav
from .utils.identity import stable_id


def build_clip_record(
    source: ClipSource, normalized_samples: np.ndarray, sample_rate: int
) -> ClipRecord:
    """Identify the source location separately from the exported PCM16 waveform."""
    clip_id = stable_id(source["episode"], source["start_frame"], source["stop_frame"], sample_rate)
    pcm_bytes = encode_pcm16(normalized_samples).astype("<i2", copy=False).tobytes()
    frame_count = len(normalized_samples)
    return ClipRecord(
        **source,
        id=clip_id,
        path=f"clips/{clip_id}.wav",
        sample_rate=sample_rate,
        frames=frame_count,
        duration=frame_count / sample_rate,
        audio_sha256=hashlib.sha256(pcm_bytes).hexdigest(),
    )


def save_clip(root: Path, record: ClipRecord, normalized_samples: np.ndarray) -> None:
    """Write a newly selected waveform to its dataset path."""
    path = root / record["path"]
    path.parent.mkdir(exist_ok=True)
    write_wav(str(path), normalized_samples, record["sample_rate"])


def rename_clip(root: Path, previous: ClipRecord, replacement: ClipRecord) -> None:
    """Reuse the existing WAV when a different source wins for the same waveform."""
    (root / previous["path"]).rename(root / replacement["path"])


def write_jsonl(path, rows) -> int:
    """Stream rows to disk and return the number written."""
    count = 0
    with Path(path).open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False), file=out)
            count += 1
    return count
