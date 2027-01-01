import hashlib
import json
import wave

import numpy as np

from pipeline.dataset import build_clip_record, rename_clip, save_clip, write_jsonl
from pipeline.records import ClipSource
from pipeline.utils.identity import stable_id


def test_source_identity_is_independent_of_exported_audio():
    samples = np.array([0, 0.5, -0.5])
    first = build_clip_record(_source("one"), samples, 16000)
    second = build_clip_record(_source("two"), samples, 16000)
    changed_audio = build_clip_record(_source("one"), -samples, 16000)

    assert first["id"] == stable_id("one", 0, 3, 16000)
    assert first["id"] != second["id"]
    assert first["audio_sha256"] == second["audio_sha256"]
    assert first["id"] == changed_audio["id"]
    assert first["audio_sha256"] != changed_audio["audio_sha256"]


def test_saved_clip_matches_record_and_can_be_renamed(tmp_path):
    samples = np.array([0, 0.5, -0.5])
    previous = build_clip_record(_source("one"), samples, 16000)
    replacement = build_clip_record(_source("two"), samples, 16000)
    save_clip(tmp_path, previous, samples)
    rename_clip(tmp_path, previous, replacement)

    assert not (tmp_path / previous["path"]).exists()
    with wave.open(str(tmp_path / replacement["path"]), "rb") as wav:
        assert wav.getframerate() == replacement["sample_rate"]
        assert wav.getnframes() == replacement["frames"]
        pcm_bytes = wav.readframes(wav.getnframes())
    assert hashlib.sha256(pcm_bytes).hexdigest() == replacement["audio_sha256"]

    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [replacement])
    assert json.loads(path.read_text()) == replacement


def _source(episode: str) -> ClipSource:
    return ClipSource(
        episode=episode, speaker="sam", text="hello", source=f"{episode}.wav",
        source_rate=16000, source_channels=1, source_bytes_per_sample=2,
        start=0, end=3 / 16000, start_frame=0, stop_frame=3,
    )
