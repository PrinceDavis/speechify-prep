import json

import numpy as np
import pytest

from pipeline.ingestion import read_wav
from pipeline.runner import Cue, Episode, build, load_episodes
from pipeline.utils.audio import write_wav


def test_pipeline(tmp_path, sine_wave_factory):
    output = tmp_path / "dataset"
    path = tmp_path / "source.wav"
    tone = sine_wave_factory(440, 8000, 1, .4)
    last = sine_wave_factory(880, 8000, 1, .4)
    x = np.concatenate([tone, np.zeros_like(tone), last])
    write_wav(str(path), np.stack([x, x]), 8000)
    cues = (Cue(0, 1, "first words"), Cue(1, 2, "drop me"), Cue(2, 3, "last words"),
            Cue(0, 1, "first words"), Cue(2, 4, "past end"), Cue(.1, .8, ""))
    episodes = [Episode("a", path, cues), Episode("b", tmp_path/"missing.wav", ())]
    stats = build(episodes, output)
    assert stats == build(episodes[::-1], output)
    rows = [json.loads(line) for line in (output/"manifest.jsonl").read_text().splitlines()]
    assert {r["text"] for r in rows} == {"first words", "last words"}
    assert stats["clips"] == len(list(output.glob("clips/*.wav"))) == len(rows) == 2
    failures = [json.loads(line) for line in (output/"rejections.jsonl").read_text().splitlines()]
    assert stats["rejected"] == len(failures) == 5
    assert [r["reasons"][0] for r in failures] == [
        "low_rms", "duplicate_id", "Timestamp past source end", "invalid_text", "read_error"
    ]
    frames = 0
    for row in rows:
        audio = read_wav(output/row["path"])
        assert audio.metadata.sample_rate == 16000 and audio.metadata.channels == 1
        assert row["source_rate"] == 8000 and row["source_channels"] == 2
        assert row["frames"] == len(audio.samples) == row["stop_frame"]-row["start_frame"]
        assert row["text"] == ("first words" if row["start"] == 0 else "last words")
        # Detect swapped audio even if the manifest looks correct.
        spectrum = np.abs(np.fft.rfft(audio.samples))
        hz = np.argmax(spectrum) / audio.metadata.duration
        assert hz == pytest.approx(440 if row["text"] == "first words" else 880, abs=1)
        frames += row["frames"]
    assert stats["seconds"] == frames/16000


def test_relative_paths_and_safe_output(tmp_path):
    file = tmp_path/"input.jsonl"
    file.write_text('{"id":"one","path":"audio.wav","cues":[]}\n')
    ep = next(load_episodes(file))
    assert ep.path == tmp_path/"audio.wav"
    with pytest.raises(FileExistsError):
        build([ep], tmp_path)
    assert file.exists()
