import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.config import AudioConfig, SpeechRateLimits, SplitConfig
from pipeline.domain import Cue, Episode
from pipeline.ingestion import read_wav
from pipeline.runner import build, load_episodes, validate_episodes
from pipeline.utils.audio import write_wav
from pipeline.utils.identity import stable_id


def test_validate_episodes_is_lazy(tmp_path):
    first = Episode("a", tmp_path / "a.wav", ())
    second = Episode("b", tmp_path / "b.wav", ())
    source = iter([first, second])
    valid = validate_episodes(source)
    assert next(valid) is first
    assert next(source) is second


@pytest.mark.parametrize("invalid_id", ["", "  ", "a"])
def test_build_rejects_invalid_episode_ids(tmp_path, invalid_id):
    episodes = (Episode(key, tmp_path / "source.wav", ()) for key in ("a", "b", invalid_id))
    output = tmp_path / "dataset"
    with pytest.raises(ValueError, match="distinct nonempty episode IDs"):
        build(episodes, output)
    assert not output.exists()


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
    assert stats["rejection_log_complete"] is True
    assert stats["rejected"] == len(failures) == 5
    assert all(set(r) == {"episode", "cue", "reasons", "detail"} for r in failures)
    assert [r["cue"] for r in failures] == [1, 3, 4, 5, None]
    assert all(r["detail"] is None for r in failures[:-1])
    assert "missing.wav" in failures[-1]["detail"]
    assert [r["reasons"][0] for r in failures] == [
        "low_rms", "duplicate_id", "Timestamp past source end", "invalid_text", "read_error"
    ]
    total_frame_count = 0
    for row in rows:
        audio = read_wav(output/row["path"])
        assert audio.metadata.sample_rate == 16000 and audio.metadata.channel_count == 1
        assert row["source_rate"] == 8000 and row["source_channels"] == 2
        assert row["source_bytes_per_sample"] == 2
        assert row["frames"] == len(audio.samples) == row["stop_frame"]-row["start_frame"]
        assert row["text"] == ("first words" if row["start"] == 0 else "last words")
        # Detect swapped audio even if the manifest looks correct.
        spectrum = np.abs(np.fft.rfft(audio.samples))
        hz = np.argmax(spectrum) / audio.metadata.duration
        assert hz == pytest.approx(440 if row["text"] == "first words" else 880, abs=1)
        total_frame_count += row["frames"]
    assert stats["seconds"] == total_frame_count / 16000


@pytest.mark.parametrize("sample_rate", [0, -1, 16000.5, True])
def test_audio_config_requires_a_positive_integer_sample_rate(sample_rate):
    with pytest.raises(ValueError, match="positive integer"):
        AudioConfig(target_sample_rate=sample_rate)


def test_build_uses_configured_sample_rate_for_the_entire_clip(tmp_path):
    path = tmp_path / "source.wav"
    write_wav(str(path), np.full(8000, 0.25), 8000)
    episode = Episode("one", path, (Cue(0.25, 1.0, "hello"),))
    output = tmp_path / "dataset"
    stats = build([episode], output, audio_config=AudioConfig(target_sample_rate=24000))

    record = json.loads((output / "manifest.jsonl").read_text())
    audio = read_wav(output / record["path"])
    assert record["source_rate"] == 8000
    assert record["sample_rate"] == audio.metadata.sample_rate == 24000
    assert (record["start_frame"], record["stop_frame"]) == (6000, 24000)
    assert record["id"] == stable_id("one", 6000, 24000, 24000)
    assert record["frames"] == audio.metadata.frame_count == 18000
    assert record["duration"] == stats["seconds"] == 0.75


def test_build_saves_trimmed_offsets_clean_text_and_normalized_audio(tmp_path):
    path = tmp_path / "source.wav"
    samples = np.array([0.0] * 5 + [0.25, 0.5, 0.25, 0.0])
    write_wav(str(path), samples, 10)
    episode = Episode("one", path, (Cue(0.4, 0.9, "  Hello  "),))
    output = tmp_path / "dataset"
    build([episode], output, audio_config=AudioConfig(target_sample_rate=10))

    record = json.loads((output / "manifest.jsonl").read_text())
    assert (record["start_frame"], record["stop_frame"]) == (5, 8)
    assert record["text"] == "Hello"
    audio = read_wav(output / record["path"])
    np.testing.assert_allclose(audio.samples / 32768, [0.475, 0.95, 0.475], atol=1 / 32768)


@pytest.mark.parametrize("samples,text,reason", [
    ([0.002] * 10, "hello", "low_rms"),
    ([0.0] * 8 + [0.2] * 2, "hello", "short_after_trim"),
    ([0.0] * 7 + [0.2] * 3, "two words", "speech_rate"),
])
def test_build_checks_quality_before_gain_and_speech_rate_after_trimming(
    tmp_path, samples, text, reason
):
    path = tmp_path / "source.wav"
    write_wav(str(path), np.array(samples), 10)
    episode = Episode("one", path, (Cue(0, 1, text),))
    output = tmp_path / "dataset"
    stats = build([episode], output, audio_config=AudioConfig(target_sample_rate=10))

    assert stats["clips"] == 0
    rejection = json.loads((output / "rejections.jsonl").read_text())
    assert rejection["reasons"] == [reason]


def test_build_applies_custom_speech_rate_limits_to_trimmed_duration(tmp_path):
    path = tmp_path / "source.wav"
    write_wav(str(path), np.array([0.0] * 5 + [0.25] * 5), 10)
    episode = Episode("one", path, (Cue(0, 1, "hello"),))
    output = tmp_path / "dataset"
    # One word in the trimmed half second is 120 WPM, not 60 WPM.
    stats = build(
        [episode],
        output,
        audio_config=AudioConfig(target_sample_rate=10),
        speech_rate_limits=SpeechRateLimits(max_wpm=100),
    )

    assert stats["clips"] == 0 and stats["rejected"] == 1
    rejection = json.loads((output / "rejections.jsonl").read_text())
    assert rejection["reasons"] == ["speech_rate"]


def test_build_applies_split_config_to_winning_clips(tmp_path, sine_wave_factory):
    path = tmp_path / "source.wav"
    tones = [sine_wave_factory(hz, 16000, 1, 0.4) for hz in (220, 440, 660, 880)]
    write_wav(str(path), np.concatenate(tones), 16000)
    cues = tuple(Cue(index, index + 1, "hello", f"speaker-{index}") for index in range(4))
    episode = Episode("one", path, cues)
    config = SplitConfig(group_by="speaker", evaluation_fraction=0.5, seed=17)

    stats = build([episode], tmp_path / "custom", split_config=config)
    assert stats["train"] == stats["eval"] == 2
    assert build([episode], tmp_path / "default")["eval"] == 0
    assert build([episode], tmp_path / "speakers", group_by="speaker")["eval"] == 1


def test_build_rejects_ambiguous_split_configuration(tmp_path):
    with pytest.raises(ValueError, match="either group_by or split_config"):
        build([], tmp_path / "dataset", group_by="speaker", split_config=SplitConfig())


def test_build_processes_episode_before_requesting_next(tmp_path):
    path = tmp_path / "source.wav"
    write_wav(str(path), np.full(16000, 0.25), 16000)

    def episodes():
        yield Episode("one", path, (Cue(0, 1, "hello"),))
        path.unlink()  # The producer can release the recording once iteration resumes.

    assert build(episodes(), tmp_path / "dataset")["clips"] == 1


def test_duplicate_winner_and_rejections_are_independent_of_episode_order(tmp_path, monkeypatch):
    path = tmp_path / "source.wav"
    write_wav(str(path), np.full(16000, 0.25), 16000)
    ids = {name: stable_id(name, 0, 16000, 16000) for name in ("a", "b", "c")}
    winner, middle, last = sorted(ids, key=ids.__getitem__)
    hello = Cue(0, 1, "hello")
    episodes = [
        Episode(last, path, (Cue(0, 1, ""), hello, hello)),
        Episode(middle, path, (Cue(0, 1, "goodbye"),)),
        Episode(winner, path, (hello,)),
    ]
    written_files = []

    def track_write(path, samples, sample_rate):
        written_files.append(Path(path).name)
        write_wav(path, samples, sample_rate)

    monkeypatch.setattr("pipeline.dataset.write_wav", track_write)
    output = tmp_path / "dataset"
    stats = build(iter(episodes), output)
    # Later winners reuse the first WAV instead of writing the same audio again.
    assert written_files == [f"{ids[last]}.wav"]
    written_files.clear()
    # The same decisions can be logged in a different order on rebuild.
    assert build(reversed(episodes), output) == stats
    assert written_files == [f"{ids[winner]}.wav"]
    assert stats["clips"] == 1 and stats["rejected"] == 4
    record = json.loads((output / "manifest.jsonl").read_text())
    assert record["id"] == ids[winner] and record["episode"] == winner
    assert list((output / "clips").iterdir()) == [output / "clips" / f"{ids[winner]}.wav"]
    failures = [json.loads(line) for line in (output / "rejections.jsonl").read_text().splitlines()]
    assert {(r["episode"], r["cue"]): r["reasons"] for r in failures} == {
        (last, 0): ["invalid_text"],
        (last, 1): ["duplicate_audio"],
        (last, 2): ["duplicate_id"],
        (middle, 0): ["conflicting_text"],
    }


def test_rejection_log_follows_processing_order_but_rebuild_ignores_order(tmp_path):
    episodes = [Episode(name, tmp_path / "missing.wav", ()) for name in ("z", "a")]
    output = tmp_path / "dataset"
    stats = build(episodes, output)
    log = output / "rejections.jsonl"
    original = log.read_bytes()
    assert [json.loads(line)["episode"] for line in original.splitlines()] == ["z", "a"]
    assert stats["rejected"] == 2
    assert build(reversed(episodes), output) == stats
    assert log.read_bytes() == original


@pytest.mark.parametrize("change", ["reason", "missing", "repeated", "extra"])
def test_rebuild_refuses_changed_rejection_records(tmp_path, change):
    episodes = [Episode(name, tmp_path / "missing.wav", ()) for name in ("a", "b")]
    output = tmp_path / "dataset"
    build(episodes, output)
    log = output / "rejections.jsonl"
    first, second = log.read_bytes().splitlines(keepends=True)
    changed = {
        "reason": first.replace(b"read_error", b"other_error") + second,
        "missing": first,
        "repeated": first + first,
        "extra": first + second + second,
    }[change]
    log.write_bytes(changed)
    with pytest.raises(FileExistsError, match="Output differs"):
        build(episodes, output)
    assert log.read_bytes() == changed


@pytest.mark.parametrize("failure", ["open", "write", "close"])
def test_log_failure_does_not_stop_processing(tmp_path, monkeypatch, caplog, failure):
    path = tmp_path / "source.wav"
    write_wav(str(path), np.full(16000, 0.25), 16000)
    episodes = [
        Episode("missing", tmp_path / "missing.wav", ()),
        Episode("a", path, (Cue(0, 1, ""), Cue(0, 1, "hello"))),
        Episode("b", path, (Cue(0, 1, "hello"),)),
    ]
    original_open = Path.open

    def open_file(self, mode="r", *args, **kwargs):
        if self.name != "rejections.jsonl" or "w" not in mode:
            return original_open(self, mode, *args, **kwargs)
        if failure == "open":
            raise OSError("log unavailable")
        stream = original_open(self, mode, *args, **kwargs)
        original = getattr(stream, failure)

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise OSError("log unavailable")

        patch.setattr(stream, failure, fail)
        return stream

    output = tmp_path / "dataset"
    healthy = tmp_path / "healthy"
    original_stats = build(episodes, healthy)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_file)
        stats = build(episodes, output)
        assert build(episodes, healthy) == original_stats
    assert stats["clips"] == 1 and stats["rejected"] == 3
    assert stats["rejection_log_complete"] is False
    assert json.loads((output / "stats.json").read_text()) == stats
    assert not (output / "rejections.jsonl").exists()
    assert "log unavailable" in caplog.text
    record = json.loads((output / "manifest.jsonl").read_text())
    assert (output / record["path"]).is_file()
    # A healthy rerun must still respect the original, incomplete snapshot.
    assert build(episodes, output) == stats


def test_clip_write_failure_still_aborts_build(tmp_path, monkeypatch):
    path = tmp_path / "source.wav"
    write_wav(str(path), np.full(16000, 0.25), 16000)
    episode = Episode("one", path, (Cue(0, 1, "hello"),))

    def fail_clip(*args):
        raise OSError("clip unavailable")

    monkeypatch.setattr("pipeline.dataset.write_wav", fail_clip)
    output = tmp_path / "dataset"
    with pytest.raises(OSError, match="clip unavailable"):
        build([episode], output)
    assert not output.exists()


def test_manifest_write_failure_still_aborts_build(tmp_path, monkeypatch):
    def fail_manifest(path, rows):
        if path.name == "manifest.jsonl":
            raise OSError("manifest unavailable")
        return 0

    monkeypatch.setattr("pipeline.runner.write_jsonl", fail_manifest)
    output = tmp_path / "dataset"
    with pytest.raises(OSError, match="manifest unavailable"):
        build([], output)
    assert not output.exists()


def test_relative_paths_and_safe_output(tmp_path):
    file = tmp_path/"input.jsonl"
    file.write_text('{"id":"one","path":"audio.wav","cues":[]}\n')
    ep = next(load_episodes(file))
    assert ep.path == tmp_path/"audio.wav"
    with pytest.raises(FileExistsError):
        build([ep], tmp_path)
    assert file.exists()
