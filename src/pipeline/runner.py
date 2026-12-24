"""9. One episode in memory at a time. Keep the clip and its cue together."""

import filecmp
import json
import logging
import sqlite3
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path

from .config import (
    DEFAULT_AUDIO_CONFIG,
    DEFAULT_AUDIO_QUALITY_LIMITS,
    DEFAULT_SPEECH_RATE_LIMITS,
    DEFAULT_SPLIT_CONFIG,
    AudioConfig,
    AudioQualityLimits,
    GroupBy,
    SpeechRateLimits,
    SplitConfig,
)
from .dataset import build_clip_record, rename_clip, save_clip, write_jsonl
from .deduplication import ClipRegistry
from .domain import Cue, Episode
from .ingestion import read_wav
from .preprocessing import normalize_amplitude, remove_leading_and_trailing_silence
from .quality import validate_audio_quality
from .records import RejectionRecord, build_clip_source_metadata
from .rejections import REJECTION_LOG, RejectionLog
from .segmentation import extract_audio_segment
from .splitting import assign_dataset_splits
from .standardization import standardize
from .transcripts import clean_transcript, validate_speech_rate

logger = logging.getLogger(__name__)


def load_episodes(path):
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            episode = json.loads(line)
            yield Episode(
                episode["id"],
                path.parent / episode["path"],
                tuple(Cue(**cue) for cue in episode["cues"]),
            )


def build(
    episodes,
    output,
    group_by: GroupBy | None = None,
    limits: AudioQualityLimits = DEFAULT_AUDIO_QUALITY_LIMITS,
    *,
    audio_config: AudioConfig = DEFAULT_AUDIO_CONFIG,
    speech_rate_limits: SpeechRateLimits = DEFAULT_SPEECH_RATE_LIMITS,
    split_config: SplitConfig | None = None,
):
    """Publish a complete snapshot. Never overwrite unrelated files."""
    if group_by is not None and split_config is not None:
        raise ValueError("Pass either group_by or split_config, not both")
    if split_config is None:
        split_config = DEFAULT_SPLIT_CONFIG if group_by is None else SplitConfig(group_by=group_by)

    episodes = validate_episodes(episodes)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        stats = _generate(
            episodes,
            root,
            split_config,
            limits,
            speech_rate_limits,
            audio_config.target_sample_rate,
        )
        if output.exists():
            return _verify_existing(root, output, stats)
        root.rename(output)
        return stats


def validate_episodes(episodes: Iterable[Episode]) -> Iterator[Episode]:
    """Yield episodes in input order, rejecting blank or duplicate IDs."""
    seen: set[str] = set()
    for episode in episodes:
        if not episode.id.strip() or episode.id in seen:
            raise ValueError("Expected distinct nonempty episode IDs")
        seen.add(episode.id)
        yield episode


def _generate(
    episodes,
    root,
    split_config: SplitConfig,
    limits: AudioQualityLimits,
    speech_rate_limits: SpeechRateLimits,
    target_sample_rate: int,
):
    registry = ClipRegistry()
    rejected_count = 0
    with RejectionLog(root) as rejection_log:
        for rejection in _process_episodes(
            episodes, root, registry, limits, speech_rate_limits, target_sample_rate
        ):
            rejected_count += 1
            rejection_log.log(rejection)

    records = assign_dataset_splits(registry.winning_clips(), split_config)
    total_frame_count = sum(row["frames"] for row in records)
    stats = {
        "clips": len(records),
        "rejected": rejected_count,
        "seconds": total_frame_count / target_sample_rate,
        "train": sum(row["split"] == "train" for row in records),
        "eval": sum(row["split"] == "eval" for row in records),
        "rejection_log_complete": rejection_log.complete,
    }
    write_jsonl(root / "manifest.jsonl", records)
    (root / "stats.json").write_bytes(_stats_bytes(stats))
    return stats


def _process_episodes(
    episodes: Iterable[Episode],
    root: Path,
    registry: ClipRegistry,
    limits: AudioQualityLimits,
    speech_rate_limits: SpeechRateLimits,
    target_sample_rate: int,
) -> Iterator[RejectionRecord]:
    """Save clips and yield each rejection as soon as its decision is final."""
    for ep in episodes:
        try:
            audio = read_wav(ep.path)
            samples = standardize(audio, target_sample_rate=target_sample_rate)
            meta = audio.metadata
            del audio
        except (OSError, ValueError) as error:
            yield RejectionRecord(
                episode=ep.id, cue=None, reasons=["read_error"], detail=str(error)
            )
            continue
        for index, cue in enumerate(ep.cues):
            try:
                segment = extract_audio_segment(
                    samples, cue, sample_rate=target_sample_rate, source_duration=meta.duration
                )
                rejection_reasons = validate_audio_quality(segment, limits)
                if rejection_reasons:
                    yield RejectionRecord(
                        episode=ep.id, cue=index, reasons=rejection_reasons, detail=None
                    )
                    continue

                trimmed = remove_leading_and_trailing_silence(segment, limits.quiet)
                if trimmed.duration < limits.min_seconds:
                    yield RejectionRecord(
                        episode=ep.id, cue=index, reasons=["short_after_trim"], detail=None
                    )
                    continue

                transcript = clean_transcript(cue.text)
                rejection_reasons = validate_speech_rate(
                    transcript, trimmed.duration, speech_rate_limits
                )
                if rejection_reasons:
                    yield RejectionRecord(
                        episode=ep.id, cue=index, reasons=rejection_reasons, detail=None
                    )
                    continue

                normalized_samples = normalize_amplitude(trimmed.samples, mode="peak")
            except (ValueError, TypeError) as error:
                yield RejectionRecord(episode=ep.id, cue=index, reasons=[str(error)], detail=None)
                continue

            source = build_clip_source_metadata(ep, cue, meta, trimmed, transcript)
            record = build_clip_record(source, normalized_samples, target_sample_rate)

            decision = registry.register(record, cue_index=index)
            if decision == "duplicate_id":
                yield RejectionRecord(
                    episode=ep.id, cue=index, reasons=["duplicate_id"], detail=None
                )
                continue
            if decision == "keep_existing":
                # The final winner determines whether the transcript conflicts.
                continue

            if decision.replaced is None:
                save_clip(root, record, normalized_samples)
            else:
                rename_clip(root, decision.replaced, record)

        # The last segment may still hold a view of the entire episode.
        segment = None
        del samples

    yield from registry.duplicate_rejections()


def _verify_existing(root: Path, output: Path, stats):
    """Reuse a matching snapshot without replacing its diagnostic report."""
    conflict = FileExistsError("Output differs. Choose a new dataset directory.")
    files = {p.relative_to(root) for p in root.rglob("*") if p.is_file()}
    existing = {p.relative_to(output) for p in output.rglob("*") if p.is_file()}
    log = Path(REJECTION_LOG)
    if files - {log} != existing - {log}:
        raise conflict
    for path in files - {log, Path("stats.json")}:
        if not filecmp.cmp(root / path, output / path, shallow=False):
            raise conflict

    # The published log may have succeeded even if this attempt failed, or vice versa.
    saved = (output / "stats.json").read_bytes()
    published = {**stats, "rejection_log_complete": False}
    if saved == _stats_bytes(published):
        logger.warning("Existing dataset has an incomplete rejection log: %s", output)
        return published

    # Older snapshots predate the status flag and always required a complete log.
    legacy = {k: v for k, v in stats.items() if k != "rejection_log_complete"}
    published["rejection_log_complete"] = True
    if log not in existing or saved not in (_stats_bytes(published), _stats_bytes(legacy)):
        raise conflict
    if stats["rejection_log_complete"]:
        try:
            matches = _same_rejections(root / log, output / log)
        except (OSError, sqlite3.Error) as error:
            logger.warning("Could not verify rejection log: %s", error)
        else:
            if not matches:
                raise conflict
    return published


def _same_rejections(generated: Path, existing: Path) -> bool:
    if filecmp.cmp(generated, existing, shallow=False):
        return True

    # Each generated rejection has a unique (episode, cue). Match each line once
    # using a temporary disk-backed index, without loading either log into memory.
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE pending (record BLOB PRIMARY KEY) WITHOUT ROWID")
        with generated.open("rb") as log:
            records = ((line.rstrip(b"\r\n"),) for line in log)
            db.executemany("INSERT INTO pending VALUES (?)", records)
        with existing.open("rb") as log:
            for line in log:
                match = db.execute("DELETE FROM pending WHERE record = ?", (line.rstrip(b"\r\n"),))
                if match.rowcount != 1:
                    return False
        return db.execute("SELECT 1 FROM pending LIMIT 1").fetchone() is None


def _stats_bytes(stats) -> bytes:
    return (json.dumps(stats, indent=2) + "\n").encode("utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes")
    parser.add_argument("output")
    parser.add_argument(
        "--group-by", choices=["episode", "speaker"], default=DEFAULT_SPLIT_CONFIG.group_by
    )
    parser.add_argument(
        "--target-sample-rate",
        type=int,
        default=DEFAULT_AUDIO_CONFIG.target_sample_rate,
        help="Output sample rate in Hz (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        audio_config = AudioConfig(target_sample_rate=args.target_sample_rate)
    except ValueError as error:
        parser.error(str(error))
    episodes = load_episodes(args.episodes)
    stats = build(episodes, args.output, args.group_by, audio_config=audio_config)
    print(stats)
