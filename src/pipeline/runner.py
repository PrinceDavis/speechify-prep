"""9. One episode in memory at a time. Keep the clip and its cue together."""
from dataclasses import dataclass
from pathlib import Path
import json
import tempfile

from .dataset import save_clip, write_jsonl
from .ingestion import read_wav
from .standardization import standardize
from .segmentation import Cue, bounds
from .quality import Limits, rejection_reasons
from .preprocessing import normalize, trim_edges
from .transcripts import check_transcript
from .splitting import split

RATE = 16000


@dataclass(frozen=True)
class Episode:
    id: str
    path: Path
    cues: tuple[Cue, ...]


def process_cue(ep, cue, samples, meta, root, rows, seen, limits):
    # Validate against source time. A resampled endpoint can differ by half a frame.
    if cue.end > meta.duration:
        raise ValueError("Timestamp past source end")
    first, stop = bounds(Cue(cue.start, min(cue.end, len(samples)/RATE), cue.text),
                         RATE, len(samples))
    x = samples[first:stop]
    reasons = rejection_reasons(x, RATE, limits)
    if reasons:
        return reasons
    trimmed, left, right = trim_edges(x, limits.quiet)
    if len(trimmed)/RATE < limits.min_seconds:
        return ["short_after_trim"]
    text = check_transcript(cue.text, len(trimmed)/RATE)
    source = dict(episode=ep.id, speaker=cue.speaker, text=text, source=str(ep.path),
                  source_rate=meta.sample_rate, source_channels=meta.channels,
                  source_width=meta.sample_width, start=cue.start, end=cue.end,
                  start_frame=first+left, stop_frame=first+right)
    reason = save_clip(root, rows, seen, source, normalize(trimmed), RATE)
    return [reason] if reason else []


def _generate(episodes, root, group_by, limits):
    rows, seen, rejects = {}, {}, []
    for ep in sorted(episodes, key=lambda e: e.id):
        try:
            audio = read_wav(ep.path)
            samples = standardize(audio)
            meta = audio.metadata
            del audio
        except (OSError, ValueError) as error:
            rejects.append(dict(episode=ep.id, reasons=["read_error"], detail=str(error)))
            continue
        for index, cue in enumerate(ep.cues):
            try:
                reasons = process_cue(ep, cue, samples, meta, root, rows, seen, limits)
            except (ValueError, TypeError) as error:
                reasons = [str(error)]
            if reasons:
                rejects.append(dict(episode=ep.id, cue=index, reasons=reasons))
        del samples
    records = split(list(rows.values()), group_by)
    stats = dict(clips=len(records), rejected=len(rejects),
                 seconds=sum(row["frames"] for row in records)/RATE,
                 train=sum(row["split"] == "train" for row in records),
                 eval=sum(row["split"] == "eval" for row in records))
    write_jsonl(root / "manifest.jsonl", records)
    write_jsonl(root / "rejections.jsonl", rejects)
    (root / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def build(episodes, output, group_by="episode", limits=Limits()):
    """Publish a complete snapshot. Never overwrite unrelated files."""
    episodes = list(episodes)
    ids = [ep.id for ep in episodes]
    if len(ids) != len(set(ids)) or any(not i.strip() for i in ids):
        raise ValueError("Expected distinct nonempty episode IDs")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        stats = _generate(episodes, root, group_by, limits)
        if output.exists():
            # Reuse identical artifacts. Refuse to silently replace changed data.
            files = {p.relative_to(root) for p in root.rglob("*") if p.is_file()}
            existing = {p.relative_to(output) for p in output.rglob("*") if p.is_file()}
            if files != existing or any((root/p).read_bytes() != (output/p).read_bytes()
                                        for p in files):
                raise FileExistsError("Output differs. Choose a new dataset directory.")
        else:
            root.rename(output)
        return stats


def load_episodes(path):
    path = Path(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            yield Episode(row["id"], path.parent / row["path"],
                          tuple(Cue(**cue) for cue in row["cues"]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes")
    parser.add_argument("output")
    parser.add_argument("--group-by", choices=["episode", "speaker"], default="episode")
    args = parser.parse_args()
    print(build(load_episodes(args.episodes), args.output, args.group_by))
