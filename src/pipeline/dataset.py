"""7. Keep source identity separate from duplicate audio detection."""
import hashlib
import json
from pathlib import Path

from .utils.audio import write_wav, encode_pcm16


def stable_id(*parts):
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False), file=out)


def save_clip(root, rows, seen, source, clip, rate):
    key = stable_id(source["episode"], source["start_frame"], source["stop_frame"], rate)
    if key in rows:
        return "duplicate_id"
    # Compare what will actually be saved, even across different episodes.
    data = encode_pcm16(clip).astype("<i2", copy=False).tobytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest in seen:
        return "duplicate_audio" if seen[digest] == source["text"] else "conflicting_text"
    name = f"clips/{key}.wav"
    path = Path(root) / name
    path.parent.mkdir(exist_ok=True)
    write_wav(str(path), clip, rate)
    rows[key] = dict(source, id=key, path=name, sample_rate=rate, frames=len(clip),
                     duration=len(clip)/rate, audio_sha256=digest)
    seen[digest] = source["text"]
    return None
