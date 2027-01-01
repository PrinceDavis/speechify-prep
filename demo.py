"""Create two artificial episodes. The labels are illustrative, not speech."""
from pathlib import Path

import numpy as np

from pipeline.dataset import write_jsonl
from pipeline.runner import build, load_episodes
from pipeline.utils.audio import write_wav


def demo(root):
    root.mkdir()
    rows = []
    for index, sample_rate in enumerate([8000, 44100]):
        t = np.arange(sample_rate) / sample_rate
        first = .4 * np.sin(2*np.pi*(220+index*40)*t)
        last = .3 * np.sin(2*np.pi*(440+index*60)*t)
        x = np.concatenate([first, np.zeros_like(t), last])
        name = f"tone-{index}.wav"
        write_wav(str(root/name), x if index == 0 else np.column_stack([x, .8*x]), sample_rate)
        cues = [
            {"start": i, "end": i + 1, "text": text, "speaker": f"s{index}"}
            for i, text in enumerate(["low tone", "silent clip", "high tone"])
        ]
        rows.append({"id": f"episode-{index}", "path": name, "cues": cues})
    file = root/"episodes.jsonl"
    write_jsonl(file, rows)
    print(build(load_episodes(file), root/"dataset"))


if __name__ == "__main__":
    demo(Path("demo-output"))
