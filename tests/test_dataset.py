import json

import numpy as np

from pipeline.dataset import save_clip, stable_id, write_jsonl


def test_identity_vs_content(tmp_path):
    rows, seen = {}, {}
    source = dict(episode="001", start_frame=0, stop_frame=3, text="hello")
    x = np.array([0, .5, -.5])
    def save(**changes):
        return save_clip(tmp_path, rows, seen, source | changes, x, 16000)
    assert save() is None
    assert save() == "duplicate_id"
    assert save(episode="002") == "duplicate_audio"
    assert save(episode="003", text="bye") == "conflicting_text"
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, rows.values())
    assert json.loads(path.read_text())["id"] == stable_id("001", 0, 3, 16000)
    assert len(list(tmp_path.glob("clips/*.wav"))) == 1
