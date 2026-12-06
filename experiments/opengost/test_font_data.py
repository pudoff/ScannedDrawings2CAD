import json

import numpy as np
import pytest
from PIL import Image

from .font_data import held_out_labels, label_key, load_fonts, prepare


def test_synthetic_labels_are_disjoint_and_never_use_missing_glyphs(tmp_path):
    output = tmp_path / "dataset"
    prepare(output, train_count=64, val_count=16)
    records = [json.loads(line) for line in (output / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    groups = {name: {label_key(r["text"]) for r in records if r["image"].startswith(name + "/")}
              for name in ("train", "val")}
    assert len(groups["train"]) == 64 and len(groups["val"]) == 16
    assert groups["train"].isdisjoint(groups["val"])
    assert (groups["train"] | groups["val"]).isdisjoint(held_out_labels()[0])
    fonts = {f["file"]: f for f in load_fonts()}
    for record in records:
        assert set(record["text"]) <= fonts[record["font"]]["characters"]
        assert np.any(np.asarray(Image.open(output / record["image"])) < 100)
    with pytest.raises(FileExistsError):
        prepare(output, 1, 1)


def test_generation_is_reproducible(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    prepare(first, 4, 2, seed=7)
    prepare(second, 4, 2, seed=7)
    assert (first / "samples.jsonl").read_bytes() == (second / "samples.jsonl").read_bytes()
    assert (first / "train/000000.png").read_bytes() == (second / "train/000000.png").read_bytes()
