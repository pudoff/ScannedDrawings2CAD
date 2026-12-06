import json

import pytest

from .font_data import prepare, verify_dataset
from .qualify import compare, revision


def test_manifest_rejects_modified_pixels_and_labels(tmp_path):
    data = tmp_path / "data"
    prepare(data, 4, 2, seed=7)
    verify_dataset(data)
    image = data / "train/000000.png"
    original = image.read_bytes()
    image.write_bytes(original + b"tamper")
    with pytest.raises(ValueError, match="Image or label"):
        verify_dataset(data)
    image.write_bytes(original)
    labels = data / "train.txt"
    labels.write_bytes(labels.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="Label checksum"):
        verify_dataset(data)


def test_new_outputs_use_lf_and_pin_each_image(tmp_path):
    prepare(tmp_path / "data", 4, 2, seed=7)
    data = tmp_path / "data"
    for name in ("train.txt", "val.txt", "samples.jsonl", "manifest.json"):
        assert b"\r" not in (data / name).read_bytes()
    records = [json.loads(r) for r in (data / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 6 and all(r["sha256"] and r["bytes"] > 0 for r in records)


def test_revision_accounts_for_all_rows_without_rewriting_history():
    rev = revision()
    rows = {r["csv_line"]: r for r in rev["records"]}
    assert len(rows) == 180
    assert sum(r["originally_included"] for r in rows.values()) == 159
    assert rows[160]["original"] == "Инв. № ду6л."
    assert rows[160]["expected"] == "Инв. № дубл."
    assert rows[159]["expected"] is None
    assert rows[23]["expected"] == "Нач. отдела"
    assert rows[126]["expected"] == "Масшт."


def test_pairing_rejects_different_sources_and_keeps_raw_predictions():
    old = [{"id": "x", "expected": "M10", "actual": "M10", "source_sha256": "a", "readings": []}]
    new = [{**old[0], "actual": "М10"}]
    result = compare(old, new)
    assert result["baseline"]["exact"] == 1 and result["candidate"]["exact"] == 0
    assert len(result["losses"]) == 1
    new[0]["source_sha256"] = "b"
    with pytest.raises(ValueError, match="inputs differ"):
        compare(old, new)
