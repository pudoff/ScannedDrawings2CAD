import json

from PIL import Image, ImageDraw

from cad_recovery.cli import main
from cad_recovery.pipeline import run_pipeline


def test_raster_pipeline_never_claims_geometry_recovery(tmp_path):
    source = tmp_path / "scan.png"
    Image.new("RGB", (300, 200), "white").save(source)
    out = tmp_path / "result"
    result = run_pipeline(source, out)
    assert result["status"] == "needs_review"
    assert result["page_count"] == 1
    assert (out / "page-001-source.png").exists()
    assert (out / "page-001.dxf").exists()
    graph = json.loads((out / "page-001-graph.json").read_text(encoding="utf-8"))
    assert graph["primitives"] == []
    assert graph["dimensions"] == []
    assert graph["page"]["model_per_paper"] is None
    assert main(["convert", str(source), "--output", str(out)]) == 1
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["status"] == "needs_review"


def test_failed_input_records_failure_and_cli_returns_nonzero(tmp_path):
    source = tmp_path / "broken.pdf"
    source.write_text("not pdf", encoding="utf-8")
    out = tmp_path / "failed"
    assert main(["convert", str(source), "--output", str(out)]) == 1
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert not (out / "page-001.dxf").exists()


def test_detect_command_keeps_pixel_candidates_separate_from_accepted_geometry(tmp_path):
    source = tmp_path / "drawing.png"
    image = Image.new("L", (400, 300), 255)
    drawing = ImageDraw.Draw(image)
    drawing.ellipse((130, 80, 270, 220), outline=0, width=3)
    image.save(source)
    original = source.read_bytes()
    out = tmp_path / "detected"
    assert main(["detect-geometry", str(source), "--output", str(out), "--no-deskew"]) == 0
    result = json.loads((out / "report.json").read_text(encoding="utf-8"))
    graph = json.loads((out / "page-001-graph.json").read_text(encoding="utf-8"))
    detection = result["pages"][0]["geometry_detection"]
    assert result["status"] == "needs_review"
    assert detection["candidates"]
    assert all(item["classification"] == "unclassified" for item in detection["candidates"])
    assert graph["primitives"] == [] and graph["dimensions"] == []
    assert graph["page"]["model_per_paper"] is None
    assert graph["provenance"]["geometry_detection"]["candidate_count"] == len(detection["candidates"])
    assert detection["pixel_to_paper_mm"] == result["pages"][0]["preprocessing"]["page_mapping"]["processed_pixel_to_paper_mm"]
    assert (out / detection["artifacts"]["preview"]).is_file()
    assert not (out / "page-001.dxf").exists()
    assert source.read_bytes() == original
