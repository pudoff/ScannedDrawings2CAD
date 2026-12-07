import math

import ezdxf
import pytest

from cad_recovery.exporter import export_dxf
from cad_recovery.schema import (
    Arc, Circle, Dimension, DrawingGraph, Line, Page, Polyline, Source, Text,
    TitleBlock, TitleField,
)


def graph_with_geometry(scale=5, coordinate_space="paper_mm"):
    graph = DrawingGraph(
        source=Source(path="drawing.pdf", sha256="0" * 64, page_index=0, method="test"),
        page=Page(width_mm=210, height_mm=297, size_source="user", kind="vector",
                  model_per_paper=scale, scale_source="verified title block" if scale else None),
        coordinate_space=coordinate_space,
        primitives=[
            Line(id="line", source_ref="test", start=(10, 20), end=(30, 20)),
            Circle(id="circle", source_ref="test", center=(50, 50), radius=4),
            Arc(id="arc", source_ref="test", center=(70, 70), radius=6, start_angle_deg=0, end_angle_deg=90),
            Polyline(id="poly", source_ref="test", points=[(80, 80), (90, 80), (90, 90)], closed=True,
                     layer="AXIS", line_type="CENTER"),
        ],
        texts=[Text(id="text", source_ref="test", raw="Сталь Ø20", position=(10, 10), height_mm=2.5)],
        title_block=TitleBlock(**{name: TitleField(value=name, source_ref="test", status="verified")
                                  for name in ("name", "document_number", "material", "authors")}),
    )
    return graph


def add_dimensions(graph, factor=5):
    graph.dimensions = [
        Dimension(id="length", kind="linear", nominal=20 * factor, raw_text=str(20 * factor),
                  points=[(10, 20), (30, 20)], placement=(10, 30), measured_entity_ids=["line"],
                  source_ref="test", status="accepted"),
        Dimension(id="diameter", kind="diameter", nominal=8 * factor, raw_text="Ø40",
                  points=[(50, 50), (54, 50)], placement=(60, 50), measured_entity_ids=["circle"],
                  source_ref="test", status="accepted"),
        Dimension(id="radius", kind="radius", nominal=6 * factor, raw_text="R30",
                  points=[(70, 70), (76, 70)], placement=(80, 70), measured_entity_ids=["arc"],
                  source_ref="test", status="accepted"),
    ]


def test_scale_layout_native_dimensions_and_utf8_roundtrip(tmp_path):
    graph = graph_with_geometry()
    add_dimensions(graph)
    before = graph.model_dump(mode="json")
    path = tmp_path / "drawing.dxf"
    report = export_dxf(graph, path)
    assert report["status"] == "succeeded", report
    assert report["audit"] == {"readable": True, "errors": [], "fixes": [], "cad_application_checked": False}
    assert graph.model_dump(mode="json") == before
    assert "Сталь Ø20" in path.read_text(encoding="utf-8")
    saved = ezdxf.readfile(path)
    assert saved.dxfversion == "AC1021"
    assert saved.header["$INSUNITS"] == 4
    assert all(name in saved.layers for name in ("MAIN", "THIN", "AXIS", "DIMS", "TEXT"))
    assert "CENTER" in saved.linetypes and "HIDDEN" in saved.linetypes
    line = saved.modelspace().query("LINE").first
    assert tuple(line.dxf.start) == pytest.approx((50, 100, 0))
    assert tuple(line.dxf.end) == pytest.approx((150, 100, 0))
    assert saved.modelspace().query("CIRCLE").first.dxf.radius == 20
    assert saved.modelspace().query("ARC").first.dxf.radius == 30
    assert saved.modelspace().query("LWPOLYLINE").first.closed
    assert saved.modelspace().query("TEXT").first.dxf.height == 12.5
    dimensions = list(saved.modelspace().query("DIMENSION"))
    assert len(dimensions) == 3
    assert {d.dimtype for d in dimensions} == {0, 3, 4}
    assert [d.get_measurement() for d in dimensions] == pytest.approx([100, 40, 30])
    assert all(d.dxf.text == "<>" and d.dxf.geometry in saved.blocks for d in dimensions)
    assert all(d.override().get("dimlfac", 1) == 1 for d in dimensions)
    sheet = saved.layouts.get("Sheet")
    assert sheet.dxf_layout.dxf.paper_width == 210
    assert sheet.dxf_layout.dxf.paper_height == 297
    assert sheet.dxf_layout.dxf.plot_paper_units == 1
    viewport = next(v for v in sheet.query("VIEWPORT") if v.dxf.id > 1)
    assert viewport.dxf.height == 297
    assert viewport.dxf.width == 210
    assert viewport.dxf.view_height == 1485
    assert tuple(viewport.dxf.view_center_point) == pytest.approx((525, 742.5, 0))


@pytest.mark.parametrize("kind", ["nominal", "anchors"])
def test_contradictory_dimensions_are_omitted(tmp_path, kind):
    graph = graph_with_geometry()
    add_dimensions(graph)
    if kind == "nominal":
        graph.dimensions[0].nominal = 999
    else:
        graph.dimensions[0].points = [(0, 0), (20, 0)]
    report = export_dxf(graph, tmp_path / "bad.dxf")
    assert report["status"] == "needs_review"
    assert report["counts"]["dimensions"] == 2
    assert report["counts"]["dimensions_skipped"] == 1
    assert report["errors"][0]["code"] == ("dimension_nominal_mismatch" if kind == "nominal" else "dimension_anchor_mismatch")
    assert len(ezdxf.readfile(tmp_path / "bad.dxf").modelspace().query("DIMENSION")) == 2


def test_radius_anchor_must_match_referenced_circle(tmp_path):
    graph = graph_with_geometry()
    add_dimensions(graph)
    graph.dimensions[1].points = [(0, 0), (4, 0)]
    report = export_dxf(graph, tmp_path / "bad-circle.dxf")
    assert report["status"] == "needs_review"
    assert report["errors"][0]["code"] == "dimension_anchor_mismatch"


def test_unknown_paper_scale_is_observation_only(tmp_path):
    graph = graph_with_geometry(scale=None)
    add_dimensions(graph, factor=1)
    report = export_dxf(graph, tmp_path / "unknown.dxf")
    assert report["status"] == "needs_review"
    assert report["coordinate_conventions"]["modelspace"] == "paper_observation_mm"
    assert not report["coordinate_conventions"]["viewport_scale_confirmed"]
    assert report["counts"]["dimensions"] == 0
    assert report["counts"]["dimensions_skipped"] == 3
    assert "scale_unknown" in {issue["code"] for issue in report["issues"]}
    line = ezdxf.readfile(tmp_path / "unknown.dxf").modelspace().query("LINE").first
    assert tuple(line.dxf.end) == pytest.approx((30, 20, 0))


def test_model_coordinates_are_not_scaled_again(tmp_path):
    graph = graph_with_geometry(coordinate_space="model_mm")
    add_dimensions(graph, factor=1)
    report = export_dxf(graph, tmp_path / "physical.dxf")
    assert report["status"] == "succeeded", report
    assert report["coordinate_conventions"]["input_to_model_factor"] == 1
    assert [d["roundtrip_measurement_mm"] for d in report["dimensions"]] == pytest.approx([20, 8, 6])


def test_linear_dimension_uses_projected_measurement(tmp_path):
    graph = graph_with_geometry(scale=1)
    graph.primitives[0] = Line(id="line", source_ref="test", start=(0, 0), end=(10, 10))
    add_dimensions(graph, factor=1)
    dim = graph.dimensions[0]
    dim.points = [(0, 0), (10, 10)]
    dim.nominal = math.sqrt(200)
    dim.angle_deg = 45
    report = export_dxf(graph, tmp_path / "diagonal.dxf")
    assert report["status"] == "succeeded", report
    assert report["dimensions"][0]["roundtrip_measurement_mm"] == pytest.approx(math.sqrt(200))
    dim.angle_deg = 0
    dim.nominal = 10
    report = export_dxf(graph, tmp_path / "projected.dxf")
    assert report["status"] == "succeeded", report
    assert report["dimensions"][0]["roundtrip_measurement_mm"] == pytest.approx(10)


def test_proposed_and_rejected_dimensions_are_not_exported(tmp_path):
    graph = graph_with_geometry()
    add_dimensions(graph)
    graph.dimensions[0].status = "proposed"
    graph.dimensions[1].status = "rejected"
    report = export_dxf(graph, tmp_path / "proposals.dxf")
    assert report["status"] == "needs_review"
    assert report["counts"]["dimensions"] == 1
    assert report["counts"]["dimensions_skipped"] == 2


def test_write_failure_is_reported(tmp_path):
    report = export_dxf(graph_with_geometry(), tmp_path)
    assert report["status"] == "failed"
    assert report["errors"][0]["code"] == "dxf_export_failed"
    assert report["audit"]["readable"] is False


def test_source_file_cannot_be_overwritten(tmp_path):
    path = tmp_path / "source.dxf"
    path.write_bytes(b"original customer file")
    graph = graph_with_geometry()
    graph.source.path = str(path)
    report = export_dxf(graph, path)
    assert report["status"] == "failed"
    assert path.read_bytes() == b"original customer file"
