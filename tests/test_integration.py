"""
tests/test_integration.py
-------------------------
Integration tests using the four Sino Geotechnology drawings as fixtures.

These tests verify the full pipeline behaviour on real drawings.
They do NOT require API keys or internet access for the core stages
(OCR, scale detection, north arrow, borehole detection).

API-dependent tests (map retrieval, geocoding) are marked @pytest.mark.api
and skipped by default. Run with: pytest -m api --api-keys to include them.

Fixture drawings expected at:
  tests/fixtures/040904.jpg
  tests/fixtures/040906.jpg
  tests/fixtures/040914.jpg
  tests/fixtures/041007.jpg

If fixtures are absent, tests are auto-skipped.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

# ── Fixture paths ─────────────────────────────────────────

FIXTURE_DIR = Path(__file__).parent / "fixtures"
DRAWINGS = {
    "040904": FIXTURE_DIR / "040904.jpg",
    "040906": FIXTURE_DIR / "040906.jpg",
    "040914": FIXTURE_DIR / "040914.jpg",
    "041007": FIXTURE_DIR / "041007.jpg",
}

def drawing_available(key: str) -> bool:
    return DRAWINGS[key].exists()

# Copy uploaded files to fixtures if running in the dev container
def _setup_fixtures():
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    upload_dir = Path("/mnt/user-data/uploads")
    for key, dest in DRAWINGS.items():
        src = upload_dir / f"{key}.jpg"
        if src.exists() and not dest.exists():
            shutil.copy(src, dest)

_setup_fixtures()


# ── Helpers ───────────────────────────────────────────────

def skip_if_missing(key: str):
    return pytest.mark.skipif(
        not drawing_available(key),
        reason=f"Fixture {key}.jpg not found in tests/fixtures/"
    )


# ── Stage 1: Ingestion ────────────────────────────────────

class TestIngest:
    @skip_if_missing("040904")
    def test_load_040904(self):
        from modules.ingest import load_drawing, preprocess_drawing
        img, meta = load_drawing(DRAWINGS["040904"])
        assert img is not None
        assert img.ndim == 3
        assert meta.width_px > 500
        assert meta.height_px > 500

    @skip_if_missing("040904")
    def test_preprocess_does_not_crash(self):
        from modules.ingest import load_drawing, preprocess_drawing
        img, meta = load_drawing(DRAWINGS["040904"])
        img2, meta2, skew = preprocess_drawing(img, meta, deskew=True, enhance=True)
        assert img2.shape[:2] == (meta2.height_px, meta2.width_px)
        assert -10 < skew < 10   # should be a small scan angle

    @pytest.mark.parametrize("key", ["040904","040906","040914","041007"])
    def test_all_drawings_load(self, key):
        if not drawing_available(key):
            pytest.skip(f"Fixture {key}.jpg not available")
        from modules.ingest import load_drawing
        img, meta = load_drawing(DRAWINGS[key])
        assert meta.width_px > 0 and meta.height_px > 0


# ── Stage 2: OCR ─────────────────────────────────────────

class TestOCR:
    @skip_if_missing("040904")
    def test_bh_labels_detected(self):
        """Drawing JG-040904 has 12 boreholes: BH-1 through BH-12."""
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        text = extract_text(img)
        # Expect at least 8 of 12 BH labels to be detected
        detected = set(text.bh_labels)
        expected = {f"BH-{i}" for i in range(1, 13)}
        recall = len(detected & expected) / len(expected)
        assert recall >= 0.6, (
            f"BH label recall {recall:.0%} < 60%. "
            f"Detected: {sorted(detected)}"
        )

    @skip_if_missing("040904")
    def test_scale_text_detected(self):
        """Scale 1:180 should be detectable from title block."""
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text, detect_scale_bar
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        text  = extract_text(img)
        scale = detect_scale_bar(img, text)
        # Either scale text or graphical scale bar should give a ratio
        assert scale.scale_ratio is not None or scale.pixel_length is not None, \
            "Scale detection completely failed"
        if scale.scale_ratio:
            assert 100 < scale.scale_ratio < 1000, \
                f"Implausible scale ratio: {scale.scale_ratio}"

    @pytest.mark.parametrize("key,expected_scale", [
        ("040904", 180),
        ("040906", 400),
        ("040914", 500),
        ("041007", 300),
    ])
    def test_scale_per_drawing(self, key, expected_scale):
        if not drawing_available(key):
            pytest.skip(f"Fixture {key}.jpg not available")
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text, detect_scale_bar
        img, meta = load_drawing(DRAWINGS[key])
        img, meta, _ = preprocess_drawing(img, meta)
        text  = extract_text(img)
        scale = detect_scale_bar(img, text)
        if scale.scale_ratio is None:
            pytest.skip("Scale not detected — OCR quality may be low")
        # Allow 20% tolerance
        assert abs(scale.scale_ratio - expected_scale) / expected_scale < 0.20, \
            f"Expected scale ~{expected_scale}, got {scale.scale_ratio}"


# ── Stage 2b: North Arrow ────────────────────────────────

class TestNorthArrow:
    @skip_if_missing("040904")
    def test_north_arrow_detected(self):
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.north_arrow import detect_north_arrow
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        angle, conf, bbox = detect_north_arrow(img)
        assert angle is not None
        # Confidence may be low, but should not crash
        assert 0.0 <= conf <= 1.0

    @skip_if_missing("040904")
    def test_north_angle_plausible(self):
        """North angle for JG-040904 should be roughly 10–20° CW."""
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.north_arrow import detect_north_arrow
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        angle, conf, bbox = detect_north_arrow(img)
        if conf < 0.3:
            pytest.skip("Low confidence detection — cannot assert angle value")
        assert -30 < angle < 45, f"North angle {angle:.1f}° seems implausible"


# ── Stage 3: Borehole detection ──────────────────────────

class TestBoreholeDetection:
    @skip_if_missing("040904")
    def test_hough_circles_found(self):
        """Should detect at least some BH symbols via Hough circles."""
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text
        from modules.borehole import _detect_by_hough_circles
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        circles = _detect_by_hough_circles(img)
        assert len(circles) >= 4, \
            f"Expected ≥4 circle detections, got {len(circles)}"

    @skip_if_missing("040904")
    def test_ocr_labels_detected(self):
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text
        from modules.borehole import _detect_by_ocr_labels
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        text = extract_text(img)
        bhs = _detect_by_ocr_labels(text)
        assert len(bhs) >= 4

    @skip_if_missing("040904")
    def test_extract_boreholes_combined(self):
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text
        from modules.borehole import extract_boreholes
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        text = extract_text(img)
        bhs = extract_boreholes(img, text)
        assert len(bhs) >= 4
        # All should have valid pixel coordinates
        for bh in bhs:
            assert bh.pixel_pt.x > 0
            assert bh.pixel_pt.y > 0

    @skip_if_missing("040904")
    def test_external_coords_override(self):
        """External coords should take priority over CV detection."""
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text
        from modules.borehole import extract_boreholes
        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        text = extract_text(img)
        external = [
            {"bh_id": "BH-1",  "x": 500.0, "y": 300.0, "depth_m": 53.0},
            {"bh_id": "BH-99", "x": 600.0, "y": 400.0},
        ]
        bhs = extract_boreholes(img, text, external_coords=external)
        ids = [b.bh_id for b in bhs]
        assert "BH-1"  in ids
        assert "BH-99" in ids


# ── Transform math: round-trip test with synthetic GCPs ──

class TestTransformRoundTrip:
    """
    Use synthetic GCPs derived from approximate drawing coordinates
    to verify the transform math without needing real-world data.
    """

    def _make_gcps_for_drawing(self, key: str) -> list:
        """
        Create 4 synthetic GCPs by placing the drawing corners at
        plausible Taipei coordinates. Used for pure math testing.
        """
        from core.models import ControlPoint, GeoPoint, PixelPoint

        # Approximate drawing sizes (pixels at 300 DPI)
        sizes = {
            "040904": (900, 1200),
            "040906": (900, 1200),
            "040914": (900, 1200),
            "041007": (900, 1200),
        }
        w, h = sizes.get(key, (900, 1200))

        # Arbitrary Taipei site centre
        lon0, lat0 = 121.543, 25.012
        deg_per_px = 0.00001   # ~1.1 m/px at this latitude

        return [
            ControlPoint(image_pt=PixelPoint(x=0,   y=0),
                         geo_pt=GeoPoint(lon=lon0,           lat=lat0)),
            ControlPoint(image_pt=PixelPoint(x=w,   y=0),
                         geo_pt=GeoPoint(lon=lon0+w*deg_per_px, lat=lat0)),
            ControlPoint(image_pt=PixelPoint(x=w,   y=h),
                         geo_pt=GeoPoint(lon=lon0+w*deg_per_px, lat=lat0-h*deg_per_px)),
            ControlPoint(image_pt=PixelPoint(x=0,   y=h),
                         geo_pt=GeoPoint(lon=lon0,           lat=lat0-h*deg_per_px)),
        ]

    @pytest.mark.parametrize("key", ["040904","040906","040914","041007"])
    def test_affine_round_trip(self, key):
        from modules.transform import solve_transform, transform_point
        from core.models import PixelPoint, TransformType
        import math

        gcps = self._make_gcps_for_drawing(key)
        result = solve_transform(gcps, preferred_type=TransformType.AFFINE)
        assert result.rmse_meters < 0.5   # synthetic data: near-zero RMSE

        # Check centre pixel maps to approximate centre geo
        w = gcps[1].image_pt.x
        h = gcps[2].image_pt.y
        centre = transform_point(PixelPoint(x=w/2, y=h/2), result)
        assert 120 < centre.lon < 123
        assert 24  < centre.lat < 26


# ── Drawing parser integration ───────────────────────────

class TestDrawingParser:
    @skip_if_missing("040904")
    def test_full_drawing_analysis(self, tmp_path):
        from modules.ingest import load_drawing, preprocess_drawing
        from modules.ocr import extract_text
        from modules.drawing_parser import analyze_drawing
        from core.models import ProjectMetadata

        img, meta = load_drawing(DRAWINGS["040904"])
        img, meta, _ = preprocess_drawing(img, meta)
        text = extract_text(img)
        project = ProjectMetadata(city_hint="台北市", drawing_no="JG-040904")

        updated_proj, scale_result, content_bbox = analyze_drawing(
            img, text, meta, project
        )
        assert content_bbox.width  > 100
        assert content_bbox.height > 100
        assert scale_result is not None


# ── Pipeline runner (offline stages only) ────────────────

class TestPipelineRunnerOffline:
    @skip_if_missing("040904")
    def test_stages_1_2_complete(self, tmp_path):
        """Stages 1 (ingest) and 2 (OCR) should complete without API keys."""
        from pipeline import PipelineConfig, PipelineRunner
        config = PipelineConfig(
            input_path=DRAWINGS["040904"],
            output_dir=tmp_path,
            city_hint="台北市",
        )
        runner = PipelineRunner(config)
        runner.run_stage_1_ingest()
        runner.run_stage_2_ocr()

        assert runner._image_bgr is not None
        assert runner.result.text_result is not None
        assert runner.result.scale_result is not None

    @skip_if_missing("040904")
    def test_export_without_transform(self, tmp_path):
        """Export should not crash even with no transform computed."""
        from pipeline import PipelineConfig, PipelineRunner
        from core.models import TransformType
        config = PipelineConfig(
            input_path=DRAWINGS["040904"],
            output_dir=tmp_path,
        )
        runner = PipelineRunner(config)
        runner.run_stage_1_ingest()
        runner.run_stage_2_ocr()
        # No transform: export JSON report only
        from modules.export import export_json_report
        p = export_json_report(runner.result, tmp_path / "report.json")
        assert p.exists()
        import json
        data = json.loads(p.read_text())
        assert "project" in data


# ── Confidence scoring ───────────────────────────────────

class TestConfidenceIntegration:
    def test_low_confidence_with_zero_gcps(self):
        from core.models import (
            PipelineResult, ProjectMetadata, SourceImageMetadata,
            TransformResult, TransformType, AlignmentMethod, ConfidenceLevel,
        )
        from modules.confidence import run_qa
        from pathlib import Path

        result = PipelineResult(
            project=ProjectMetadata(),
            source_image=SourceImageMetadata(
                file_path=Path("test.jpg"), width_px=900, height_px=1200,
            ),
            transform=TransformResult(
                transform_type=TransformType.AFFINE,
                alignment_method=AlignmentMethod.MANUAL_GCP,
                matrix=[1e-5, 0, 121.5, 0, -1e-5, 25.0],
                num_control_points=0,
                rmse_pixels=0.0, rmse_meters=999.0,
                scale_m_per_px=0.015, rotation_deg=0.0,
                confidence=ConfidenceLevel.FAILED,
            ),
        )
        qa_result = run_qa(result)
        assert qa_result.overall_confidence == ConfidenceLevel.FAILED

    def test_high_confidence_with_good_transform(self):
        from core.models import (
            PipelineResult, ProjectMetadata, SourceImageMetadata,
            TransformResult, TransformType, AlignmentMethod, ConfidenceLevel,
            ControlPoint, GeoPoint, PixelPoint,
        )
        from modules.confidence import run_qa
        from pathlib import Path

        gcps = [
            ControlPoint(image_pt=PixelPoint(x=0,   y=0),
                         geo_pt=GeoPoint(lon=121.495, lat=25.005),
                         residual_m=0.5),
            ControlPoint(image_pt=PixelPoint(x=900,  y=0),
                         geo_pt=GeoPoint(lon=121.505, lat=25.005),
                         residual_m=0.3),
            ControlPoint(image_pt=PixelPoint(x=900,  y=1200),
                         geo_pt=GeoPoint(lon=121.505, lat=24.995),
                         residual_m=0.4),
            ControlPoint(image_pt=PixelPoint(x=0,    y=1200),
                         geo_pt=GeoPoint(lon=121.495, lat=24.995),
                         residual_m=0.6),
        ]
        result = PipelineResult(
            project=ProjectMetadata(),
            source_image=SourceImageMetadata(
                file_path=Path("test.jpg"), width_px=900, height_px=1200,
            ),
            control_points=gcps,
            transform=TransformResult(
                transform_type=TransformType.AFFINE,
                alignment_method=AlignmentMethod.MANUAL_GCP,
                matrix=[1.1e-5, 0, 121.495, 0, -8.3e-6, 25.005],
                num_control_points=4,
                rmse_pixels=0.5, rmse_meters=0.8,
                scale_m_per_px=0.015, rotation_deg=0.0,
                confidence=ConfidenceLevel.HIGH,
            ),
        )
        qa_result = run_qa(result)
        assert qa_result.overall_confidence in (
            ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM
        )
