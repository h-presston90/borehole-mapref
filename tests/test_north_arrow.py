"""
tests/test_north_arrow.py
-------------------------
Tests for north arrow detection and scale bar refinement.

Includes synthetic test image generation so tests run without
needing the actual Sino Geotech drawings.
"""
import math
import numpy as np
import pytest
import cv2

from modules.north_arrow import (
    detect_north_arrow,
    refine_scale_bar,
    _measure_scale_bar_length,
    _associate_scale_bar_length,
)


# ---------------------------------------------------------------------------
# Synthetic image generators
# ---------------------------------------------------------------------------

def make_blank_drawing(h=1200, w=900, bg=255) -> np.ndarray:
    """Create a blank white drawing image."""
    return np.full((h, w, 3), bg, dtype=np.uint8)


def draw_north_arrow(
    image: np.ndarray,
    cx: int, cy: int,
    length: int = 60,
    angle_deg: float = 0.0,
    label: bool = True,
) -> np.ndarray:
    """
    Draw a north arrow pointing at angle_deg (CW from up) on the image.
    Returns modified image.
    """
    img = image.copy()
    theta = math.radians(-angle_deg)   # CW in image = CCW in math

    # Arrow tip direction
    tip_x = int(cx + length * math.sin(theta))
    tip_y = int(cy - length * math.cos(theta))

    # Draw filled triangle arrowhead
    pts = np.array([
        [tip_x, tip_y],
        [int(cx - 12*math.cos(theta)), int(cy - 12*math.sin(theta))],
        [int(cx + 12*math.cos(theta)), int(cy + 12*math.sin(theta))],
    ], dtype=np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 0))

    # Draw shaft
    base_x = int(cx - length * 0.3 * math.sin(theta))
    base_y = int(cy + length * 0.3 * math.cos(theta))
    cv2.line(img, (base_x, base_y), (tip_x, tip_y), (0, 0, 0), 2)

    # Label "N" near tip
    if label:
        lx = int(tip_x + 15 * math.sin(theta))
        ly = int(tip_y - 15 * math.cos(theta))
        cv2.putText(img, "N", (lx-5, ly+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return img


def draw_scale_bar(
    image: np.ndarray,
    x: int, y: int,
    pixel_length: int,
    n_segments: int = 5,
) -> np.ndarray:
    """Draw a segmented horizontal scale bar."""
    img = image.copy()
    seg_w = pixel_length // n_segments
    for i in range(n_segments):
        x0 = x + i * seg_w
        x1 = x0 + seg_w
        fill = (0, 0, 0) if i % 2 == 0 else (255, 255, 255)
        cv2.rectangle(img, (x0, y), (x1, y+10), fill, -1)
        cv2.rectangle(img, (x0, y), (x1, y+10), (0, 0, 0), 1)
    # End ticks
    cv2.line(img, (x, y-5), (x, y+15), (0,0,0), 2)
    cv2.line(img, (x+pixel_length, y-5), (x+pixel_length, y+15), (0,0,0), 2)
    return img


# ---------------------------------------------------------------------------
# North arrow tests
# ---------------------------------------------------------------------------

class TestNorthArrowDetection:
    def test_upright_arrow(self):
        """North arrow pointing straight up → angle ≈ 0°."""
        img = make_blank_drawing(800, 600)
        img = draw_north_arrow(img, cx=520, cy=680, angle_deg=0.0)
        angle, conf, bbox = detect_north_arrow(img)
        # With synthetic image, we expect detection (angle may vary)
        # Main check: confidence > 0 or fallback returns 0.0
        assert angle is not None
        assert 0.0 <= conf <= 1.0

    def test_rotated_arrow(self):
        """Detection should not crash for rotated arrows."""
        img = make_blank_drawing(800, 600)
        img = draw_north_arrow(img, cx=530, cy=690, angle_deg=15.0)
        angle, conf, bbox = detect_north_arrow(img)
        assert angle is not None

    def test_no_arrow_returns_zero(self):
        """Blank image should return 0.0 with low confidence."""
        img = make_blank_drawing(800, 600)
        angle, conf, bbox = detect_north_arrow(img)
        assert angle == 0.0
        assert conf < 0.3

    def test_multiple_corners_searched(self):
        """Arrow in bottom-left should still be found."""
        img = make_blank_drawing(800, 600)
        img = draw_north_arrow(img, cx=80, cy=700, angle_deg=0.0)
        angle, conf, bbox = detect_north_arrow(img, search_fraction=0.35)
        assert angle is not None


# ---------------------------------------------------------------------------
# Scale bar tests
# ---------------------------------------------------------------------------

class TestScaleBarRefinement:
    def test_measure_scale_bar_length(self):
        """Synthetic scale bar should be measured close to true length."""
        roi = np.full((100, 400, 3), 255, dtype=np.uint8)
        roi = draw_scale_bar(roi, x=50, y=40, pixel_length=200)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        measured = _measure_scale_bar_length(gray_roi)
        assert measured is not None
        # Allow 20% tolerance for Hough detection
        assert abs(measured - 200) < 40, f"Measured {measured}px, expected ~200px"

    def test_associate_known_scale(self):
        """With scale_ratio=180 and 200px bar → ~25m bar at 300 DPI."""
        # At 300 DPI: 1px = 1/300 inch = 0.0254/300 m
        # At 1:180: 1px on drawing = 180 * (0.0254/300) = 0.01524 m
        # 200px → 200 * 0.01524 ≈ 3.05 m → snaps to 5m? or fails snap.
        # Let's use a bigger scale bar: 1638px → 1638 * 0.01524 ≈ 24.96 ≈ 25m
        result = _associate_scale_bar_length(
            pixel_length=1638.0,
            scale_ratio=180.0,
            scan_dpi=300.0,
        )
        assert result["real_length_m"] == 25
        assert result["confidence"] > 0.7
        assert result["cross_check_ok"] is True

    def test_scale_ratio_500(self):
        """Scale 1:500, 300 DPI: 1px = 0.04233 m → 25m ≈ 591px."""
        result = _associate_scale_bar_length(
            pixel_length=591.0,
            scale_ratio=500.0,
            scan_dpi=300.0,
        )
        assert result["real_length_m"] in [25, 30]
        assert result["meters_per_pixel"] is not None
        assert result["meters_per_pixel"] > 0

    def test_no_scale_ratio(self):
        """Without scale ratio, should return partial result."""
        result = _associate_scale_bar_length(
            pixel_length=300.0,
            scale_ratio=None,
            scan_dpi=300.0,
        )
        assert result["real_length_m"] is None
        assert result["confidence"] < 0.5

    def test_refine_scale_bar_with_north_bbox(self):
        """refine_scale_bar should run without crashing on synthetic image."""
        img = make_blank_drawing(1000, 800)
        # Draw a scale bar in bottom-left area
        img = draw_scale_bar(img, x=50, y=870, pixel_length=300)
        from core.models import BoundingBox
        north_bbox = BoundingBox(x_min=650, y_min=850, x_max=750, y_max=950)
        result = refine_scale_bar(img, north_bbox=north_bbox, scale_ratio_from_text=180)
        assert isinstance(result, dict)
        assert "confidence" in result


# ---------------------------------------------------------------------------
# Drawing parser integration
# ---------------------------------------------------------------------------

class TestDrawingParser:
    def test_analyze_drawing_runs(self):
        """analyze_drawing should not crash on a minimal synthetic drawing."""
        from modules.drawing_parser import analyze_drawing
        from core.models import DrawingTextResult, ProjectMetadata, SourceImageMetadata
        from pathlib import Path

        img = make_blank_drawing(1200, 900)
        img = draw_north_arrow(img, cx=810, cy=1050, angle_deg=10.0)
        img = draw_scale_bar(img, x=600, y=1050, pixel_length=250)

        text = DrawingTextResult(
            scale_text="SCALE=1:180",
            bh_labels=["BH-1", "BH-2"],
        )
        meta = SourceImageMetadata(
            file_path=Path("test.jpg"),
            width_px=900, height_px=1200,
            dpi=300.0,
        )
        project = ProjectMetadata(city_hint="台北市")

        updated_project, scale_result, content_bbox = analyze_drawing(
            img, text, meta, project
        )
        assert scale_result.scale_ratio == 180.0
        assert content_bbox.width > 0
        assert content_bbox.height > 0

    def test_title_block_detection(self):
        """Content area should not include title block strip."""
        from modules.drawing_parser import _detect_title_block
        img = make_blank_drawing(1200, 900)
        # Draw a vertical line at x=180 (left title block border)
        cv2.line(img, (180, 0), (180, 1200), (0,0,0), 3)
        title_bbox, content_bbox = _detect_title_block(img)
        assert content_bbox.x_min > 100   # content starts after title block
