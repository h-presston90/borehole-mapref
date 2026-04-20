"""
tests/test_footprint.py
-----------------------
Tests for building footprint extraction and matching.
"""
import numpy as np
import cv2
import pytest

from modules.footprint_match import (
    extract_drawing_footprints,
    _shape_similarity,
    _hu_moment_similarity,
    _polygon_area,
    _compute_rectangularity,
    _aspect_ratio,
)
from core.models import ScaleBarResult


def make_drawing_with_rectangle(
    h=800, w=1000,
    rect_x=200, rect_y=150, rect_w=400, rect_h=300,
) -> np.ndarray:
    """Draw a simple building footprint (thick rectangle) on white background."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (rect_x, rect_y),
                  (rect_x+rect_w, rect_y+rect_h), (0,0,0), 4)
    return img


class TestFootprintExtraction:
    def test_single_rectangle_detected(self):
        img = make_drawing_with_rectangle()
        fps = extract_drawing_footprints(img)
        assert len(fps) >= 1
        # Largest footprint should be close to drawn rectangle
        best = fps[0]
        cx, cy = best["centroid_px"]
        assert 350 < cx < 450, f"Centroid X={cx} not near rectangle centre 400"
        assert 240 < cy < 360, f"Centroid Y={cy} not near rectangle centre 300"

    def test_scale_filters_applied(self):
        """Very small and very large regions should be filtered out."""
        img = make_drawing_with_rectangle(
            rect_x=0, rect_y=0, rect_w=10, rect_h=10   # tiny
        )
        scale = ScaleBarResult(meters_per_pixel=0.05, scale_ratio=180, confidence=0.9)
        fps = extract_drawing_footprints(img, scale_result=scale,
                                          min_area_m2=100, max_area_m2=50000)
        # The 10×10 pixel region = 0.05² × 100 = 0.25 m² → filtered
        for fp in fps:
            assert fp["area_m2"] is None or fp["area_m2"] > 10

    def test_rectangularity_of_rectangle(self):
        """A perfect rectangle should have high rectangularity."""
        verts = [(0,0),(100,0),(100,60),(0,60)]
        r = _compute_rectangularity(verts)
        assert r > 0.85

    def test_polygon_area_triangle(self):
        """Shoelace formula: right triangle (3,4,5) area = 6."""
        verts = [(0,0),(3,0),(0,4)]
        area = abs(_polygon_area(verts))
        assert abs(area - 6.0) < 0.01

    def test_aspect_ratio_landscape(self):
        """200×50 rectangle → aspect ratio = 4.0."""
        verts = [(0,0),(200,0),(200,50),(0,50)]
        ar = _aspect_ratio(verts)
        assert abs(ar - 4.0) < 0.2

    def test_hu_moment_same_shape(self):
        """Same shape should give similarity = 1.0."""
        square = [(0,0),(10,0),(10,10),(0,10)]
        sim = _hu_moment_similarity(square, square)
        assert sim > 0.9

    def test_hu_moment_different_shape(self):
        """Very different shapes should give low similarity."""
        square = [(0,0),(10,0),(10,10),(0,10)]
        triangle = [(0,0),(20,0),(10,20)]
        sim = _hu_moment_similarity(square, triangle)
        assert sim < 0.7


class TestShapeSimilarity:
    def test_identical_footprints(self):
        fp_a = {
            "vertices_px": [(0,0),(100,0),(100,80),(0,80)],
            "area_px":     8000.0,
            "area_m2":     20.0,
            "centroid_px": (50.0, 40.0),
            "rectangularity": 0.9,
        }
        fp_b = {
            "vertices_px": [(0,0),(100,0),(100,80),(0,80)],
            "area_px":     8000.0,
            "centroid_px": (50.0, 40.0),
        }
        score = _shape_similarity(fp_a, fp_b, mpp_draw=0.05)
        assert score > 0.7

    def test_very_different_footprints(self):
        fp_a = {
            "vertices_px": [(0,0),(100,0),(100,10),(0,10)],  # thin sliver
            "area_px":     1000.0,
            "area_m2":     2.5,
            "centroid_px": (50.0, 5.0),
            "rectangularity": 0.95,
        }
        fp_b = {
            "vertices_px": [(0,0),(100,0),(50,100)],  # tall triangle
            "area_px":     5000.0,
            "centroid_px": (50.0, 33.0),
        }
        score = _shape_similarity(fp_a, fp_b, mpp_draw=0.05)
        assert score < 0.6


class TestOSMConversion:
    def test_osm_to_tile_pixels(self):
        """OSM geo coords should convert to tile pixel coords correctly."""
        from modules.footprint_match import _osm_to_tile_pixels
        from core.models import GeoBoundingBox, MapTileResult
        from pathlib import Path

        tile = MapTileResult(
            image_path=Path("/tmp/t.png"),
            geo_bbox=GeoBoundingBox(west=121.49, south=24.99,
                                    east=121.51, north=25.01),
            zoom=18, provider="test",
            width_px=640, height_px=640,
            meters_per_pixel=1.5,
        )
        osm_bldgs = [{
            "osm_id": 1,
            "geometry": [
                {"lat": 25.005, "lon": 121.500},
                {"lat": 25.005, "lon": 121.505},
                {"lat": 25.000, "lon": 121.505},
                {"lat": 25.000, "lon": 121.500},
            ],
            "tags": {},
        }]
        result = _osm_to_tile_pixels(osm_bldgs, tile)
        assert len(result) == 1
        cx, cy = result[0]["centroid_px"]
        # Centre should be near tile centre-right (lon=121.5025 → 40% from centre)
        assert 300 < cx < 500
        assert 200 < cy < 400
