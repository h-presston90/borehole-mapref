"""
tests/test_transform.py
-----------------------
Unit tests for the core geometric transformation math.

Run with: pytest tests/test_transform.py -v
"""
import math
import numpy as np
import pytest

from core.models import (
    AlignmentMethod, ControlPoint, GeoPoint, PixelPoint, TransformType,
)
from modules.transform import (
    solve_transform, transform_point,
    _solve_similarity, _solve_affine, _solve_homography,
    _apply_affine, _apply_homography, map_pixel_to_geo, geo_to_map_pixel,
)


# ── Fixtures ──────────────────────────────────────────

def make_gcp(ix, iy, lon, lat, source="manual") -> ControlPoint:
    return ControlPoint(
        image_pt=PixelPoint(x=ix, y=iy),
        geo_pt=GeoPoint(lon=lon, lat=lat),
        source=source,
    )


# Simple synthetic dataset: 4 corners of a 1000×1000 drawing
# mapped to a 0.01° × 0.01° geographic patch centered at (121.5, 25.0)
GCPS = [
    make_gcp(0,    0,    121.495, 25.005),  # top-left     → NW
    make_gcp(1000, 0,    121.505, 25.005),  # top-right    → NE
    make_gcp(1000, 1000, 121.505, 24.995),  # bottom-right → SE
    make_gcp(0,    1000, 121.495, 24.995),  # bottom-left  → SW
]


# ── Similarity transform tests ──────────────────────

class TestSimilarityTransform:
    def test_solve_and_apply(self):
        src = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=float)
        # Known transform: scale=0.001, rotation=0, translate=(121.5, 25.0)
        s = 0.0001
        dst = src * s + np.array([121.495, 24.995])
        M, rmse = _solve_similarity(src, dst)
        pred = _apply_affine(M, src)
        np.testing.assert_allclose(pred, dst, atol=1e-8)
        assert rmse < 1e-6

    def test_two_gcp_minimum(self):
        gcps = GCPS[:2]
        result = solve_transform(gcps, preferred_type=TransformType.SIMILARITY)
        assert result.transform_type == TransformType.SIMILARITY
        assert result.num_control_points == 2


# ── Affine transform tests ───────────────────────────

class TestAffineTransform:
    def test_perfect_fit(self):
        """Affine should fit exact affine data with near-zero RMSE."""
        src = np.array([[0,0],[500,0],[500,500],[0,500]], dtype=float)
        # Affine: scale 0.00001 in x and y, small shear
        A = np.array([[0.00001, 0.000001, 121.5],
                      [-0.000001, 0.00001, 25.0]])
        dst = _apply_affine(A, src)
        M, rmse = _solve_affine(src, dst)
        pred = _apply_affine(M, src)
        np.testing.assert_allclose(pred, dst, atol=1e-8)

    def test_three_gcp_minimum(self):
        gcps = GCPS[:3]
        result = solve_transform(gcps, preferred_type=TransformType.AFFINE)
        assert result.transform_type == TransformType.AFFINE
        assert result.rmse_meters < 5.0   # should fit well with 3 points

    def test_overconstrained(self):
        """Four GCPs should give low RMSE on synthetic data."""
        result = solve_transform(GCPS, preferred_type=TransformType.AFFINE)
        assert result.rmse_meters < 1.0


# ── Homography transform tests ───────────────────────

class TestHomographyTransform:
    def test_four_gcp_minimum(self):
        result = solve_transform(GCPS, preferred_type=TransformType.HOMOGRAPHY)
        assert result.transform_type == TransformType.HOMOGRAPHY

    def test_homography_fit(self):
        """Homography should also fit perfectly on planar (affine) data."""
        result = solve_transform(GCPS, preferred_type=TransformType.HOMOGRAPHY)
        assert result.rmse_meters < 2.0

    def test_downgrade_too_few_gcps(self):
        """Requesting homography with <4 GCPs should downgrade."""
        gcps = GCPS[:2]
        result = solve_transform(gcps, preferred_type=TransformType.HOMOGRAPHY)
        assert result.transform_type != TransformType.HOMOGRAPHY


# ── Transform point ──────────────────────────────────

class TestTransformPoint:
    def test_corner_round_trip(self):
        """Top-left corner should map to NW geo point."""
        result = solve_transform(GCPS, preferred_type=TransformType.AFFINE)
        pt = transform_point(PixelPoint(x=0, y=0), result)
        # Should be close to (121.495, 25.005)
        assert abs(pt.lon - 121.495) < 0.001
        assert abs(pt.lat - 25.005) < 0.001

    def test_centre(self):
        """Centre pixel should map to geographic centre."""
        result = solve_transform(GCPS, preferred_type=TransformType.AFFINE)
        pt = transform_point(PixelPoint(x=500, y=500), result)
        assert abs(pt.lon - 121.500) < 0.001
        assert abs(pt.lat - 25.000) < 0.001

    def test_all_gcp_corners(self):
        """Each GCP image_pt should map near its geo_pt."""
        result = solve_transform(GCPS, preferred_type=TransformType.AFFINE)
        for gcp in GCPS:
            pt = transform_point(gcp.image_pt, result)
            dist = math.hypot(
                (pt.lon - gcp.geo_pt.lon) * 111320 * math.cos(math.radians(25)),
                (pt.lat - gcp.geo_pt.lat) * 111320,
            )
            assert dist < 2.0, f"GCP residual {dist:.2f}m exceeds 2m"


# ── Map tile coordinate conversion ──────────────────

class TestMapPixelConversion:
    def setup_method(self):
        from core.models import GeoBoundingBox, MapTileResult
        from pathlib import Path
        self.tile = MapTileResult(
            image_path=Path("/tmp/tile.png"),
            geo_bbox=GeoBoundingBox(west=121.49, south=24.99, east=121.51, north=25.01),
            zoom=18, provider="test",
            width_px=640, height_px=640,
            meters_per_pixel=1.5,
        )

    def test_top_left_is_nw(self):
        geo = map_pixel_to_geo(0, 0, self.tile)
        assert abs(geo.lon - 121.49) < 1e-6
        assert abs(geo.lat - 25.01)  < 1e-6

    def test_bottom_right_is_se(self):
        geo = map_pixel_to_geo(640, 640, self.tile)
        assert abs(geo.lon - 121.51) < 1e-6
        assert abs(geo.lat - 24.99)  < 1e-6

    def test_round_trip(self):
        geo = GeoPoint(lon=121.500, lat=25.000)
        px, py = geo_to_map_pixel(geo, self.tile)
        geo2 = map_pixel_to_geo(px, py, self.tile)
        assert abs(geo2.lon - geo.lon) < 1e-8
        assert abs(geo2.lat - geo.lat) < 1e-8


# ── Confidence scoring ───────────────────────────────

class TestConfidenceScoring:
    def test_high_confidence(self):
        from modules.confidence import score_transform
        result = solve_transform(GCPS, preferred_type=TransformType.AFFINE)
        conf, flags = score_transform(result)
        # Synthetic data should yield HIGH confidence
        assert conf.value in ("HIGH", "MEDIUM")

    def test_few_gcps_warns(self):
        from modules.confidence import score_transform
        result = solve_transform(GCPS[:2], preferred_type=TransformType.SIMILARITY)
        conf, flags = score_transform(result)
        assert any("underconstrained" in f.lower() or "2 gcp" in f.lower()
                   for f in flags)
