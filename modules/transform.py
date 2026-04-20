"""
modules/transform.py
--------------------
Stage 4 (core math): Geometric transformation between drawing-pixel space
and geographic (WGS84) space.

Transform hierarchy (choose based on available GCPs and drawing quality):
  ┌────────────────┬──────┬────────────────────────────────────────────┐
  │ Type           │ DOF  │ When to use                                │
  ├────────────────┼──────┼────────────────────────────────────────────┤
  │ Similarity     │  4   │ ≥2 GCPs; well-scanned, undistorted drawing │
  │ Affine         │  6   │ ≥3 GCPs; slight non-uniform scale / shear  │
  │ Homography     │  8   │ ≥4 GCPs; perspective from oblique scanning  │
  │ Piecewise Aff. │  6×N │ ≥4 GCPs; significant local warping         │
  │ TPS            │ n+3  │ ≥6 GCPs; severe nonlinear scan deformation  │
  └────────────────┴──────┴────────────────────────────────────────────┘

Coordinate spaces:
  - Image space  : (x_px, y_px) pixels, origin = top-left
  - Map space    : (u_px, v_px) pixels on the retrieved map tile
  - Geo space    : (lon, lat) WGS84 decimal degrees

Two-step transform:
  image_px  →[H]→  map_tile_px  →[affine from tile metadata]→  lon/lat
OR
  image_px  →[direct affine]→  lon/lat  (when GCPs have geographic coords)
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.interpolate import RBFInterpolator
from loguru import logger

from core.models import (
    ControlPoint, PixelPoint, GeoPoint, MapTileResult,
    TransformResult, TransformType, AlignmentMethod, ConfidenceLevel,
)
from core.config import settings


# ---------------------------------------------------------------------------
# Transform solver
# ---------------------------------------------------------------------------

def solve_transform(
    control_points: list[ControlPoint],
    preferred_type: Optional[TransformType] = None,
    alignment_method: AlignmentMethod = AlignmentMethod.MANUAL_GCP,
) -> TransformResult:
    """
    Solve the best geometric transform from a set of control points.

    Each ControlPoint maps an image pixel (x, y) → geographic (lon, lat).

    The function:
      1. Selects transform type based on GCP count + user preference.
      2. Solves the transform (least-squares).
      3. Computes RMSE in pixels and metres.
      4. Assigns a confidence level.
      5. Returns TransformResult.
    """
    active = [cp for cp in control_points if cp.enabled]
    n = len(active)

    if n < 2:
        raise ValueError(f"Need at least 2 control points; got {n}")

    # Auto-select transform type
    if preferred_type is None:
        if n < 3:
            ttype = TransformType.SIMILARITY
        elif n < 4:
            ttype = TransformType.AFFINE
        else:
            ttype = TransformType.HOMOGRAPHY
    else:
        ttype = preferred_type

    # Override to simpler type if not enough points
    min_pts = {
        TransformType.SIMILARITY: 2,
        TransformType.AFFINE: 3,
        TransformType.HOMOGRAPHY: 4,
        TransformType.TPS: 4,
    }
    required = min_pts.get(ttype, 4)
    if n < required:
        logger.warning(
            f"Requested {ttype.value} needs {required} GCPs; only {n} active. "
            f"Downgrading transform type."
        )
        ttype = TransformType.AFFINE if n >= 3 else TransformType.SIMILARITY

    src = np.array([[cp.image_pt.x, cp.image_pt.y] for cp in active], dtype=float)
    dst = np.array([[cp.geo_pt.lon, cp.geo_pt.lat] for cp in active], dtype=float)

    if ttype == TransformType.SIMILARITY:
        matrix, rmse_geo = _solve_similarity(src, dst)
    elif ttype == TransformType.AFFINE:
        matrix, rmse_geo = _solve_affine(src, dst)
    elif ttype == TransformType.HOMOGRAPHY:
        matrix, rmse_geo = _solve_homography(src, dst)
    else:
        # TPS: solve affine as baseline; TPS coefficients stored separately
        matrix, rmse_geo = _solve_affine(src, dst)

    # Compute per-point residuals and RMSE in metres
    rmse_m, residuals_m = _compute_residuals_metres(src, dst, matrix, ttype)

    # Update per-point residuals on control_points (mutate in place)
    for cp, res_m in zip(active, residuals_m):
        cp.residual_m = float(res_m)

    # Extract rotation and scale from matrix
    rotation_deg, scale_m_per_px = _extract_rot_scale(matrix, ttype)

    confidence = _assign_confidence(rmse_m, n)
    warnings   = _generate_warnings(rmse_m, n, ttype, rotation_deg)

    logger.info(
        f"Transform solved: {ttype.value} | n={n} | "
        f"RMSE={rmse_m:.2f}m | rot={rotation_deg:.1f}° | "
        f"scale={scale_m_per_px:.3f}m/px | conf={confidence.value}"
    )

    return TransformResult(
        transform_type=ttype,
        alignment_method=alignment_method,
        matrix=matrix.flatten().tolist(),
        num_control_points=n,
        rmse_pixels=float(np.mean(residuals_m) / max(scale_m_per_px, 1e-9)),
        rmse_meters=float(rmse_m),
        scale_m_per_px=float(scale_m_per_px),
        rotation_deg=float(rotation_deg),
        confidence=confidence,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Borehole coordinate transformation
# ---------------------------------------------------------------------------

def transform_point(
    pixel_pt: PixelPoint,
    transform: TransformResult,
) -> GeoPoint:
    """
    Apply the solved transform to convert a pixel coordinate to WGS84.

    Parameters
    ----------
    pixel_pt  : borehole location in drawing pixels
    transform : solved TransformResult

    Returns GeoPoint (lon, lat).
    """
    pt = np.array([[pixel_pt.x, pixel_pt.y]], dtype=float)
    matrix = np.array(transform.matrix, dtype=float)
    ttype  = transform.transform_type

    if ttype in (TransformType.SIMILARITY, TransformType.AFFINE):
        M = matrix.reshape(2, 3)
        geo = _apply_affine(M, pt)[0]
    elif ttype == TransformType.HOMOGRAPHY:
        H = matrix.reshape(3, 3)
        geo = _apply_homography(H, pt)[0]
    else:
        M = matrix.reshape(2, 3)
        geo = _apply_affine(M, pt)[0]

    return GeoPoint(lon=float(geo[0]), lat=float(geo[1]))


def transform_points_batch(
    pixel_pts: list[PixelPoint],
    transform: TransformResult,
) -> list[GeoPoint]:
    """Batch version of transform_point."""
    return [transform_point(p, transform) for p in pixel_pts]


# ---------------------------------------------------------------------------
# Map tile pixel → geographic conversion
# ---------------------------------------------------------------------------

def map_pixel_to_geo(
    px: float, py: float,
    tile: MapTileResult,
) -> GeoPoint:
    """
    Convert a pixel position on a retrieved map tile to WGS84 coordinates.

    Uses the tile's known geographic bounding box for linear interpolation.
    Valid for small areas where lat/lon can be treated as linear.
    """
    bbox = tile.geo_bbox
    lon = bbox.west + (px / tile.width_px)  * (bbox.east  - bbox.west)
    lat = bbox.north - (py / tile.height_px) * (bbox.north - bbox.south)
    return GeoPoint(lon=lon, lat=lat)


def geo_to_map_pixel(
    geo: GeoPoint,
    tile: MapTileResult,
) -> tuple[float, float]:
    """Inverse of map_pixel_to_geo."""
    bbox = tile.geo_bbox
    px = (geo.lon - bbox.west)  / (bbox.east  - bbox.west)  * tile.width_px
    py = (bbox.north - geo.lat) / (bbox.north - bbox.south) * tile.height_px
    return px, py


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------

def _solve_similarity(
    src: np.ndarray, dst: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    Solve: [cos_θ·s, -sin_θ·s, tx; sin_θ·s, cos_θ·s, ty]
    using least-squares. Returns 2×3 matrix.

    Ref: Umeyama (1991); here adapted for 2D pixel→geo.
    """
    n = len(src)
    # Build linear system: each point gives 2 equations
    A = np.zeros((2 * n, 4))
    b = np.zeros(2 * n)
    for i, (s, d) in enumerate(zip(src, dst)):
        A[2*i,   :] = [ s[0], -s[1], 1, 0]
        A[2*i+1, :] = [ s[1],  s[0], 0, 1]
        b[2*i]   = d[0]
        b[2*i+1] = d[1]

    params, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    a, b_, tx, ty = params
    M = np.array([[a, -b_, tx], [b_, a, ty]])

    pred = _apply_affine(M, src)
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst)**2, axis=1))))
    return M, rmse


def _solve_affine(
    src: np.ndarray, dst: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    Solve full 6-DOF affine transform (least-squares).
    Returns 2×3 matrix [[a,b,tx],[c,d,ty]].
    """
    n = len(src)
    A = np.zeros((2*n, 6))
    b = np.zeros(2*n)
    for i, (s, d) in enumerate(zip(src, dst)):
        A[2*i,   :] = [s[0], s[1], 1, 0,    0,    0]
        A[2*i+1, :] = [0,    0,    0, s[0], s[1], 1]
        b[2*i]   = d[0]
        b[2*i+1] = d[1]

    params, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    M = params.reshape(2, 3)
    pred = _apply_affine(M, src)
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst)**2, axis=1))))
    return M, rmse


def _solve_homography(
    src: np.ndarray, dst: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    Solve 8-DOF homography using OpenCV's RANSAC-based solver.
    Falls back to DLT (direct linear transform) if <8 points.
    Returns 3×3 matrix.
    """
    import cv2
    src_f = src.astype(np.float32)
    dst_f = dst.astype(np.float32)

    if len(src) >= 8:
        H, mask = cv2.findHomography(src_f, dst_f, cv2.RANSAC, 3.0)
        if H is None:
            H, _ = cv2.findHomography(src_f, dst_f, 0)
    else:
        H, _ = cv2.findHomography(src_f, dst_f, 0)

    if H is None:
        logger.warning("Homography solve failed; falling back to affine.")
        return _solve_affine(src, dst)

    pred = _apply_homography(H, src)
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst)**2, axis=1))))
    return H, rmse


def _apply_affine(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 2×3 affine matrix to (N,2) points. Returns (N,2)."""
    ones = np.ones((len(pts), 1))
    return (M @ np.hstack([pts, ones]).T).T


def _apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 3×3 homography to (N,2) points. Returns (N,2)."""
    ones = np.ones((len(pts), 1))
    p_h = np.hstack([pts, ones])          # (N,3)
    r   = (H @ p_h.T).T                   # (N,3)
    return r[:, :2] / r[:, 2:3]


# ---------------------------------------------------------------------------
# Residual and confidence utilities
# ---------------------------------------------------------------------------

def _compute_residuals_metres(
    src: np.ndarray,
    dst: np.ndarray,
    matrix: np.ndarray,
    ttype: TransformType,
) -> tuple[float, np.ndarray]:
    """
    Compute reprojection errors in metres.

    Geographic coordinates are local, so we use equirectangular approximation:
      Δx_m = Δlon × meters_per_deg_lon
      Δy_m = Δlat × 111320
    """
    if ttype == TransformType.HOMOGRAPHY:
        pred = _apply_homography(matrix.reshape(3,3), src)
    else:
        pred = _apply_affine(matrix.reshape(2,3), src)

    mean_lat = float(np.mean(dst[:, 1]))
    METERS_PER_DEG_LAT = 111_320.0
    meters_per_deg_lon = METERS_PER_DEG_LAT * math.cos(math.radians(mean_lat))

    delta = pred - dst
    delta_m = np.column_stack([
        delta[:, 0] * meters_per_deg_lon,
        delta[:, 1] * METERS_PER_DEG_LAT,
    ])
    residuals_m = np.sqrt(np.sum(delta_m**2, axis=1))
    rmse_m = float(np.sqrt(np.mean(residuals_m**2)))
    return rmse_m, residuals_m


def _extract_rot_scale(
    matrix: np.ndarray, ttype: TransformType
) -> tuple[float, float]:
    """Extract approximate rotation (degrees) and scale (m/px) from matrix."""
    if ttype == TransformType.HOMOGRAPHY:
        M = matrix.reshape(3, 3)
        a, b = M[0, 0], M[0, 1]
    else:
        M = matrix.reshape(2, 3)
        a, b = M[0, 0], M[0, 1]

    rotation_deg = math.degrees(math.atan2(b, a))
    # Scale: convert from geo-degrees/pixel → metres/pixel
    deg_per_px = math.hypot(a, b)
    scale_m_per_px = deg_per_px * 111_320.0
    return rotation_deg, scale_m_per_px


def _assign_confidence(rmse_m: float, n_gcp: int) -> ConfidenceLevel:
    if n_gcp < 3 or rmse_m > settings.rmse_low_threshold_m:
        return ConfidenceLevel.LOW
    if rmse_m <= settings.rmse_high_threshold_m and n_gcp >= 4:
        return ConfidenceLevel.HIGH
    return ConfidenceLevel.MEDIUM


def _generate_warnings(
    rmse_m: float, n: int, ttype: TransformType, rot_deg: float
) -> list[str]:
    warnings = []
    if n == 2:
        warnings.append("Only 2 GCPs: transform underconstrained; no RMSE validation possible.")
    if n < 4 and ttype == TransformType.HOMOGRAPHY:
        warnings.append("Homography with <4 GCPs may be degenerate.")
    if rmse_m > settings.rmse_low_threshold_m:
        warnings.append(f"RMSE {rmse_m:.1f}m exceeds threshold. Human review required.")
    elif rmse_m > settings.rmse_high_threshold_m:
        warnings.append(f"RMSE {rmse_m:.1f}m: moderate uncertainty. Spot-check recommended.")
    if abs(rot_deg) > 45:
        warnings.append(f"Large rotation {rot_deg:.1f}°: check north arrow alignment.")
    return warnings
