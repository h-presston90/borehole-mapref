"""
transform/solver.py
===================
Solve and apply geometric transforms between drawing pixel space and
geographic (WGS-84) space.

Transform selection guide
-------------------------
| #CPs | Recommended transform | Notes                                    |
|------|----------------------|------------------------------------------|
| 2    | Similarity (4-DOF)   | tx, ty, scale, rotation; no shear       |
| 3    | Affine (6-DOF)       | allows non-uniform scale + shear        |
| ≥4   | Homography (8-DOF)   | full projective; handles perspective     |
| ≥6   | TPS / piecewise      | for warped/distorted scans               |

In practice for engineering drawings:
* Start with Similarity (robust, few DOF, interpretable).
* Upgrade to Affine only if RMSE is poor AND a 3rd CP is available.
* Use Homography only for drawings with significant perspective distortion.
* TPS is a last resort for heavily warped scans.

Mathematics
-----------
Given control points {(p_i, g_i)} where p_i ∈ R² pixel and g_i ∈ R² geo:

Similarity:  [gx]   [s·cosθ  -s·sinθ  tx] [px]
             [gy] = [s·sinθ   s·cosθ  ty] [py]
                                            [1 ]

Affine:      G = M · P   where M is 2×3, P is [px, py, 1]ᵀ

Homography:  λ·[gx, gy, 1]ᵀ = H · [px, py, 1]ᵀ   H is 3×3

Coordinate convention
---------------------
geo coords are stored as [lon, lat] (x=easting, y=northing).
When computing distances for residuals we use an approximation:
  Δlon × cos(lat) × 111320 ≈ Δeast_m
  Δlat × 111320           ≈ Δnorth_m
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from borehole_georef.core.models import (
    BoreholeDetection,
    ConfidenceLevel,
    ControlPointSet,
    GeoPoint,
    GeorefBorehole,
    PixelPoint,
    TransformResult,
    TransformType,
)

logger = logging.getLogger(__name__)

# Metres per degree latitude (approximately constant)
M_PER_DEG_LAT = 111_320.0


# ---------------------------------------------------------------------------
# Transform solver
# ---------------------------------------------------------------------------


def solve_transform(
    cps: ControlPointSet,
    transform_type: Optional[TransformType] = None,
    ransac: bool = True,
    ransac_threshold_m: float = 5.0,
) -> TransformResult:
    """
    Solve the transform from pixel → geo using the provided control points.

    Parameters
    ----------
    cps               : ControlPointSet (≥2 points required).
    transform_type    : Override auto-selection.
    ransac            : Use RANSAC for outlier rejection (requires ≥4 CPs).
    ransac_threshold_m: Inlier threshold for RANSAC (in metres).

    Returns
    -------
    TransformResult with matrix, RMSE, inlier flags, and warnings.
    """
    pts_px = cps.pixel_array()   # (N, 2) float32
    pts_geo = cps.geo_array()    # (N, 2) float64  [lon, lat]
    n = len(pts_px)

    warnings: list[str] = []

    if n < 2:
        return TransformResult(
            transform_type=TransformType.SIMILARITY,
            matrix=np.eye(3).tolist(),
            is_valid=False,
            n_control_points=n,
            n_inliers=0,
            warnings=["Too few control points (need ≥2)"],
        )

    # --- Auto-select transform type -----------------------------------------
    if transform_type is None:
        if n == 2:
            transform_type = TransformType.SIMILARITY
        elif n == 3:
            transform_type = TransformType.AFFINE
        else:
            transform_type = TransformType.HOMOGRAPHY

    if n < _min_points(transform_type):
        fallback = _fallback_type(n)
        warnings.append(
            f"Requested {transform_type} needs "
            f"≥{_min_points(transform_type)} CPs but only {n} provided; "
            f"falling back to {fallback}"
        )
        transform_type = fallback

    # --- Solve --------------------------------------------------------------
    if transform_type == TransformType.SIMILARITY:
        M, inlier_mask = _solve_similarity(pts_px, pts_geo)
    elif transform_type == TransformType.AFFINE:
        M, inlier_mask = _solve_affine(pts_px, pts_geo, ransac, ransac_threshold_m)
    else:  # HOMOGRAPHY
        M, inlier_mask = _solve_homography(pts_px, pts_geo, ransac, ransac_threshold_m)

    if M is None:
        return TransformResult(
            transform_type=transform_type,
            matrix=np.eye(3).tolist(),
            is_valid=False,
            n_control_points=n,
            n_inliers=0,
            warnings=warnings + ["Solver failed to converge"],
        )

    # --- Residuals ----------------------------------------------------------
    rmse, max_res, residuals_m = _compute_residuals(M, pts_px, pts_geo,
                                                     transform_type)

    # Update inlier flags on the control point set
    for i, cp in enumerate(cps.points):
        cp.residual_m = float(residuals_m[i])
        if inlier_mask is not None:
            cp.is_outlier = not bool(inlier_mask[i])

    n_inliers = int(np.sum(inlier_mask)) if inlier_mask is not None else n

    # --- Sanity checks -------------------------------------------------------
    if rmse and rmse > 50:
        warnings.append(f"High RMSE ({rmse:.1f} m); consider adding more CPs")
    if n_inliers < n * 0.6:
        warnings.append(
            f"Only {n_inliers}/{n} CPs are inliers; "
            "check for mislabelled control points"
        )
    _check_transform_stability(M, transform_type, warnings)

    logger.info(
        "Transform solved: %s  RMSE=%.2f m  inliers=%d/%d",
        transform_type, rmse or 0, n_inliers, n,
    )

    return TransformResult(
        transform_type=transform_type,
        matrix=M.tolist(),
        rmse_m=rmse,
        max_residual_m=max_res,
        n_control_points=n,
        n_inliers=n_inliers,
        is_valid=True,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Coordinate conversion
# ---------------------------------------------------------------------------


def pixel_to_geo(
    pixel: PixelPoint,
    transform: TransformResult,
) -> GeoPoint:
    """Apply solved transform to convert a single pixel point to lon/lat."""
    M = transform.matrix_np()
    p = np.array([pixel.x, pixel.y, 1.0], dtype=np.float64)

    if transform.transform_type == TransformType.HOMOGRAPHY:
        q = M @ p
        geo = q[:2] / q[2]
    else:
        # affine / similarity stored as 3×3 or 2×3
        if M.shape == (2, 3):
            geo = M @ p
        else:
            q = M @ p
            geo = q[:2]

    return GeoPoint(lon=float(geo[0]), lat=float(geo[1]))


def georeference_boreholes(
    detections: list[BoreholeDetection],
    transform: TransformResult,
    cps: ControlPointSet,
) -> list[GeorefBorehole]:
    """
    Convert a list of pixel-space borehole detections to georeferenced output.
    Includes per-point confidence scoring.
    """
    if not transform.is_valid:
        logger.warning("Transform is invalid; skipping georeferencing")
        return []

    cp_pixels = cps.pixel_array()  # for convex hull + distance checks
    hull = _build_convex_hull(cp_pixels)

    results = []
    for det in detections:
        geo = pixel_to_geo(det.pixel, transform)
        dist_to_cp = _min_dist_to_cps(det.pixel, cp_pixels)
        is_interp = hull is not None and not _point_in_hull(
            np.array([det.pixel.x, det.pixel.y]), hull
        )

        score, level, flags = _point_confidence(
            det, transform, dist_to_cp, is_interp
        )

        results.append(GeorefBorehole(
            bh_id=det.bh_id,
            pixel=det.pixel,
            lon=geo.lon,
            lat=geo.lat,
            depth_m=det.depth_m,
            borehole_type=det.borehole_type,
            point_confidence=level,
            point_confidence_score=score,
            distance_to_nearest_cp_px=dist_to_cp,
            interpolated=is_interp,
            qa_flags=flags,
        ))

    return results


# ---------------------------------------------------------------------------
# Individual transform solvers
# ---------------------------------------------------------------------------


def _solve_similarity(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Solve similarity transform (scale + rotation + translation) using SVD.
    Returns 3×3 homogeneous matrix.
    """
    n = len(src)
    # Centroid
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    src_n = src - src_c
    dst_n = dst - dst_c

    # Scale
    src_scale = np.sqrt((src_n ** 2).sum(axis=1)).mean()
    dst_scale = np.sqrt((dst_n ** 2).sum(axis=1)).mean()
    if src_scale < 1e-12:
        return None, None
    scale = dst_scale / src_scale

    # Rotation via SVD
    H = (src_n / src_scale).T @ (dst_n / dst_scale)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # Ensure proper rotation (det = +1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Build 3×3
    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = scale * R
    M[:2, 2] = dst_c - scale * R @ src_c
    return M, None   # no RANSAC mask for similarity


def _solve_affine(
    src: np.ndarray,
    dst: np.ndarray,
    ransac: bool,
    threshold_m: float,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Solve 6-DOF affine transform.  Returns 3×3 matrix."""
    src32 = src.astype(np.float32)
    dst32 = dst.astype(np.float32)
    threshold_deg = threshold_m / M_PER_DEG_LAT

    if ransac and len(src32) >= 4:
        M, mask = cv2.estimateAffine2D(
            src32, dst32,
            method=cv2.RANSAC,
            ransacReprojThreshold=threshold_deg,
            maxIters=2000,
            confidence=0.99,
        )
    else:
        M, _ = cv2.estimateAffine2D(src32, dst32, method=cv2.LMEDS)
        mask = None

    if M is None:
        return None, mask

    # Embed in 3×3
    M3 = np.eye(3, dtype=np.float64)
    M3[:2, :] = M.astype(np.float64)
    return M3, mask.flatten() if mask is not None else None


def _solve_homography(
    src: np.ndarray,
    dst: np.ndarray,
    ransac: bool,
    threshold_m: float,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Solve 8-DOF homography.  Returns 3×3 matrix."""
    src32 = src.astype(np.float32)
    dst32 = dst.astype(np.float32)
    threshold_deg = threshold_m / M_PER_DEG_LAT

    method = cv2.RANSAC if ransac else 0
    H, mask = cv2.findHomography(
        src32, dst32,
        method=method,
        ransacReprojThreshold=threshold_deg,
    )
    if H is None:
        return None, mask
    mask_flat = mask.flatten() if mask is not None else None
    return H.astype(np.float64), mask_flat


# ---------------------------------------------------------------------------
# Residual computation
# ---------------------------------------------------------------------------


def _compute_residuals(
    M: np.ndarray,
    pts_px: np.ndarray,
    pts_geo: np.ndarray,
    t_type: TransformType,
) -> tuple[float, float, np.ndarray]:
    """Return (rmse_m, max_residual_m, per_point_residuals_m)."""
    residuals_m = []
    for i, (px, geo_true) in enumerate(zip(pts_px, pts_geo)):
        p = np.array([px[0], px[1], 1.0])
        if t_type == TransformType.HOMOGRAPHY:
            q = M @ p
            geo_pred = q[:2] / q[2]
        elif M.shape == (2, 3):
            geo_pred = M @ p
        else:
            q = M @ p
            geo_pred = q[:2]

        d_lon = geo_pred[0] - geo_true[0]
        d_lat = geo_pred[1] - geo_true[1]
        ref_lat = geo_true[1]
        dm = math.sqrt(
            (d_lon * math.cos(math.radians(ref_lat)) * M_PER_DEG_LAT) ** 2
            + (d_lat * M_PER_DEG_LAT) ** 2
        )
        residuals_m.append(dm)

    arr = np.array(residuals_m)
    rmse = float(np.sqrt(np.mean(arr ** 2)))
    return rmse, float(arr.max()), arr


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------


def _point_confidence(
    det: BoreholeDetection,
    transform: TransformResult,
    dist_cp_px: float,
    is_interpolated: bool,
) -> tuple[float, ConfidenceLevel, list[str]]:
    flags: list[str] = []
    score = 1.0

    # Base from transform quality
    rmse = transform.rmse_m or 999
    if rmse > 20:
        score *= 0.4
        flags.append(f"high_transform_rmse_{rmse:.1f}m")
    elif rmse > 5:
        score *= 0.75

    # Detection confidence
    sym_conf = det.symbol_confidence
    score *= max(0.1, sym_conf)
    if sym_conf < 0.5:
        flags.append("low_symbol_detection_confidence")

    # Extrapolation penalty
    if is_interpolated:
        score *= 0.6
        flags.append("extrapolated_outside_cp_hull")

    # Distance from nearest CP
    if dist_cp_px > 500:
        score *= 0.8
        flags.append("far_from_control_points")

    # Threshold → level
    score = max(0.0, min(1.0, score))
    if score >= 0.75:
        level = ConfidenceLevel.HIGH
    elif score >= 0.45:
        level = ConfidenceLevel.MEDIUM
    elif score > 0.0:
        level = ConfidenceLevel.LOW
    else:
        level = ConfidenceLevel.FAILED

    return score, level, flags


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _min_dist_to_cps(pixel: PixelPoint, cp_array: np.ndarray) -> float:
    if len(cp_array) == 0:
        return float("inf")
    diffs = cp_array - np.array([pixel.x, pixel.y])
    return float(np.sqrt((diffs ** 2).sum(axis=1)).min())


def _build_convex_hull(pts: np.ndarray):
    if len(pts) < 3:
        return None
    try:
        return ConvexHull(pts)
    except Exception:
        return None


def _point_in_hull(p: np.ndarray, hull: ConvexHull) -> bool:
    """Return True if point p is inside the convex hull."""
    # Check all half-planes
    for eq in hull.equations:
        if eq[:-1] @ p + eq[-1] > 1e-10:
            return False
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _min_points(t: TransformType) -> int:
    return {
        TransformType.SIMILARITY: 2,
        TransformType.AFFINE: 3,
        TransformType.HOMOGRAPHY: 4,
        TransformType.TPS: 6,
    }[t]


def _fallback_type(n: int) -> TransformType:
    if n >= 4:
        return TransformType.HOMOGRAPHY
    if n == 3:
        return TransformType.AFFINE
    return TransformType.SIMILARITY


def _check_transform_stability(
    M: np.ndarray,
    t_type: TransformType,
    warnings: list[str],
) -> None:
    """Warn if the transform matrix appears degenerate."""
    if t_type in (TransformType.AFFINE, TransformType.SIMILARITY):
        sub = M[:2, :2]
        det = abs(np.linalg.det(sub))
        if det < 1e-12:
            warnings.append("Degenerate transform (near-zero determinant)")
    elif t_type == TransformType.HOMOGRAPHY:
        det = abs(np.linalg.det(M))
        if det < 1e-12:
            warnings.append("Degenerate homography")
        # Check for extreme perspective distortion
        if abs(M[2, 0]) + abs(M[2, 1]) > 1e-4:
            warnings.append("Strong perspective distortion detected in homography")
