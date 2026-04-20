"""
modules/alignment.py  (v2 — integrated with north arrow + footprint matching)
-----------------------------------------------------------------------------
Stage 5: Georeferencing — aligning the drawing to real-world map imagery.

Cascaded alignment strategy:
  ┌──────────────────────────────────────────────────────────────────┐
  │ LEVEL 1 — Fully automatic                                         │
  │  1a. OCR → geocoding → coarse site location                       │
  │  1b. Scale + north arrow → initialise approximate transform       │
  │  1c. Footprint matching (drawing outlines ↔ OSM buildings)        │
  │  1d. Feature matching (ORB/SIFT on edge images)                   │
  │  → Accept if RMSE < HIGH_THRESHOLD                                │
  ├──────────────────────────────────────────────────────────────────┤
  │ LEVEL 2 — Semi-automatic                                          │
  │  2a. Show scale+north overlay in UI for user confirmation         │
  │  2b. User clicks ≥3 GCP pairs (drawing pixel ↔ map lat/lon)      │
  │  2c. Re-solve; iterate until RMSE acceptable                      │
  ├──────────────────────────────────────────────────────────────────┤
  │ LEVEL 3 — Manual                                                  │
  │  3a. User provides all GCPs (from Google Maps coordinates)        │
  │  3b. Solve with user-chosen transform type                        │
  └──────────────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import (
    AlignmentMethod, ConfidenceLevel, ControlPoint,
    GeoPoint, MapTileResult, PixelPoint,
    ScaleBarResult, TransformResult, TransformType,
)
from core.config import settings
from modules.transform import (
    geo_to_map_pixel, map_pixel_to_geo, solve_transform,
)


# ---------------------------------------------------------------------------
# Level 1: Fully automatic alignment
# ---------------------------------------------------------------------------

def auto_align(
    drawing_bgr: np.ndarray,
    map_tile: MapTileResult,
    scale_result: Optional[ScaleBarResult] = None,
    north_angle_deg: Optional[float] = None,
    osm_buildings: Optional[list[dict]] = None,
) -> tuple[list[ControlPoint], Optional[TransformResult]]:
    """
    Attempt fully automatic alignment using a cascaded strategy.

    Tries in order:
      1. Footprint matching (if OSM buildings provided + scale known)
      2. Feature matching (ORB on edge images)

    Returns (control_points, transform_result_or_None).
    """
    logger.info("Attempting automatic alignment (cascade)...")

    gcps: list[ControlPoint] = []

    # --- Strategy 1: Footprint matching ---
    if osm_buildings and scale_result and scale_result.meters_per_pixel:
        try:
            from modules.footprint_match import (
                extract_drawing_footprints, match_footprints_to_osm
            )
            draw_fps = extract_drawing_footprints(drawing_bgr, scale_result)
            fp_gcps = match_footprints_to_osm(
                draw_fps, osm_buildings, scale_result, map_tile
            )
            if len(fp_gcps) >= settings.auto_align_min_gcp:
                logger.info(f"Footprint matching: {len(fp_gcps)} GCPs")
                gcps.extend(fp_gcps)
        except Exception as e:
            logger.warning(f"Footprint matching failed: {e}")

    # --- Strategy 2: Feature matching ---
    if len(gcps) < settings.auto_align_min_gcp:
        map_bgr = _load_tile_image(map_tile)
        drawing_aligned = drawing_bgr
        if north_angle_deg is not None and abs(north_angle_deg) > 1.0:
            drawing_aligned = _rotate_image(drawing_bgr, north_angle_deg)

        drawing_scaled, scale_factor = _rescale_drawing_to_map(
            drawing_aligned, map_tile, scale_result
        )
        img_pts, map_pts = _match_features(drawing_scaled, map_bgr)

        if len(img_pts) >= settings.auto_align_min_gcp:
            for img_pt, map_pt in zip(img_pts, map_pts):
                orig_x = img_pt[0] / scale_factor
                orig_y = img_pt[1] / scale_factor
                geo_pt = map_pixel_to_geo(map_pt[0], map_pt[1], map_tile)
                gcps.append(ControlPoint(
                    image_pt=PixelPoint(x=orig_x, y=orig_y),
                    geo_pt=geo_pt,
                    source="feature_cv",
                ))

    if len(gcps) < settings.auto_align_min_gcp:
        logger.warning(
            f"Auto-align: only {len(gcps)} GCPs "
            f"(need {settings.auto_align_min_gcp}). Falling back to semi-auto."
        )
        return gcps, None

    try:
        transform = solve_transform(
            gcps,
            preferred_type=TransformType.HOMOGRAPHY if len(gcps) >= 4 else TransformType.AFFINE,
            alignment_method=AlignmentMethod.HYBRID,
        )
    except Exception as e:
        logger.warning(f"Auto-align transform solve failed: {e}")
        return gcps, None

    if transform.confidence == ConfidenceLevel.FAILED:
        return gcps, None

    logger.info(
        f"Auto-align succeeded: {len(gcps)} GCPs, "
        f"RMSE={transform.rmse_meters:.2f}m, conf={transform.confidence.value}"
    )
    return gcps, transform


def align_from_scale_and_north(
    drawing_bgr: np.ndarray,
    map_tile: MapTileResult,
    scale_result: ScaleBarResult,
    north_angle_deg: float,
    site_center: GeoPoint,
) -> Optional[TransformResult]:
    """
    Construct an approximate transform from scale + north arrow only.
    Returns TransformResult with LOW confidence (no GCP validation).
    Used to overlay drawing in UI before manual GCPs are added.
    """
    if not scale_result.meters_per_pixel:
        logger.warning("No meters_per_pixel in scale result; cannot build transform.")
        return None

    map_mpp  = map_tile.meters_per_pixel
    draw_mpp = scale_result.meters_per_pixel
    if draw_mpp <= 0 or map_mpp <= 0:
        return None

    pixel_ratio = draw_mpp / map_mpp
    theta   = math.radians(-north_angle_deg)
    cos_t   = math.cos(theta) * pixel_ratio
    sin_t   = math.sin(theta) * pixel_ratio

    map_cx = map_tile.width_px  / 2
    map_cy = map_tile.height_px / 2
    draw_cx = drawing_bgr.shape[1] / 2
    draw_cy = drawing_bgr.shape[0] / 2

    tx_px = map_cx - (cos_t * draw_cx - sin_t * draw_cy)
    ty_px = map_cy - (sin_t * draw_cx + cos_t * draw_cy)

    bbox = map_tile.geo_bbox
    deg_per_px_lon = (bbox.east  - bbox.west)  / map_tile.width_px
    deg_per_px_lat = (bbox.north - bbox.south) / map_tile.height_px

    a_geo   =  cos_t * deg_per_px_lon
    b_geo   = -sin_t * deg_per_px_lon
    tx_geo  =  bbox.west  + tx_px * deg_per_px_lon

    c_geo   = -sin_t * deg_per_px_lat
    d_geo   = -cos_t * deg_per_px_lat
    ty_geo  =  bbox.north - ty_px * deg_per_px_lat

    matrix = [a_geo, b_geo, tx_geo, c_geo, d_geo, ty_geo]

    return TransformResult(
        transform_type=TransformType.AFFINE,
        alignment_method=AlignmentMethod.SCALE_NORTH,
        matrix=matrix,
        num_control_points=0,
        rmse_pixels=0.0, rmse_meters=0.0,
        scale_m_per_px=float(draw_mpp),
        rotation_deg=float(north_angle_deg),
        confidence=ConfidenceLevel.LOW,
        warnings=["Scale+north-only transform: no GCP validation."],
    )


# ---------------------------------------------------------------------------
# Level 2: GCP-based refinement
# ---------------------------------------------------------------------------

def refine_with_gcps(
    existing_gcps: list[ControlPoint],
    new_gcps: list[ControlPoint],
    preferred_type: Optional[TransformType] = None,
) -> TransformResult:
    """Add user GCPs and re-solve."""
    all_gcps = existing_gcps + new_gcps
    active   = [g for g in all_gcps if g.enabled]
    logger.info(f"Refining transform: {len(active)} total GCPs ({len(new_gcps)} new)")

    method = (AlignmentMethod.HYBRID if existing_gcps
              else AlignmentMethod.MANUAL_GCP)
    return solve_transform(active, preferred_type=preferred_type,
                           alignment_method=method)


def recommend_transform_type(n_gcps: int, rmse_m: float) -> TransformType:
    if n_gcps < 3:   return TransformType.SIMILARITY
    if n_gcps < 4:   return TransformType.AFFINE
    if rmse_m < settings.rmse_high_threshold_m:  return TransformType.AFFINE
    if n_gcps >= 4:  return TransformType.HOMOGRAPHY
    return TransformType.AFFINE


# ---------------------------------------------------------------------------
# OCR-assisted GCP seeding
# ---------------------------------------------------------------------------

def gcps_from_ocr_geocoding(
    road_names: list[str],
    geocoding_results: list,
    drawing_text_regions: list,
) -> list[ControlPoint]:
    """
    Seed GCPs from OCR-detected road name positions and their geocoded coords.
    These are WEAK GCPs — supplement with manual GCPs for production use.
    """
    gcps = []
    geo_lookup = {
        site.name: site.center
        for site in geocoding_results if site.name
    }
    for region in drawing_text_regions:
        for name, geo_pt in geo_lookup.items():
            if region.text.strip() in name or name in region.text.strip():
                gcps.append(ControlPoint(
                    image_pt=region.bbox.center,
                    geo_pt=geo_pt,
                    source="ocr_geocoding",
                ))
                break
    logger.info(f"OCR-geocoding seeded {len(gcps)} weak GCPs.")
    return gcps


# ---------------------------------------------------------------------------
# Feature matching (ORB + RANSAC)
# ---------------------------------------------------------------------------

def _match_features(
    drawing_bgr: np.ndarray,
    map_bgr: np.ndarray,
    max_matches: int = 50,
) -> tuple[list, list]:
    gray_draw = cv2.cvtColor(drawing_bgr, cv2.COLOR_BGR2GRAY)
    gray_map  = cv2.cvtColor(map_bgr,     cv2.COLOR_BGR2GRAY)
    gray_draw = cv2.Canny(gray_draw, 30, 100)
    gray_map  = cv2.Canny(gray_map,  30, 100)

    orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8, edgeThreshold=15)
    kp1, des1 = orb.detectAndCompute(gray_draw, None)
    kp2, des2 = orb.detectAndCompute(gray_map,  None)

    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return [], []

    bf   = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw  = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw if len((m,n)) == 2 and m.distance < 0.75 * n.distance]

    if len(good) < 4:
        return [], []

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])

    if len(src_pts) >= 4:
        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = mask.ravel() == 1
            src_pts = src_pts[inliers]
            dst_pts = dst_pts[inliers]

    if len(src_pts) > max_matches:
        idx = np.random.choice(len(src_pts), max_matches, replace=False)
        src_pts, dst_pts = src_pts[idx], dst_pts[idx]

    logger.info(f"Feature matching: {len(src_pts)} inlier matches.")
    return src_pts.tolist(), dst_pts.tolist()


def _rescale_drawing_to_map(
    drawing_bgr: np.ndarray,
    map_tile: MapTileResult,
    scale_result: Optional[ScaleBarResult],
) -> tuple[np.ndarray, float]:
    if scale_result and scale_result.meters_per_pixel:
        factor = map_tile.meters_per_pixel / scale_result.meters_per_pixel
    else:
        dh, dw = drawing_bgr.shape[:2]
        factor = min(map_tile.width_px / dw, map_tile.height_px / dh)

    factor = max(0.05, min(factor, 20.0))
    new_w  = int(drawing_bgr.shape[1] * factor)
    new_h  = int(drawing_bgr.shape[0] * factor)
    if new_w < 10 or new_h < 10:
        return drawing_bgr, 1.0

    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(drawing_bgr, (new_w, new_h), interpolation=interp), factor


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _load_tile_image(tile: MapTileResult) -> np.ndarray:
    from PIL import Image
    img = Image.open(tile.image_path).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
