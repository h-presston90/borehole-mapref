"""
modules/coarse_align.py
-----------------------
Coarse alignment via scale-constrained edge-map template matching.

WHY this works better than ORB for drawings vs satellite:
  - Both images converted to edge maps → same visual domain
  - Scale is known from scale bar → search space = translation + small rotation
  - Canny edges from line drawings are crisp; ORB descriptors are not
  - No descriptor matching required at all

Pipeline role:
  Called after map tile is fetched and scale/north are known.
  Returns pixel offset (and score) so the pipeline can auto-generate
  2–3 GCPs without any user clicks when score is high enough.

Score thresholds (configurable in config.py):
  >= 0.55  AUTO: generate GCPs from offset, proceed
  0.30–0.54 SEMI: show overlay, ask user to add 2 GCPs
  <  0.30  MANUAL: skip, fall straight to 4-GCP manual workflow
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
from modules.transform import map_pixel_to_geo, solve_transform


# ── Thresholds ───────────────────────────────────────────────────────────────
AUTO_SCORE   = 0.55   # above this → auto-proceed
SEMI_SCORE   = 0.30   # above this → show overlay, ask for 2 GCPs
EDGE_SIGMA   = 1.0    # Gaussian blur sigma before Canny
CANNY_LO     = 25
CANNY_HI     = 80
SEARCH_FRAC  = 0.35   # restrict template search to centre ± this fraction


# ── Public API ───────────────────────────────────────────────────────────────

def coarse_align(
    drawing_bgr:  np.ndarray,
    map_tile:     MapTileResult,
    scale_result: ScaleBarResult,
    north_deg:    float = 0.0,
) -> tuple[float, float, float]:
    """
    Find the translation that best overlays the drawing on the map tile.

    Returns (offset_x_px, offset_y_px, match_score_0_to_1).
    offset_x/y are in MAP-TILE pixel space: the top-left corner of the
    warped drawing lands at (offset_x, offset_y) on the tile.

    Caller converts to GCPs via map_pixel_to_geo().
    Returns (0, 0, 0.0) if alignment is not possible.
    """
    if not scale_result or not scale_result.meters_per_pixel:
        logger.warning("Coarse align: no scale info — skipping.")
        return 0.0, 0.0, 0.0

    draw_warped = _warp_drawing(drawing_bgr, map_tile, scale_result, north_deg)
    if draw_warped is None:
        return 0.0, 0.0, 0.0

    draw_edges = _make_edges(draw_warped)
    map_edges  = _make_edges(_load_map_bgr(map_tile))

    mh, mw = map_edges.shape
    th, tw = draw_edges.shape

    if th >= mh or tw >= mw:
        logger.warning("Coarse align: warped drawing larger than tile — skipping.")
        return 0.0, 0.0, 0.0

    result = cv2.matchTemplate(
        map_edges.astype(np.float32),
        draw_edges.astype(np.float32),
        cv2.TM_CCOEFF_NORMED,
    )

    # Restrict search to central region only
    pad_y = int((mh - th) * SEARCH_FRAC)
    pad_x = int((mw - tw) * SEARCH_FRAC)
    cy0 = max(0, (mh - th) // 2 - pad_y)
    cy1 = min(result.shape[0], (mh - th) // 2 + pad_y + 1)
    cx0 = max(0, (mw - tw) // 2 - pad_x)
    cx1 = min(result.shape[1], (mw - tw) // 2 + pad_x + 1)

    if cy0 >= cy1 or cx0 >= cx1:
        return 0.0, 0.0, 0.0

    roi = result[cy0:cy1, cx0:cx1]
    _, score, _, loc = cv2.minMaxLoc(roi)
    best_x = float(loc[0] + cx0)
    best_y = float(loc[1] + cy0)
    score  = float(score)

    logger.info(
        f"Coarse align: score={score:.3f}  "
        f"offset=({best_x:.0f}, {best_y:.0f})  "
        f"{'AUTO' if score >= AUTO_SCORE else 'SEMI' if score >= SEMI_SCORE else 'MANUAL'}"
    )
    return best_x, best_y, score


def gcps_from_coarse_align(
    offset_x: float, offset_y: float,
    drawing_bgr: np.ndarray,
    map_tile: MapTileResult,
    scale_result: ScaleBarResult,
    north_deg: float = 0.0,
    n_gcps: int = 4,
) -> list[ControlPoint]:
    """
    Generate ControlPoints from a coarse-align result.

    Places GCPs at drawing corners, maps them through the estimated
    transform to geographic coordinates.

    n_gcps: how many corners to use (4 = all corners; 2 = top-left + bottom-right)
    """
    if not scale_result.meters_per_pixel:
        return []

    ratio  = map_tile.meters_per_pixel / scale_result.meters_per_pixel
    theta  = math.radians(-north_deg)
    cos_t  = math.cos(theta) * ratio
    sin_t  = math.sin(theta) * ratio

    dh, dw = drawing_bgr.shape[:2]

    # Drawing corners in warped space
    corners_draw = [(0, 0), (dw, 0), (dw, dh), (0, dh)]
    if n_gcps == 2:
        corners_draw = [(0, 0), (dw, dh)]

    gcps = []
    for ix, iy in corners_draw[:n_gcps]:
        # Apply rotation
        wx =  cos_t * ix - sin_t * iy
        wy =  sin_t * ix + cos_t * iy
        # Translate to tile pixel
        map_px = offset_x + wx
        map_py = offset_y + wy
        # Convert to geo
        geo = map_pixel_to_geo(map_px, map_py, map_tile)
        gcps.append(ControlPoint(
            image_pt=PixelPoint(x=float(ix), y=float(iy)),
            geo_pt=geo,
            source="coarse_align",
        ))

    return gcps


def score_description(score: float) -> tuple[str, str]:
    """Return (level, human_message) for a coarse-align score."""
    if score >= AUTO_SCORE:
        return "AUTO", "Alignment looks good — proceeding automatically."
    if score >= SEMI_SCORE:
        return "SEMI", "Moderate match — please add 2 GCPs to confirm."
    return "MANUAL", "Low confidence — please click 4 GCPs on the map."


# ── Internals ────────────────────────────────────────────────────────────────

def _warp_drawing(
    drawing_bgr:  np.ndarray,
    map_tile:     MapTileResult,
    scale_result: ScaleBarResult,
    north_deg:    float,
) -> Optional[np.ndarray]:
    """Scale and rotate drawing to match map tile resolution."""
    ratio = map_tile.meters_per_pixel / scale_result.meters_per_pixel
    # Safety: ratio too extreme means scale is wrong
    if not (0.05 < ratio < 20):
        logger.warning(f"Coarse align: implausible scale ratio {ratio:.3f}")
        return None

    dh, dw = drawing_bgr.shape[:2]
    new_w = max(1, int(dw * ratio))
    new_h = max(1, int(dh * ratio))
    interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
    scaled = cv2.resize(drawing_bgr, (new_w, new_h), interpolation=interp)

    if abs(north_deg) > 0.5:
        M = cv2.getRotationMatrix2D((new_w / 2, new_h / 2), north_deg, 1.0)
        scaled = cv2.warpAffine(
            scaled, M, (new_w, new_h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    return scaled


def _make_edges(img_bgr: np.ndarray) -> np.ndarray:
    """Compute normalised Canny edge map."""
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (0, 0), EDGE_SIGMA)
    edges = cv2.Canny(blur, CANNY_LO, CANNY_HI)
    return edges


def _load_map_bgr(tile: MapTileResult) -> np.ndarray:
    from PIL import Image
    img = Image.open(tile.image_path).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
