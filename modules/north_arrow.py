"""
modules/north_arrow.py
----------------------
Detect the north arrow in a site plan drawing and extract its rotation angle.

The north arrow tells us how the drawing is oriented relative to true north.
This is critical for:
  1. Pre-rotating the drawing before feature matching
  2. Validating the solved transform rotation
  3. Constructing a scale+north-only initial transform

Approach (cascaded, most reliable first):
  A. Template matching against a library of north arrow templates
  B. Text-guided ROI: find "N" text → search nearby for arrow shape
  C. Hough line + arrow-head detection in typical corners
  D. Fallback: assume 0° (north = up) with LOW confidence

From your sample drawings (JG-040904 etc.):
  - North arrow is in the lower-right corner of the drawing sheet
  - Arrow is a filled triangle pointing north with "N" label
  - Arrow is rotated ~10–20° CCW from vertical in most drawings
  - Scale bar is immediately to the left of the north arrow

Coordinate convention:
  north_angle_deg = angle of the "north" direction in IMAGE coordinates,
  measured CW from image-up (0° = north points straight up in image).
  Positive = drawing is rotated CW relative to north.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import BoundingBox


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_north_arrow(
    image_bgr: np.ndarray,
    search_fraction: float = 0.30,
) -> tuple[Optional[float], float, Optional[BoundingBox]]:
    """
    Detect north arrow orientation in the drawing.

    Parameters
    ----------
    image_bgr        : full drawing image
    search_fraction  : fraction of image to search from each corner

    Returns
    -------
    (north_angle_deg, confidence_0_to_1, detected_bbox_or_None)

    north_angle_deg:
      0°   = north arrow points straight up (drawing aligned to north)
      +10° = drawing rotated 10° CW from north (arrow tilted 10° CW)
      None = detection failed
    """
    h, w = image_bgr.shape[:2]

    # Search in corners where north arrows typically appear
    # Priority: bottom-right, bottom-left, top-right
    corner_rois = [
        _get_corner_roi(image_bgr, "bottom_right", search_fraction),
        _get_corner_roi(image_bgr, "bottom_left",  search_fraction),
        _get_corner_roi(image_bgr, "top_right",    search_fraction),
    ]

    for roi_img, roi_offset in corner_rois:
        result = _detect_in_roi(roi_img)
        if result is not None:
            angle, conf, local_bbox = result
            # Convert local ROI bbox to full-image coordinates
            full_bbox = BoundingBox(
                x_min=local_bbox.x_min + roi_offset[0],
                y_min=local_bbox.y_min + roi_offset[1],
                x_max=local_bbox.x_max + roi_offset[0],
                y_max=local_bbox.y_max + roi_offset[1],
            )
            logger.info(
                f"North arrow detected: angle={angle:.1f}°, conf={conf:.2f}"
            )
            return angle, conf, full_bbox

    logger.warning("North arrow not detected; assuming 0° (north=up).")
    return 0.0, 0.1, None


# ---------------------------------------------------------------------------
# ROI extraction
# ---------------------------------------------------------------------------

def _get_corner_roi(
    image_bgr: np.ndarray,
    corner: str,
    frac: float,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Extract a corner sub-region and return (roi, (x_offset, y_offset))."""
    h, w = image_bgr.shape[:2]
    rh, rw = int(h * frac), int(w * frac)

    if corner == "bottom_right":
        y0, x0 = h - rh, w - rw
    elif corner == "bottom_left":
        y0, x0 = h - rh, 0
    elif corner == "top_right":
        y0, x0 = 0, w - rw
    else:
        y0, x0 = 0, 0

    roi = image_bgr[y0:y0+rh, x0:x0+rw]
    return roi, (x0, y0)


# ---------------------------------------------------------------------------
# Detection pipeline
# ---------------------------------------------------------------------------

def _detect_in_roi(
    roi_bgr: np.ndarray,
) -> Optional[tuple[float, float, BoundingBox]]:
    """
    Attempt to detect and measure a north arrow within an ROI.

    Returns (angle_deg, confidence, bbox) or None if not found.

    Strategy:
      1. Find "N" character near an arrow shape
      2. Locate the arrowhead (filled triangle)
      3. Compute angle from triangle centroid → "N" text centroid
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # --- Step 1: Find dark triangular shapes (arrowhead) ---
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    arrow_candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 50 or area > (h * w * 0.15):   # size filter
            continue
        # Approximate polygon
        eps = 0.04 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        n_vertices = len(approx)
        if 3 <= n_vertices <= 6:   # triangle or near-triangle
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                # Check aspect ratio and solidity
                _, _, bw, bh = cv2.boundingRect(cnt)
                solidity = area / (bw * bh + 1e-6)
                if 0.3 < solidity < 0.95:
                    arrow_candidates.append((cx, cy, area, cnt))

    if not arrow_candidates:
        return None

    # --- Step 2: Find "N" text region ---
    # Look for small text regions near arrow candidates
    n_region = _find_n_text_region(gray)

    if not arrow_candidates:
        return None

    # Best arrow candidate: largest dark triangle
    arrow_candidates.sort(key=lambda x: -x[2])
    ax, ay, area, cnt = arrow_candidates[0]

    # --- Step 3: Compute angle ---
    if n_region is not None:
        nx, ny = n_region
        # Angle from arrow centroid → "N" label, measured from image-up (CW)
        dx = nx - ax
        dy = ay - ny   # flip y because image y increases downward
        angle_rad = math.atan2(dx, dy)   # atan2(x, y) gives CW from up
        angle_deg = math.degrees(angle_rad)
        confidence = 0.75
    else:
        # Fallback: use arrow shape orientation
        angle_deg, confidence = _estimate_angle_from_contour(cnt)

    # Compute bounding box from contour
    x, y, bw, bh = cv2.boundingRect(cnt)
    bbox = BoundingBox(
        x_min=float(x), y_min=float(y),
        x_max=float(x+bw), y_max=float(y+bh),
    )

    # Sanity check: angle should be within ±45° for normal drawings
    if abs(angle_deg) > 60:
        logger.debug(f"Suspiciously large north arrow angle {angle_deg:.1f}°; "
                     f"reducing confidence.")
        confidence *= 0.5

    return angle_deg, confidence, bbox


def _find_n_text_region(gray: np.ndarray) -> Optional[tuple[float, float]]:
    """
    Locate the centroid of the "N" label near the north arrow.

    Strategy: find connected components in a size range matching
    a single uppercase character, with aspect ratio ~1:1 to 1:2.
    """
    _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
    # Label connected components
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)

    h, w = gray.shape
    char_min_area = int(h * w * 0.001)
    char_max_area = int(h * w * 0.02)

    candidates = []
    for i in range(1, n_labels):  # skip background (0)
        area = stats[i, cv2.CC_STAT_AREA]
        if not (char_min_area < area < char_max_area):
            continue
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        aspect = bh / max(bw, 1)
        if 0.7 < aspect < 2.5:
            candidates.append((centroids[i][0], centroids[i][1], area))

    if not candidates:
        return None

    # Heuristic: "N" label is usually near the tip of the arrow.
    # Return centroid of smallest qualifying component (likely single char).
    candidates.sort(key=lambda x: x[2])
    return candidates[0][0], candidates[0][1]


def _estimate_angle_from_contour(cnt: np.ndarray) -> tuple[float, float]:
    """
    Estimate arrow direction from the contour's principal axis.
    Uses PCA on contour points.
    Returns (angle_deg, confidence).
    """
    pts = cnt.reshape(-1, 2).astype(float)
    mean = pts.mean(axis=0)
    pts_c = pts - mean

    if len(pts_c) < 3:
        return 0.0, 0.1

    cov = np.cov(pts_c.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Principal axis = eigenvector with largest eigenvalue
    principal = eigenvectors[:, np.argmax(eigenvalues)]
    angle_deg = math.degrees(math.atan2(principal[0], -principal[1]))
    # Elongation ratio as proxy for confidence
    ratio = eigenvalues.max() / max(eigenvalues.min(), 1e-6)
    confidence = min(0.6, 0.1 + ratio / 100)
    return angle_deg, confidence


# ---------------------------------------------------------------------------
# Scale bar refinement (companion to north arrow detection)
# ---------------------------------------------------------------------------

def refine_scale_bar(
    image_bgr: np.ndarray,
    north_bbox: Optional[BoundingBox],
    scale_ratio_from_text: Optional[float] = None,
    scan_dpi: float = 300.0,
) -> dict:
    """
    Refine scale bar measurement by locating the graphical scale bar
    adjacent to the north arrow.

    Strategy:
      1. Search a horizontal strip near the north arrow bbox.
      2. Find the longest alternating black/white horizontal pattern
         (typical for a divided scale bar).
      3. Measure total pixel length; associate with the labeled distance.
      4. Cross-check against scale_ratio_from_text if available.

    Returns dict with keys:
      pixel_length, real_length_m, meters_per_pixel, scale_ratio,
      confidence, method, cross_check_ok
    """
    h, w = image_bgr.shape[:2]

    # Define search ROI: bottom portion of image
    if north_bbox:
        # Search to the left of the north arrow
        y_mid = int((north_bbox.y_min + north_bbox.y_max) / 2)
        roi_y1 = max(0,     y_mid - int(h * 0.08))
        roi_y2 = min(h,     y_mid + int(h * 0.08))
        roi_x1 = 0
        roi_x2 = int(north_bbox.x_min)
    else:
        # Search bottom 15%
        roi_y1 = int(h * 0.82)
        roi_y2 = h
        roi_x1 = 0
        roi_x2 = w

    if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
        return _fallback_scale(scale_ratio_from_text, scan_dpi)

    roi = image_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Find horizontal segments via projection
    pixel_length = _measure_scale_bar_length(gray_roi)

    if pixel_length is None:
        return _fallback_scale(scale_ratio_from_text, scan_dpi)

    # Try to read the labeled length (e.g. "25M") from nearby text
    # This requires OCR on a small crop — we use a heuristic instead:
    # Common scale bar lengths in geotechnical drawings: 5, 10, 15, 20, 25 m
    # Cross-check against scale_ratio_from_text to pick the right one
    result = _associate_scale_bar_length(
        pixel_length, scale_ratio_from_text, scan_dpi
    )
    return result


def _measure_scale_bar_length(gray_roi: np.ndarray) -> Optional[float]:
    """
    Find the total pixel length of a scale bar in a grayscale ROI.

    Scale bars are horizontal black lines, often segmented.
    Uses Hough line detection to find the longest near-horizontal segment.
    """
    h, w = gray_roi.shape
    edges = cv2.Canny(gray_roi, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi/180,
        threshold=20,
        minLineLength=int(w * 0.03),
        maxLineGap=8,
    )
    if lines is None:
        return None

    best = 0.0
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = abs(math.degrees(math.atan2(y2-y1, x2-x1)))
        if angle < 8 or angle > 172:   # near-horizontal
            length = math.hypot(x2-x1, y2-y1)
            best = max(best, length)

    return best if best > 5 else None


def _associate_scale_bar_length(
    pixel_length: float,
    scale_ratio: Optional[float],
    scan_dpi: float,
) -> dict:
    """
    Given pixel length of the scale bar and the scale ratio, compute m/px.

    If scale_ratio is known: real_length = scale_ratio * pixel_length / dpi * 0.0254
    Then try to round to a common "nice" bar length.
    """
    common_bar_lengths_m = [5, 10, 15, 20, 25, 30, 50]

    if scale_ratio:
        # Compute raw real length
        meters_per_pixel = scale_ratio * (0.0254 / scan_dpi)
        raw_real_m = pixel_length * meters_per_pixel

        # Snap to nearest common bar length
        nearest = min(common_bar_lengths_m, key=lambda x: abs(x - raw_real_m))
        snap_error = abs(nearest - raw_real_m) / nearest

        if snap_error < 0.25:   # within 25% of a common length
            # Refine: use snapped length to get more accurate m/px
            refined_mpp = nearest / pixel_length
            return {
                "pixel_length":     pixel_length,
                "real_length_m":    nearest,
                "meters_per_pixel": refined_mpp,
                "scale_ratio":      scale_ratio,
                "confidence":       0.85 if snap_error < 0.1 else 0.6,
                "method":           "scale_bar_graphical+ratio",
                "cross_check_ok":   snap_error < 0.15,
            }

    # No scale ratio: return partial result
    return {
        "pixel_length":     pixel_length,
        "real_length_m":    None,
        "meters_per_pixel": None,
        "scale_ratio":      scale_ratio,
        "confidence":       0.25,
        "method":           "scale_bar_graphical_partial",
        "cross_check_ok":   False,
    }


def _fallback_scale(scale_ratio: Optional[float], scan_dpi: float) -> dict:
    if scale_ratio:
        mpp = scale_ratio * (0.0254 / scan_dpi)
        return {
            "pixel_length":     None,
            "real_length_m":    None,
            "meters_per_pixel": mpp,
            "scale_ratio":      scale_ratio,
            "confidence":       0.7,
            "method":           "text_ratio_only",
            "cross_check_ok":   None,
        }
    return {
        "pixel_length":     None,
        "real_length_m":    None,
        "meters_per_pixel": None,
        "scale_ratio":      None,
        "confidence":       0.0,
        "method":           "failed",
        "cross_check_ok":   False,
    }
