"""
modules/drawing_parser.py
-------------------------
High-level drawing analysis: combines OCR, scale, north arrow, and
footprint extraction into a single structured result.

This module runs in Stage 2 (extended) and populates additional
fields in PipelineResult that guide the alignment stage:

  - Parsed scale bar → ScaleBarResult with refined meters_per_pixel
  - North arrow angle → stored in ProjectMetadata.north_angle_deg
  - Title block extraction → project name, drawing number, date
  - Site boundary polygon → approximate site footprint in pixels

Design note for your Sino Geotechnology drawings:
  Layout observed in the four sample images:
  ┌─────────────────────────────────────────────────────┐
  │ [Title block - left strip]   [Drawing content area] │
  │  - Logo (SINO GEOTECH)       - Building footprints  │
  │  - Project name              - BH symbols + labels  │
  │  - Drawing number (JG-XXXXXX)- Road names           │
  │  - Date                      - Scale bar (lower-R)  │
  │  - Scale ratio text          - North arrow (lower-R)│
  └─────────────────────────────────────────────────────┘

The title block occupies the left ~15% and bottom ~15% of the sheet.
"""
from __future__ import annotations

import re
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import (
    BoundingBox, DrawingTextResult, ProjectMetadata,
    ScaleBarResult, SourceImageMetadata,
)
from modules.north_arrow import detect_north_arrow, refine_scale_bar
from modules.ocr import _parse_scale_text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_drawing(
    image_bgr: np.ndarray,
    text_result: DrawingTextResult,
    meta: SourceImageMetadata,
    project: ProjectMetadata,
) -> tuple[ProjectMetadata, ScaleBarResult, BoundingBox]:
    """
    Full drawing analysis combining all structural extraction steps.

    Returns
    -------
    (updated_project, refined_scale_result, content_area_bbox)

    updated_project      : ProjectMetadata with north_angle_deg, scale_ratio,
                           drawing_no, project_name filled from drawing
    refined_scale_result : ScaleBarResult with meters_per_pixel from
                           graphical scale bar (more accurate than text alone)
    content_area_bbox    : Pixel bounding box of the drawing content area
                           (excluding title block border)
    """
    h, w = image_bgr.shape[:2]

    # --- 1. Detect title block and isolate content area ---
    title_bbox, content_bbox = _detect_title_block(image_bgr)
    logger.debug(f"Title block: {title_bbox}")
    logger.debug(f"Content area: {content_bbox}")

    # --- 2. Extract project metadata from title block ---
    project = _extract_title_block_metadata(text_result, project)

    # --- 3. Detect north arrow ---
    north_angle, north_conf, north_bbox = detect_north_arrow(image_bgr)
    if north_angle is not None and north_conf > 0.3:
        project = project.model_copy(update={"north_angle_deg": north_angle})
        logger.info(f"North arrow: {north_angle:.1f}° (conf={north_conf:.2f})")
    else:
        logger.warning("North arrow undetected; alignment may need manual rotation.")

    # --- 4. Refine scale bar ---
    # Start with text-based scale ratio
    text_scale = None
    if text_result.scale_text:
        text_scale = _parse_scale_text(text_result.scale_text)

    text_ratio = text_scale.scale_ratio if text_scale else project.scale_ratio

    refined = refine_scale_bar(
        image_bgr,
        north_bbox=north_bbox,
        scale_ratio_from_text=text_ratio,
        scan_dpi=meta.dpi or 300.0,
    )
    refined_scale = ScaleBarResult(
        pixel_length=refined.get("pixel_length"),
        real_length_m=refined.get("real_length_m"),
        meters_per_pixel=refined.get("meters_per_pixel"),
        scale_ratio=refined.get("scale_ratio"),
        confidence=refined.get("confidence", 0.0),
        method=refined.get("method", "unknown"),
    )

    # Update project scale_ratio if not already set
    if refined_scale.scale_ratio and not project.scale_ratio:
        project = project.model_copy(
            update={"scale_ratio": refined_scale.scale_ratio}
        )

    return project, refined_scale, content_bbox


def detect_site_boundary(
    image_bgr: np.ndarray,
    content_bbox: BoundingBox,
) -> Optional[list[tuple[float, float]]]:
    """
    Detect the dashed or dash-dot boundary line that typically outlines
    the site/lot boundary in Taiwanese geotechnical drawings.

    In your sample drawings, the site boundary is drawn as a dash-dot line
    (like "─ · ─ · ─") forming a closed rectangle around the building(s).

    Returns list of (x, y) pixel vertices of the boundary polygon, or None.

    This boundary is useful because:
      - Its corners can be used as GCPs if geo-referenced
      - Its shape can be matched to cadastral data or OSM land-use parcels
      - It defines the search region for borehole symbols
    """
    h, w = image_bgr.shape[:2]

    # Restrict to content area
    cx1 = int(content_bbox.x_min)
    cy1 = int(content_bbox.y_min)
    cx2 = int(content_bbox.x_max)
    cy2 = int(content_bbox.y_max)
    roi = image_bgr[cy1:cy2, cx1:cx2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Dash-dot lines: detect with morphological hit-or-miss on horizontal
    # and vertical dash patterns. Approximation: find long lines with
    # periodic gaps (Hough + gap filtering).
    edges = cv2.Canny(gray, 30, 100)

    # Detect long lines (likely boundary)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi/180,
        threshold=50,
        minLineLength=int(min(cx2-cx1, cy2-cy1) * 0.25),
        maxLineGap=20,    # allow gaps (dashes)
    )
    if lines is None:
        return None

    # Cluster into 4 boundary sides (top, bottom, left, right)
    horizontals = []
    verticals   = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
        if angle < 15 or angle > 165:
            horizontals.append((x1+cx1, y1+cy1, x2+cx1, y2+cy1))
        elif 75 < angle < 105:
            verticals.append((x1+cx1, y1+cy1, x2+cx1, y2+cy1))

    if len(horizontals) < 2 or len(verticals) < 2:
        return None

    # Find extreme lines to form rectangle
    def y_of(line):
        return (line[1] + line[3]) / 2
    def x_of(line):
        return (line[0] + line[2]) / 2

    top_line    = min(horizontals, key=y_of)
    bottom_line = max(horizontals, key=y_of)
    left_line   = min(verticals,   key=x_of)
    right_line  = max(verticals,   key=x_of)

    top_y    = y_of(top_line)
    bottom_y = y_of(bottom_line)
    left_x   = x_of(left_line)
    right_x  = x_of(right_line)

    if bottom_y - top_y < 50 or right_x - left_x < 50:
        return None

    boundary = [
        (left_x, top_y), (right_x, top_y),
        (right_x, bottom_y), (left_x, bottom_y),
    ]
    logger.info(f"Site boundary detected: {[f'({x:.0f},{y:.0f})' for x,y in boundary]}")
    return boundary


# ---------------------------------------------------------------------------
# Title block parsing
# ---------------------------------------------------------------------------

def _detect_title_block(
    image_bgr: np.ndarray,
) -> tuple[BoundingBox, BoundingBox]:
    """
    Identify the title block region (left strip + bottom strip).

    Strategy:
      1. Look for the outer border rectangle (solid thick line)
      2. Identify internal horizontal/vertical lines creating the title block grid
      3. Content area = everything inside the outer border, minus title block

    Fallback heuristic (if border detection fails):
      - Title block = left 18% + bottom 18% of the sheet
      - Content area = remaining 82% × 82% rectangle
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Detect long vertical line near left edge (title block divider)
    left_strip_frac  = 0.22
    bottom_strip_frac = 0.20

    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=100,
        minLineLength=int(h * 0.4),
        maxLineGap=15,
    )

    left_divider_x  = int(w * left_strip_frac)
    bottom_divider_y = int(h * (1 - bottom_strip_frac))

    if lines is not None:
        # Find near-vertical lines in left 30% of image
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if 75 < angle < 105:   # near-vertical
                lx = (x1 + x2) / 2
                if w * 0.10 < lx < w * 0.35:
                    left_divider_x = int(lx)
                    break
        # Find near-horizontal line in bottom 25%
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 15 or angle > 165:
                ly = (y1 + y2) / 2
                if h * 0.70 < ly < h * 0.95:
                    bottom_divider_y = int(ly)
                    break

    title_bbox = BoundingBox(
        x_min=0, y_min=0,
        x_max=float(left_divider_x), y_max=float(h),
    )
    content_bbox = BoundingBox(
        x_min=float(left_divider_x), y_min=0,
        x_max=float(w), y_max=float(bottom_divider_y),
    )
    return title_bbox, content_bbox


def _extract_title_block_metadata(
    text_result: DrawingTextResult,
    project: ProjectMetadata,
) -> ProjectMetadata:
    """
    Parse project metadata from OCR text regions.

    Looks for patterns common to Sino Geotechnology drawing title blocks:
      - Drawing number: JG-XXXXXX
      - Scale text: SCALE=1:XXX or 比例 1:XXX
      - Date: YYYY/MM or YYYY年MM月
      - Project name: various patterns
    """
    updates = {}

    DRAWING_NO_PATTERN = re.compile(
        r"\b(JG-?\d{6}|[A-Z]{2}-\d{5,8})\b", re.IGNORECASE
    )
    DATE_PATTERN = re.compile(
        r"(\d{4})[/年\-](\d{1,2})"
    )
    SCALE_PATTERN = re.compile(
        r"1\s*[:/]\s*(\d{2,5})"
    )

    for region in text_result.regions:
        t = region.text.strip()

        # Drawing number
        if not updates.get("drawing_no") and not project.drawing_no:
            m = DRAWING_NO_PATTERN.search(t)
            if m:
                updates["drawing_no"] = m.group(1)

        # Date
        if not updates.get("drawing_date") and not project.drawing_date:
            m = DATE_PATTERN.search(t)
            if m:
                updates["drawing_date"] = f"{m.group(1)}/{int(m.group(2)):02d}"

        # Scale
        if not updates.get("scale_ratio") and not project.scale_ratio:
            m = SCALE_PATTERN.search(t)
            if m:
                updates["scale_ratio"] = float(m.group(1))

    if updates:
        project = project.model_copy(update=updates)
        logger.debug(f"Title block metadata: {updates}")

    return project
