"""
modules/site_boundary.py
------------------------
Extract the site/lot boundary polygon from a geotechnical drawing.

The site boundary in Taiwanese geotechnical drawings is typically:
  - A dashed or dash-dot rectangle enclosing the building footprint
  - Drawn with a heavier or different line type than interior walls
  - Labels A-A', B-B', C-C' at section cut lines near the boundary

This module extracts the boundary polygon and computes:
  1. The site boundary in pixel coordinates
  2. Each borehole's position relative to the boundary edges (metres)
  3. The site dimensions (width × height in metres)

The relative positions are the key output — they let you verify
georeferencing is correct without needing exact coordinates:
  "BH-1 is 3.2m from east edge, 5.1m from north edge"
  If BH-1 shows up 30m inside the boundary on the map → scale is wrong.
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import BoundingBox, BoreholePixel, ScaleBarResult


class SiteBoundary:
    """Site boundary polygon with metric context."""

    def __init__(
        self,
        vertices_px: list[tuple[float, float]],
        meters_per_pixel: Optional[float] = None,
    ):
        self.vertices_px       = vertices_px         # [(x,y), ...] pixel coords
        self.meters_per_pixel  = meters_per_pixel

    @property
    def bbox_px(self) -> BoundingBox:
        xs = [v[0] for v in self.vertices_px]
        ys = [v[1] for v in self.vertices_px]
        return BoundingBox(x_min=min(xs), y_min=min(ys),
                           x_max=max(xs), y_max=max(ys))

    @property
    def width_m(self) -> Optional[float]:
        if not self.meters_per_pixel:
            return None
        return (self.bbox_px.x_max - self.bbox_px.x_min) * self.meters_per_pixel

    @property
    def height_m(self) -> Optional[float]:
        if not self.meters_per_pixel:
            return None
        return (self.bbox_px.y_max - self.bbox_px.y_min) * self.meters_per_pixel

    def borehole_relative_position(
        self, bh: BoreholePixel
    ) -> dict[str, Optional[float]]:
        """
        Return distances from borehole to each boundary edge in metres.
        Convention: distances are positive inward (inside the site).
        """
        bb = self.bbox_px
        mpp = self.meters_per_pixel

        dx_west  = bh.pixel_pt.x - bb.x_min
        dx_east  = bb.x_max - bh.pixel_pt.x
        dy_north = bh.pixel_pt.y - bb.y_min   # image y increases downward
        dy_south = bb.y_max - bh.pixel_pt.y

        return {
            "from_west_m":  round(dx_west  * mpp, 2) if mpp else None,
            "from_east_m":  round(dx_east  * mpp, 2) if mpp else None,
            "from_north_m": round(dy_north * mpp, 2) if mpp else None,
            "from_south_m": round(dy_south * mpp, 2) if mpp else None,
        }

    def as_dict(self) -> dict:
        bb = self.bbox_px
        return {
            "vertices_px": self.vertices_px,
            "bbox_px":     {"x_min": bb.x_min, "y_min": bb.y_min,
                            "x_max": bb.x_max, "y_max": bb.y_max},
            "width_m":     self.width_m,
            "height_m":    self.height_m,
            "mpp":         self.meters_per_pixel,
        }


def detect_site_boundary(
    image_bgr: np.ndarray,
    scale_result: Optional[ScaleBarResult] = None,
    content_bbox: Optional[BoundingBox] = None,
) -> Optional[SiteBoundary]:
    """
    Detect the site/lot boundary polygon in the drawing.

    Strategy:
    1. Restrict to drawing content area (exclude title block)
    2. Detect long horizontal and vertical Hough lines
    3. Find the outermost rectangle formed by these lines
       (the site boundary is typically the largest closed rectangle)
    4. Validate: area should be 10–90% of content area

    Returns SiteBoundary or None if detection fails.
    """
    h, w = image_bgr.shape[:2]
    mpp = (scale_result.meters_per_pixel
           if scale_result and scale_result.meters_per_pixel else None)

    # Restrict to content area
    if content_bbox:
        x1 = max(0, int(content_bbox.x_min))
        y1 = max(0, int(content_bbox.y_min))
        x2 = min(w, int(content_bbox.x_max))
        y2 = min(h, int(content_bbox.y_max))
    else:
        x1, y1 = int(w * 0.18), 0
        x2, y2 = w, int(h * 0.82)

    roi = image_bgr[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)

    min_len = int(min(rw, rh) * 0.2)
    lines   = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=60,
        minLineLength=min_len,
        maxLineGap=25,
    )
    if lines is None:
        logger.debug("Site boundary: no long lines found.")
        return None

    h_lines, v_lines = [], []
    for x1l, y1l, x2l, y2l in lines[:, 0]:
        angle = abs(math.degrees(math.atan2(y2l - y1l, x2l - x1l)))
        if angle < 12 or angle > 168:
            h_lines.append((x1l, y1l, x2l, y2l))
        elif 78 < angle < 102:
            v_lines.append((x1l, y1l, x2l, y2l))

    if len(h_lines) < 2 or len(v_lines) < 2:
        logger.debug(f"Site boundary: insufficient lines (h={len(h_lines)}, v={len(v_lines)}).")
        return None

    def ymid(l): return (l[1] + l[3]) / 2
    def xmid(l): return (l[0] + l[2]) / 2

    top_y    = min(h_lines, key=ymid)
    bottom_y = max(h_lines, key=ymid)
    left_x   = min(v_lines, key=xmid)
    right_x  = max(v_lines, key=xmid)

    ty = ymid(top_y);    by = ymid(bottom_y)
    lx = xmid(left_x);  rx = xmid(right_x)

    # Sanity check: boundary must be at least 15% of content area
    if (rx - lx) < rw * 0.15 or (by - ty) < rh * 0.15:
        logger.debug("Site boundary too small — likely false positive.")
        return None

    # Convert back to full-image coordinates
    ox, oy = x1, y1
    vertices = [
        (lx + ox, ty + oy),
        (rx + ox, ty + oy),
        (rx + ox, by + oy),
        (lx + ox, by + oy),
    ]

    logger.info(
        f"Site boundary: ({lx:.0f},{ty:.0f}) → ({rx:.0f},{by:.0f}) "
        f"= {(rx-lx)*mpp:.0f}m × {(by-ty)*mpp:.0f}m"
        if mpp else
        f"Site boundary: ({lx:.0f},{ty:.0f}) → ({rx:.0f},{by:.0f})"
    )
    return SiteBoundary(vertices_px=vertices, meters_per_pixel=mpp)


def compute_bh_relative_positions(
    boreholes: list[BoreholePixel],
    boundary: SiteBoundary,
) -> list[dict]:
    """
    For each borehole, compute its position relative to the site boundary.

    Returns list of dicts ready for JSON serialisation and UI display.
    """
    results = []
    for bh in boreholes:
        rel = boundary.borehole_relative_position(bh)
        results.append({
            "bh_id":        bh.bh_id,
            "pixel_x":      bh.pixel_pt.x,
            "pixel_y":      bh.pixel_pt.y,
            "depth_m":      bh.depth_m,
            **rel,
        })
    return results
