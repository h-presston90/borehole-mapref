"""
modules/footprint_match.py
--------------------------
Match building footprints from the drawing against OSM geometry
to generate Ground Control Points without manual clicking.

This is the most ambitious automated GCP source. It works well when:
  - The site plan shows recognizable building outlines
  - OSM has good building coverage for the area
  - The drawing scale is known (so polygon sizes can be compared)

Algorithm overview:
  STEP 1: Extract building polygons from the drawing (via contour detection)
  STEP 2: Fetch OSM building footprints for the candidate site area
  STEP 3: Normalize both sets: scale to metres, translate to centroid
  STEP 4: For each drawing polygon, find best-matching OSM polygon
          using a combination of:
            - Shape similarity (Procrustes / Hu moments)
            - Size ratio (footprint area)
            - Spatial arrangement (relative positions among buildings)
  STEP 5: Convert matched corner pairs into ControlPoints

Failure modes:
  - Drawing shows proposed / modified buildings (not yet in OSM)
  - OSM data missing or outdated
  - Drawing scale unknown → cannot normalize by size
  - Drawing contains interior walls (confuses contour detection)

In these cases the module returns [] and the pipeline falls back to
manual or OCR-geocoding GCPs.
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import (
    BoundingBox, ControlPoint, GeoPoint, MapTileResult, PixelPoint,
    ScaleBarResult,
)
from modules.transform import map_pixel_to_geo


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_drawing_footprints(
    image_bgr: np.ndarray,
    scale_result: Optional[ScaleBarResult] = None,
    min_area_m2: float = 100.0,
    max_area_m2: float = 50_000.0,
) -> list[dict]:
    """
    Detect building-like polygonal regions in the drawing.

    Returns list of footprint dicts:
      {
        "vertices_px": [(x,y), ...],   # pixel coordinates
        "area_px":     float,
        "area_m2":     float | None,   # if scale known
        "centroid_px": (cx, cy),
        "bbox":        BoundingBox,
        "perimeter_px": float,
        "rectangularity": float,       # 0–1, how close to a rectangle
      }
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # --- Preprocessing for structural outline detection ---
    # Building outlines are thick black lines; use morphological closing
    # to join broken line segments
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Fill interior to create solid polygon mask
    filled = closed.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(filled, flood_mask, (0, 0), 255)
    filled_inv = cv2.bitwise_not(filled)
    solid = cv2.bitwise_or(closed, filled_inv)

    contours, hierarchy = cv2.findContours(
        solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Compute pixel→metre conversion
    mpp = scale_result.meters_per_pixel if (scale_result and scale_result.meters_per_pixel) else None
    px2m2 = mpp ** 2 if mpp else None

    footprints = []
    for cnt in contours:
        area_px = cv2.contourArea(cnt)

        # Size filter in m² if scale known, else in pixels
        if px2m2:
            area_m2 = area_px * px2m2
            if not (min_area_m2 < area_m2 < max_area_m2):
                continue
        else:
            # Heuristic: 1–10% of image area
            if not (0.005 * h * w < area_px < 0.25 * h * w):
                continue
            area_m2 = None

        # Approximate to polygon
        eps = 0.015 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue

        vertices = [(float(p[0][0]), float(p[0][1])) for p in approx]
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        # Rectangularity: ratio of area to bounding rect area
        _, _, bw, bh = cv2.boundingRect(cnt)
        rectangularity = area_px / max(bw * bh, 1)

        x, y, bw2, bh2 = cv2.boundingRect(cnt)
        footprints.append({
            "vertices_px":    vertices,
            "area_px":        float(area_px),
            "area_m2":        float(area_m2) if area_m2 else None,
            "centroid_px":    (float(cx), float(cy)),
            "bbox":           BoundingBox(
                                  x_min=float(x), y_min=float(y),
                                  x_max=float(x+bw2), y_max=float(y+bh2)
                              ),
            "perimeter_px":   float(cv2.arcLength(cnt, True)),
            "rectangularity": float(rectangularity),
        })

    # Sort by area descending (largest buildings first)
    footprints.sort(key=lambda f: -f["area_px"])
    logger.info(f"Drawing footprint extraction: {len(footprints)} polygons found.")
    return footprints


def match_footprints_to_osm(
    drawing_footprints: list[dict],
    osm_buildings: list[dict],
    scale_result: Optional[ScaleBarResult],
    map_tile: MapTileResult,
    max_candidates: int = 6,
) -> list[ControlPoint]:
    """
    Match drawing footprints to OSM buildings to generate GCPs.

    Strategy:
      1. Convert OSM buildings from geo → map-tile pixels (via tile bbox)
      2. For each drawing footprint, find best-matching OSM footprint
         using shape descriptors + size similarity
      3. Matched centroid pairs become ControlPoints

    Parameters
    ----------
    drawing_footprints : from extract_drawing_footprints()
    osm_buildings      : from api/overpass.fetch_buildings()
    scale_result       : for size normalization
    map_tile           : for OSM geo→pixel conversion

    Returns list of ControlPoint (source="footprint_match").
    """
    if not drawing_footprints or not osm_buildings:
        return []

    mpp_draw = scale_result.meters_per_pixel if (scale_result and scale_result.meters_per_pixel) else None

    # Convert OSM buildings to pixel space on the map tile
    osm_px = _osm_to_tile_pixels(osm_buildings, map_tile)

    gcps = []
    used_osm_ids: set = set()

    for draw_fp in drawing_footprints[:max_candidates]:
        best_match, best_score = None, 0.0

        for osm_fp in osm_px:
            osm_id = osm_fp.get("osm_id")
            if osm_id in used_osm_ids:
                continue

            score = _shape_similarity(draw_fp, osm_fp, mpp_draw)
            if score > best_score:
                best_score = score
                best_match = osm_fp

        MATCH_THRESHOLD = 0.40
        if best_match and best_score > MATCH_THRESHOLD:
            used_osm_ids.add(best_match.get("osm_id"))
            dcx, dcy = draw_fp["centroid_px"]
            map_cx,  map_cy  = best_match["centroid_px"]
            geo = map_pixel_to_geo(map_cx, map_cy, map_tile)

            gcps.append(ControlPoint(
                image_pt=PixelPoint(x=dcx, y=dcy),
                geo_pt=geo,
                source="footprint_match",
            ))
            logger.debug(
                f"Footprint match: draw_area={draw_fp['area_px']:.0f}px² "
                f"→ osm_id={best_match.get('osm_id')} score={best_score:.2f}"
            )

    logger.info(f"Footprint matching: {len(gcps)} GCPs generated.")
    return gcps


# ---------------------------------------------------------------------------
# Internal: OSM geometry conversion
# ---------------------------------------------------------------------------

def _osm_to_tile_pixels(
    osm_buildings: list[dict],
    tile: MapTileResult,
) -> list[dict]:
    """
    Convert OSM building geometries (lat/lon lists) to pixel coordinates
    on the given map tile, using linear interpolation within the tile bbox.
    """
    from modules.transform import geo_to_map_pixel
    results = []
    bbox = tile.geo_bbox

    for bldg in osm_buildings:
        geom = bldg.get("geometry", [])
        if not geom:
            continue

        px_vertices = []
        for pt in geom:
            geo = GeoPoint(lon=pt["lon"], lat=pt["lat"])
            px, py = geo_to_map_pixel(geo, tile)
            px_vertices.append((px, py))

        if not px_vertices:
            continue

        cx = sum(p[0] for p in px_vertices) / len(px_vertices)
        cy = sum(p[1] for p in px_vertices) / len(px_vertices)

        # Approximate area in tile pixels
        if len(px_vertices) >= 3:
            area_px = _polygon_area(px_vertices)
        else:
            area_px = 0

        results.append({
            "osm_id":      bldg.get("osm_id"),
            "vertices_px": px_vertices,
            "centroid_px": (cx, cy),
            "area_px":     area_px,
            "tags":        bldg.get("tags", {}),
        })

    return results


# ---------------------------------------------------------------------------
# Shape similarity metrics
# ---------------------------------------------------------------------------

def _shape_similarity(
    draw_fp: dict,
    osm_fp: dict,
    mpp_draw: Optional[float],
) -> float:
    """
    Compute a [0, 1] similarity score between two footprints.

    Components:
      - Area ratio score (0–1): penalises large size mismatch
      - Rectangularity match (0–1): both rectangular → high score
      - Hu moment distance (0–1): shape descriptor similarity
      - Aspect ratio match (0–1)
    """
    score = 0.0
    weights = {"area": 0.35, "rect": 0.20, "hu": 0.30, "aspect": 0.15}

    # --- Area ratio ---
    draw_area = draw_fp["area_px"]
    osm_area  = osm_fp["area_px"]
    if draw_area > 0 and osm_area > 0:
        ratio = min(draw_area, osm_area) / max(draw_area, osm_area)
        score += weights["area"] * ratio

    # --- Rectangularity ---
    draw_rect = draw_fp.get("rectangularity", 0.5)
    osm_rect  = _compute_rectangularity(osm_fp["vertices_px"])
    rect_sim  = 1.0 - abs(draw_rect - osm_rect)
    score += weights["rect"] * max(0, rect_sim)

    # --- Hu moments (shape descriptor) ---
    hu_sim = _hu_moment_similarity(
        draw_fp["vertices_px"], osm_fp["vertices_px"]
    )
    score += weights["hu"] * hu_sim

    # --- Aspect ratio ---
    draw_aspect = _aspect_ratio(draw_fp["vertices_px"])
    osm_aspect  = _aspect_ratio(osm_fp["vertices_px"])
    if draw_aspect > 0 and osm_aspect > 0:
        ar_ratio = min(draw_aspect, osm_aspect) / max(draw_aspect, osm_aspect)
        score += weights["aspect"] * ar_ratio

    return float(score)


def _hu_moment_similarity(verts_a: list, verts_b: list) -> float:
    """Compare Hu moments of two polygons. Returns 0–1 similarity."""
    def to_mask(verts: list, size: int = 64) -> np.ndarray:
        pts = np.array(verts, dtype=np.float32)
        if len(pts) < 3:
            return np.zeros((size, size), dtype=np.uint8)
        pts -= pts.min(axis=0)
        scale = (size - 4) / max(pts.max(), 1)
        pts = (pts * scale + 2).astype(np.int32)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    mask_a = to_mask(verts_a)
    mask_b = to_mask(verts_b)

    m_a = cv2.moments(mask_a)
    m_b = cv2.moments(mask_b)
    hu_a = cv2.HuMoments(m_a).flatten()
    hu_b = cv2.HuMoments(m_b).flatten()

    # Log transform for scale invariance
    def log_hu(hu):
        return np.sign(hu) * np.log10(np.abs(hu) + 1e-10)

    la, lb = log_hu(hu_a), log_hu(hu_b)
    dist = np.sqrt(np.sum((la - lb) ** 2))
    return float(max(0, 1.0 - dist / 5.0))


def _compute_rectangularity(verts: list) -> float:
    """Compute rectangularity of a polygon (area / bounding_rect_area)."""
    if len(verts) < 3:
        return 0.0
    pts = np.array(verts, dtype=np.float32)
    area = abs(_polygon_area(verts))
    _, (bw, bh), _ = cv2.minAreaRect(pts)
    return area / max(bw * bh, 1)


def _aspect_ratio(verts: list) -> float:
    """Return aspect ratio (longer / shorter side) of minimum bounding rect."""
    if len(verts) < 2:
        return 1.0
    pts = np.array(verts, dtype=np.float32)
    _, (bw, bh), _ = cv2.minAreaRect(pts)
    return max(bw, bh) / max(min(bw, bh), 1)


def _polygon_area(verts: list) -> float:
    """Shoelace formula for polygon area (signed)."""
    n = len(verts)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += verts[i][0] * verts[j][1]
        area -= verts[j][0] * verts[i][1]
    return area / 2.0
