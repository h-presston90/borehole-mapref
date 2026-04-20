"""
search/map_tiles.py
===================
Fetch map imagery for a candidate site bounding box.

Two providers are supported:
  1. Google Maps Static API  – high-quality satellite or roadmap imagery.
     Requires GOOGLE_MAPS_API_KEY.  Max 640×640 px per call; use zoom +
     center instead of bbox.
  2. OSM tile server (free)  – assembles a mosaic from standard XYZ tiles.
     No API key needed; attribution required.

The output is always a NumPy uint8 BGR image (OpenCV convention) along
with the exact geographic extents of the returned image, so downstream
alignment can map pixel coordinates to geo coordinates linearly.
"""

from __future__ import annotations

import io
import logging
import math
import os
from typing import Optional

import cv2
import numpy as np
import requests
from PIL import Image

from borehole_georef.core.models import BoundingBox, CandidateSite

logger = logging.getLogger(__name__)

GOOGLE_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fetch_map_image(
    site: CandidateSite,
    provider: str = "auto",
    map_type: str = "satellite",
    target_size_px: int = 1280,
) -> tuple[np.ndarray, BoundingBox]:
    """
    Fetch a map image covering the candidate site bbox.

    Parameters
    ----------
    site           : CandidateSite with a .bbox or .center.
    provider       : "google" | "osm" | "auto" (google if key present).
    map_type       : "satellite" | "roadmap" | "hybrid" (Google only).
    target_size_px : Approximate output image size (longest side).

    Returns
    -------
    img_bgr  : np.ndarray uint8 BGR
    actual_bbox : BoundingBox of the returned image (may be slightly larger
                  than the requested bbox due to tile boundaries).
    """
    provider = _resolve_provider(provider)
    bbox = _get_bbox(site)

    if provider == "google":
        return _fetch_google(bbox, map_type, target_size_px)
    else:
        return _fetch_osm_mosaic(bbox, target_size_px)


# ---------------------------------------------------------------------------
# Provider resolution
# ---------------------------------------------------------------------------


def _resolve_provider(provider: str) -> str:
    if provider == "auto":
        return "google" if GOOGLE_API_KEY else "osm"
    return provider


def _get_bbox(site: CandidateSite) -> BoundingBox:
    if site.bbox:
        return site.bbox
    if site.center:
        # Default ±300 m bbox
        d = 300 / 111320.0
        return BoundingBox(
            west=site.center.lon - d,
            south=site.center.lat - d,
            east=site.center.lon + d,
            north=site.center.lat + d,
        )
    raise ValueError("CandidateSite has neither bbox nor center")


# ---------------------------------------------------------------------------
# Google Maps Static API
# ---------------------------------------------------------------------------


def _fetch_google(
    bbox: BoundingBox,
    map_type: str,
    target_size_px: int,
) -> tuple[np.ndarray, BoundingBox]:
    """
    Google Maps Static API: max 640×640 free, 2048×2048 with premium.
    We request two tiles at 640×640 (east and west halves) and stitch if
    needed, or just use the center + zoom approach for simplicity.
    """
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_MAPS_API_KEY not set")

    center = bbox.center()
    zoom = _bbox_to_zoom(bbox, min(target_size_px, 640), min(target_size_px, 640))
    size = min(target_size_px, 640)

    url = "https://maps.googleapis.com/maps/api/staticmap"
    params = {
        "center": f"{center.lat},{center.lon}",
        "zoom": zoom,
        "size": f"{size}x{size}",
        "maptype": map_type,
        "key": GOOGLE_API_KEY,
        "scale": 2,  # retina; actual pixels = size*2
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()

    img = _pil_bytes_to_bgr(resp.content)
    actual_bbox = _google_tile_bbox(center.lat, center.lon, zoom,
                                     img.shape[1], img.shape[0])
    logger.info("Google Static Map: zoom=%d  img=%dx%d", zoom, img.shape[1], img.shape[0])
    return img, actual_bbox


def _bbox_to_zoom(bbox: BoundingBox, width_px: int, height_px: int) -> int:
    """Estimate Google Maps zoom level to fit a bounding box."""
    WORLD_DIM = 256
    ZOOM_MAX = 21

    def lat_rad(lat: float) -> float:
        sin_lat = math.sin(math.radians(lat))
        rad_x2 = math.log((1 + sin_lat) / (1 - sin_lat)) / 2
        return max(-math.pi, min(math.pi, rad_x2)) / 2 + math.pi / 4

    lat_frac = (lat_rad(bbox.north) - lat_rad(bbox.south)) / math.pi
    lng_frac = (bbox.east - bbox.west) / 360.0
    lat_frac = max(lat_frac, 1e-9)
    lng_frac = max(lng_frac, 1e-9)

    lat_zoom = math.floor(math.log(height_px / WORLD_DIM / lat_frac) / math.log(2))
    lng_zoom = math.floor(math.log(width_px / WORLD_DIM / lng_frac) / math.log(2))
    return max(1, min(ZOOM_MAX, int(min(lat_zoom, lng_zoom))))


def _google_tile_bbox(
    center_lat: float, center_lon: float, zoom: int,
    width_px: int, height_px: int,
) -> BoundingBox:
    """Compute the actual geographic extent of a Google Static Map tile."""
    # Metres per pixel at given zoom + latitude (Google Maps Mercator)
    m_per_px = 156543.03392 * math.cos(math.radians(center_lat)) / (2 ** zoom)
    half_w_m = (width_px / 2) * m_per_px
    half_h_m = (height_px / 2) * m_per_px

    deg_per_m_lat = 1 / 111320.0
    deg_per_m_lon = 1 / (111320.0 * math.cos(math.radians(center_lat)))

    return BoundingBox(
        west=center_lon - half_w_m * deg_per_m_lon,
        south=center_lat - half_h_m * deg_per_m_lat,
        east=center_lon + half_w_m * deg_per_m_lon,
        north=center_lat + half_h_m * deg_per_m_lat,
    )


# ---------------------------------------------------------------------------
# OSM XYZ tile mosaic
# ---------------------------------------------------------------------------


def _fetch_osm_mosaic(
    bbox: BoundingBox,
    target_size_px: int,
) -> tuple[np.ndarray, BoundingBox]:
    """
    Download OSM XYZ tiles covering the bbox and stitch them into a mosaic.
    Returns (mosaic_bgr, actual_bbox).
    """
    zoom = _osm_zoom_for_bbox(bbox, target_size_px)
    x_min, y_min = _deg2tile(bbox.north, bbox.west, zoom)
    x_max, y_max = _deg2tile(bbox.south, bbox.east, zoom)

    # Clamp
    x_min, x_max = min(x_min, x_max), max(x_min, x_max)
    y_min, y_max = min(y_min, y_max), max(y_min, y_max)

    # Safety: don't download more than 9 tiles
    if (x_max - x_min + 1) * (y_max - y_min + 1) > 9:
        zoom = max(1, zoom - 1)
        x_min, y_min = _deg2tile(bbox.north, bbox.west, zoom)
        x_max, y_max = _deg2tile(bbox.south, bbox.east, zoom)
        x_min, x_max = min(x_min, x_max), max(x_min, x_max)
        y_min, y_max = min(y_min, y_max), max(y_min, y_max)

    TILE_SIZE = 256
    cols = x_max - x_min + 1
    rows = y_max - y_min + 1
    mosaic = np.zeros((rows * TILE_SIZE, cols * TILE_SIZE, 3), dtype=np.uint8)

    headers = {"User-Agent": "borehole-georef/1.0 (contact@example.com)"}
    for ty in range(y_min, y_max + 1):
        for tx in range(x_min, x_max + 1):
            url = OSM_TILE_URL.format(z=zoom, x=tx, y=ty)
            try:
                resp = requests.get(url, headers=headers, timeout=10)
                resp.raise_for_status()
                tile = _pil_bytes_to_bgr(resp.content)
                r = ty - y_min
                c = tx - x_min
                mosaic[r * TILE_SIZE:(r + 1) * TILE_SIZE,
                       c * TILE_SIZE:(c + 1) * TILE_SIZE] = tile
            except Exception as exc:
                logger.warning("Failed to fetch OSM tile z=%d x=%d y=%d: %s",
                                zoom, tx, ty, exc)

    # Compute actual bbox of the mosaic
    n, w = _tile2deg(x_min, y_min, zoom)
    s, e = _tile2deg(x_max + 1, y_max + 1, zoom)
    actual_bbox = BoundingBox(west=w, south=s, east=e, north=n)

    logger.info("OSM mosaic: zoom=%d  %d×%d tiles  img=%dx%d",
                zoom, cols, rows, mosaic.shape[1], mosaic.shape[0])
    return mosaic, actual_bbox


def _osm_zoom_for_bbox(bbox: BoundingBox, target_px: int) -> int:
    for z in range(19, 10, -1):
        x0, y0 = _deg2tile(bbox.north, bbox.west, z)
        x1, y1 = _deg2tile(bbox.south, bbox.east, z)
        tiles = (abs(x1 - x0) + 1) * (abs(y1 - y0) + 1)
        if tiles <= 9 and (abs(x1 - x0) + 1) * 256 <= target_px:
            return z
    return 15


def _deg2tile(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_r = math.radians(lat_deg)
    n = 2 ** zoom
    x = int((lon_deg + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def _tile2deg(x: int, y: int, zoom: int) -> tuple[float, float]:
    """Return (lat, lon) of the NW corner of tile (x, y) at zoom."""
    n = 2 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    lat = math.degrees(lat_r)
    return lat, lon


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _pil_bytes_to_bgr(content: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(content)).convert("RGB")
    return cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
