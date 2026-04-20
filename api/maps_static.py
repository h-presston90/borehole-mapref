"""
api/maps_static.py
------------------
Retrieve map imagery for a geographic area.

Providers supported:
  A. Google Maps Static API
     - Returns satellite or hybrid imagery up to 640×640 px per request
     - Stitching: call multiple times and mosaic for large areas
     - Cost: ~$0.002/request (billed per 1000 calls)
     - Input: center lat/lng, zoom level
     - Output: PNG image

  B. OpenStreetMap tile server (Slippy Map tiles)
     - Free; 256×256 or 512×512 tiles at zoom/x/y
     - Tiles are cached locally to avoid re-fetching
     - Input: tile coordinates (zoom, x, y)
     - Output: PNG tile

  C. Mapbox Static Images API
     - High-quality satellite imagery; generous free tier
     - Input: lon/lat, zoom, width×height
     - Output: PNG image

Pipeline role:
  - Called after site_search identifies candidate location
  - Retrieves satellite imagery at the appropriate zoom/extent
  - Image is passed to the alignment module for georeferencing

Limitations:
  - Google Static API: max 640×640 px per request without premium
  - OSM tiles: no satellite; only vector/raster street map
  - All providers require internet access (no offline mode yet)
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
from PIL import Image
from loguru import logger

from core.models import GeoBoundingBox, GeoPoint, MapTileResult
from core.config import settings


GOOGLE_STATIC_URL = "https://maps.googleapis.com/maps/api/staticmap"
OSM_TILE_URL      = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
MAPBOX_STATIC_URL = "https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_satellite_image(
    center: GeoPoint,
    zoom: int = 18,
    size_px: int = 640,
    provider: str = "auto",
) -> MapTileResult:
    """
    Fetch satellite (or street-map) imagery for a given location.

    Parameters
    ----------
    center   : WGS84 geographic center
    zoom     : Map zoom level (17=~3m/px, 18=~1.5m/px, 19=~0.75m/px)
    size_px  : Output image size in pixels (square)
    provider : "google" | "mapbox" | "osm" | "auto"

    Returns MapTileResult with image saved to tile cache.
    """
    provider = _resolve_provider(provider)

    cache_key = f"{provider}_{center.lat:.6f}_{center.lon:.6f}_{zoom}_{size_px}"
    cache_path = settings.tile_cache_dir / f"{hashlib.md5(cache_key.encode()).hexdigest()}.png"

    if cache_path.exists():
        logger.debug(f"Map tile cache hit: {cache_path.name}")
        img = Image.open(cache_path)
        mpp = _meters_per_pixel(center.lat, zoom)
        return MapTileResult(
            image_path=cache_path,
            geo_bbox=_center_zoom_to_bbox(center, zoom, img.width, img.height),
            zoom=zoom, provider=provider,
            width_px=img.width, height_px=img.height,
            meters_per_pixel=mpp,
        )

    settings.tile_cache_dir.mkdir(parents=True, exist_ok=True)

    if provider == "google":
        image = _fetch_google_static(center, zoom, size_px)
    elif provider == "mapbox":
        image = _fetch_mapbox_static(center, zoom, size_px)
    else:
        image = _fetch_osm_tiles(center, zoom, size_px)

    image.save(cache_path)
    mpp = _meters_per_pixel(center.lat, zoom)
    bbox = _center_zoom_to_bbox(center, zoom, image.width, image.height)

    logger.info(
        f"Fetched {provider} tile: center=({center.lat:.5f},{center.lon:.5f}) "
        f"zoom={zoom} → {mpp:.2f} m/px"
    )
    return MapTileResult(
        image_path=cache_path,
        geo_bbox=bbox,
        zoom=zoom, provider=provider,
        width_px=image.width, height_px=image.height,
        meters_per_pixel=mpp,
    )


def fetch_large_area(
    bbox: GeoBoundingBox,
    zoom: int = 18,
) -> MapTileResult:
    """
    Fetch and mosaic multiple tiles to cover a geographic bounding box.

    Used when the drawing footprint is larger than one 640×640 tile.
    Automatically computes required tile grid and stitches results.
    """
    tile_coords = _bbox_to_tiles(bbox, zoom)
    tiles: list[tuple[int, int, Image.Image]] = []

    logger.info(f"Fetching {len(tile_coords)} tiles for area coverage...")

    for tx, ty in tile_coords:
        url = OSM_TILE_URL.format(z=zoom, x=tx, y=ty)
        cache_key = f"osm_{zoom}_{tx}_{ty}"
        cache_path = settings.tile_cache_dir / f"{cache_key}.png"

        if not cache_path.exists():
            try:
                resp = httpx.get(
                    url,
                    headers={"User-Agent": settings.osm_user_agent},
                    timeout=10.0,
                )
                resp.raise_for_status()
                cache_path.write_bytes(resp.content)
            except Exception as e:
                logger.warning(f"Tile fetch failed {tx}/{ty}: {e}")
                continue

        tiles.append((tx, ty, Image.open(cache_path)))

    mosaic, geo_bbox = _stitch_tiles(tiles, zoom)
    out_path = settings.tile_cache_dir / f"mosaic_{zoom}_{hash(str(bbox))}.png"
    mosaic.save(out_path)

    mpp = _meters_per_pixel((bbox.north + bbox.south) / 2, zoom)
    return MapTileResult(
        image_path=out_path,
        geo_bbox=geo_bbox,
        zoom=zoom, provider="osm_mosaic",
        width_px=mosaic.width, height_px=mosaic.height,
        meters_per_pixel=mpp,
    )


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _fetch_google_static(center: GeoPoint, zoom: int, size_px: int) -> Image.Image:
    if not settings.google_maps_api_key:
        raise ValueError("Google Maps API key required.")

    params = {
        "center":  f"{center.lat},{center.lon}",
        "zoom":    zoom,
        "size":    f"{size_px}x{size_px}",
        "maptype": "satellite",
        "key":     settings.google_maps_api_key,
    }
    resp = httpx.get(GOOGLE_STATIC_URL, params=params, timeout=15.0)
    resp.raise_for_status()
    from io import BytesIO
    return Image.open(BytesIO(resp.content)).convert("RGB")


def _fetch_mapbox_static(center: GeoPoint, zoom: int, size_px: int) -> Image.Image:
    if not settings.mapbox_token:
        raise ValueError("Mapbox token required.")
    url = (
        f"{MAPBOX_STATIC_URL}/"
        f"{center.lon},{center.lat},{zoom}/"
        f"{size_px}x{size_px}"
        f"?access_token={settings.mapbox_token}"
    )
    resp = httpx.get(url, timeout=15.0)
    resp.raise_for_status()
    from io import BytesIO
    return Image.open(BytesIO(resp.content)).convert("RGB")


def _fetch_osm_tiles(center: GeoPoint, zoom: int, size_px: int) -> Image.Image:
    """Fetch a single OSM tile containing the center point."""
    tx, ty = _latlon_to_tile(center.lat, center.lon, zoom)
    url = OSM_TILE_URL.format(z=zoom, x=tx, y=ty)
    resp = httpx.get(
        url,
        headers={"User-Agent": settings.osm_user_agent},
        timeout=10.0,
    )
    resp.raise_for_status()
    from io import BytesIO
    return Image.open(BytesIO(resp.content)).convert("RGB")


# ---------------------------------------------------------------------------
# Tile math
# ---------------------------------------------------------------------------

def _latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Convert lat/lon to OSM tile (x, y) at given zoom."""
    lat_r = math.radians(lat)
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def _tile_to_latlon(tx: int, ty: int, zoom: int) -> tuple[float, float]:
    """Convert OSM tile (x, y) to NW corner lat/lon."""
    n = 2 ** zoom
    lon = tx / n * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1 - 2 * ty / n)))
    lat = math.degrees(lat_r)
    return lat, lon


def _meters_per_pixel(lat_deg: float, zoom: int) -> float:
    """Ground resolution in metres per pixel at given latitude and zoom."""
    EARTH_CIRCUM_M = 40_075_016.686
    return EARTH_CIRCUM_M * math.cos(math.radians(lat_deg)) / (256 * 2**zoom)


def _center_zoom_to_bbox(
    center: GeoPoint, zoom: int, width_px: int, height_px: int
) -> GeoBoundingBox:
    mpp = _meters_per_pixel(center.lat, zoom)
    METERS_PER_DEG_LAT = 111_320.0
    meters_per_deg_lon = METERS_PER_DEG_LAT * math.cos(math.radians(center.lat))

    half_w_deg = (width_px  / 2 * mpp) / meters_per_deg_lon
    half_h_deg = (height_px / 2 * mpp) / METERS_PER_DEG_LAT

    return GeoBoundingBox(
        west=center.lon  - half_w_deg,
        east=center.lon  + half_w_deg,
        south=center.lat - half_h_deg,
        north=center.lat + half_h_deg,
    )


def _bbox_to_tiles(bbox: GeoBoundingBox, zoom: int) -> list[tuple[int, int]]:
    x_min, y_min = _latlon_to_tile(bbox.north, bbox.west, zoom)
    x_max, y_max = _latlon_to_tile(bbox.south, bbox.east, zoom)
    return [
        (x, y)
        for x in range(x_min, x_max + 1)
        for y in range(y_min, y_max + 1)
    ]


def _stitch_tiles(
    tiles: list[tuple[int, int, Image.Image]],
    zoom: int,
) -> tuple[Image.Image, GeoBoundingBox]:
    if not tiles:
        raise ValueError("No tiles to stitch.")
    xs = [t[0] for t in tiles]
    ys = [t[1] for t in tiles]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    tw = tiles[0][2].width
    th = tiles[0][2].height
    canvas = Image.new("RGB", ((x_max-x_min+1)*tw, (y_max-y_min+1)*th))

    for tx, ty, img in tiles:
        px = (tx - x_min) * tw
        py = (ty - y_min) * th
        canvas.paste(img, (px, py))

    nw_lat, nw_lon = _tile_to_latlon(x_min, y_min, zoom)
    se_lat, se_lon = _tile_to_latlon(x_max+1, y_max+1, zoom)
    bbox = GeoBoundingBox(west=nw_lon, north=nw_lat, east=se_lon, south=se_lat)
    return canvas, bbox


def _resolve_provider(provider: str) -> str:
    if provider == "auto":
        if settings.google_maps_api_key:
            return "google"
        if settings.mapbox_token:
            return "mapbox"
        return "osm"
    return provider
