"""
ui/drawing_server.py
--------------------
Serves the uploaded drawing image for display in the web UI.

The Leaflet-based UI needs to:
  1. Show the drawing image overlaid on the satellite map
  2. Let the user click pixel coordinates on the drawing
  3. Sync clicked pixel positions back to the server as GCPs

This module adds:
  - /api/projects/{id}/drawing-image  → serve drawing as PNG with CORS
  - /api/projects/{id}/drawing-tile/{z}/{x}/{y} → slippy-map tile endpoint
    (converts the drawing into a tile pyramid so Leaflet can overlay it
     as a proper TileLayer with opacity control)
  - /api/projects/{id}/drawing-bounds → return geo bbox for L.imageOverlay

Drawing overlay strategies (choose based on what's known):

  STRATEGY A — L.imageOverlay (simple, low precision)
    Used when: approximate transform known (scale + north)
    How: fit drawing into geo bbox derived from scale+north; display as overlay
    Leaflet: L.imageOverlay(url, [[lat_sw, lon_sw], [lat_ne, lon_ne]])

  STRATEGY B — L.distortableImage (warped overlay)
    Used when: ≥4 GCPs available
    How: apply homography warp client-side using Leaflet.distortableimage plugin
    Provides: drag corner handles for manual fine-tuning

  STRATEGY C — Tile server (high quality, any zoom)
    Used when: final result; user wants to see detail
    How: generate tile pyramid from warped drawing on server
    Leaflet: L.tileLayer('/api/projects/{id}/drawing-tile/{z}/{x}/{y}')
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse
from PIL import Image
from loguru import logger

from core.models import GeoBoundingBox, GeoPoint, MapTileResult, TransformResult


router = APIRouter(prefix="/api/projects/{project_id}", tags=["drawing"])


# ---------------------------------------------------------------------------
# Drawing image endpoint
# ---------------------------------------------------------------------------

@router.get("/drawing-image")
async def get_drawing_image(
    project_id: str,
    max_width: int = 2000,
):
    """
    Serve the preprocessed drawing image as JPEG.

    Resizes to max_width for browser performance while preserving aspect ratio.
    Returns image/jpeg with CORS headers for cross-origin canvas access.
    """
    from ui.server import _runners
    runner = _runners.get(project_id)
    if not runner or runner._image_bgr is None:
        raise HTTPException(404, "Drawing not loaded for this project.")

    img = runner._image_bgr
    h, w = img.shape[:2]

    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={
            "Access-Control-Allow-Origin": "*",
            "Cache-Control": "max-age=300",
            "X-Image-Width":  str(img.shape[1]),
            "X-Image-Height": str(img.shape[0]),
        },
    )


@router.get("/drawing-bounds")
async def get_drawing_bounds(project_id: str):
    """
    Return the geographic bounding box for the drawing overlay.

    Uses the current transform to compute where the drawing corners
    map to in WGS84 space. Used by Leaflet L.imageOverlay.

    Returns:
      {
        "sw": [lat, lon],   # south-west corner
        "ne": [lat, lon],   # north-east corner
        "corners": [[lat, lon], ...],   # all 4 corners (for distortable image)
        "method": "transform" | "scale_north" | "none",
      }
    """
    from ui.server import _runners
    from modules.transform import transform_point
    from core.models import PixelPoint

    runner = _runners.get(project_id)
    if not runner:
        raise HTTPException(404, "Project not found.")

    if runner._image_bgr is None:
        raise HTTPException(400, "Drawing not loaded.")

    h, w = runner._image_bgr.shape[:2]
    corners_px = [
        PixelPoint(x=0, y=0),     # NW
        PixelPoint(x=w, y=0),     # NE
        PixelPoint(x=w, y=h),     # SE
        PixelPoint(x=0, y=h),     # SW
    ]

    transform = runner.result.transform
    if transform is None:
        return {"method": "none", "sw": None, "ne": None, "corners": None}

    geo_corners = [transform_point(pt, transform) for pt in corners_px]

    lats = [g.lat for g in geo_corners]
    lons = [g.lon for g in geo_corners]

    return {
        "method":  "transform",
        "sw":      [min(lats), min(lons)],
        "ne":      [max(lats), max(lons)],
        "corners": [[g.lat, g.lon] for g in geo_corners],
        "transform_confidence": transform.confidence.value,
        "rmse_m": round(transform.rmse_meters, 3),
    }


# ---------------------------------------------------------------------------
# Slippy-map tile generator
# ---------------------------------------------------------------------------

@router.get("/drawing-tile/{z}/{x}/{y}.png")
async def get_drawing_tile(
    project_id: str,
    z: int, x: int, y: int,
):
    """
    Generate a 256×256 slippy-map tile from the georeferenced drawing.

    The drawing is warped to geographic space using the solved transform,
    then the requested tile is extracted.

    This allows Leaflet to display the drawing as a proper TileLayer
    with seamless zoom/pan at any zoom level.

    Note: This is computationally expensive; tiles are cached after first render.
    """
    from ui.server import _runners
    runner = _runners.get(project_id)
    if not runner or runner._image_bgr is None or runner.result.transform is None:
        raise HTTPException(400, "Drawing not georeferenced yet.")

    tile_cache = Path(f"./data/tile_cache/drawing/{project_id}/{z}/{x}")
    tile_path  = tile_cache / f"{y}.png"

    if not tile_path.exists():
        try:
            tile_img = _render_drawing_tile(
                runner._image_bgr,
                runner.result.transform,
                runner.result.map_tile,
                z, x, y,
            )
            tile_cache.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tile_path), tile_img)
        except Exception as e:
            logger.warning(f"Tile render failed {z}/{x}/{y}: {e}")
            # Return transparent tile on failure
            tile_img = np.zeros((256, 256, 4), dtype=np.uint8)
            _, buf = cv2.imencode(".png", tile_img)
            return Response(content=buf.tobytes(), media_type="image/png")

    return Response(
        content=tile_path.read_bytes(),
        media_type="image/png",
        headers={"Cache-Control": "max-age=3600"},
    )


def _render_drawing_tile(
    drawing_bgr: np.ndarray,
    transform: TransformResult,
    ref_tile: Optional[MapTileResult],
    z: int, x: int, y: int,
    tile_size: int = 256,
) -> np.ndarray:
    """
    Render one 256×256 slippy-map tile from the georeferenced drawing.

    Algorithm:
      1. Compute geographic bbox of the requested tile
      2. For each output pixel in the tile, compute its lon/lat
      3. Apply inverse transform to get drawing pixel coordinates
      4. Sample the drawing at those coordinates (bilinear interpolation)

    This is essentially inverse warping (avoids sampling gaps).
    """
    import math

    def tile_to_latlon(tx, ty, zoom):
        n = 2 ** zoom
        lon = tx / n * 360.0 - 180.0
        lat_r = math.atan(math.sinh(math.pi * (1 - 2 * ty / n)))
        return math.degrees(lat_r), lon

    # Compute tile geographic corners
    nw_lat, nw_lon = tile_to_latlon(x, y, z)
    se_lat, se_lon = tile_to_latlon(x+1, y+1, z)

    # Build inverse transform matrix
    matrix = np.array(transform.matrix, dtype=float)
    ttype = transform.transform_type

    from core.models import TransformType
    if ttype == TransformType.HOMOGRAPHY:
        M = matrix.reshape(3, 3)
        M_inv = np.linalg.inv(M)
    else:
        M_2x3 = matrix.reshape(2, 3)
        M_3x3 = np.vstack([M_2x3, [0, 0, 1]])
        M_inv  = np.linalg.inv(M_3x3)
        M_inv  = M_inv[:2]   # back to 2×3

    # Build meshgrid of output geo coords
    lons = np.linspace(nw_lon, se_lon, tile_size)
    lats = np.linspace(nw_lat, se_lat, tile_size)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    geo_pts = np.stack([lon_grid.ravel(), lat_grid.ravel()], axis=1)
    ones    = np.ones((len(geo_pts), 1))
    geo_h   = np.hstack([geo_pts, ones])

    # Apply inverse transform: geo → drawing pixels
    if ttype == TransformType.HOMOGRAPHY:
        draw_h = (M_inv @ geo_h.T).T
        draw_pts = draw_h[:, :2] / draw_h[:, 2:3]
    else:
        draw_pts = (M_inv @ geo_h.T).T

    # Sample drawing image (bilinear)
    draw_h_img, draw_w_img = drawing_bgr.shape[:2]
    map_x = draw_pts[:, 0].reshape(tile_size, tile_size).astype(np.float32)
    map_y = draw_pts[:, 1].reshape(tile_size, tile_size).astype(np.float32)

    # Create RGBA output
    sampled_bgr = cv2.remap(
        drawing_bgr, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    # Alpha: 0 (transparent) where outside drawing bounds
    alpha = np.where(
        (map_x >= 0) & (map_x < draw_w_img) &
        (map_y >= 0) & (map_y < draw_h_img),
        180, 0   # semi-transparent where valid
    ).astype(np.uint8)
    sampled_rgba = cv2.cvtColor(sampled_bgr, cv2.COLOR_BGR2BGRA)
    sampled_rgba[:, :, 3] = alpha

    return sampled_rgba
