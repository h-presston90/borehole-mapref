"""
utils/drawing_debug.py
----------------------
Visualization utilities for debugging pipeline stages.

Functions for generating annotated debug images:
  - draw_borehole_detections()  : overlay detected BH symbols on drawing
  - draw_control_points()       : show GCP locations on drawing + map
  - draw_transform_overlay()    : warp drawing onto map tile
  - save_debug_mosaic()         : side-by-side before/after image

These are NOT part of the production pipeline; they assist development
and manual inspection of intermediate results.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from core.models import (
    BoreholePixel, ControlPoint, MapTileResult,
    PipelineResult, TransformResult,
)


def draw_borehole_detections(
    image_bgr: np.ndarray,
    boreholes: list[BoreholePixel],
    scale: float = 1.0,
) -> np.ndarray:
    """
    Draw detected borehole positions on the drawing image.

    Color coding by source:
      CV_SYMBOL  → green circle
      OCR_LABEL  → blue circle
      MANUAL     → yellow circle
      EXTERNAL   → white circle
    """
    SOURCE_COLORS = {
        "cv_symbol": (0,   255, 0),
        "ocr_label": (255, 100, 0),
        "manual":    (0,   255, 255),
        "external":  (255, 255, 255),
    }
    img = image_bgr.copy()

    for bh in boreholes:
        cx, cy = int(bh.pixel_pt.x * scale), int(bh.pixel_pt.y * scale)
        color = SOURCE_COLORS.get(bh.source.value, (200, 200, 200))
        r = max(6, int(10 * scale))
        cv2.circle(img, (cx, cy), r, color, 2)
        cv2.circle(img, (cx, cy), 2, color, -1)

        label = bh.bh_id
        if bh.depth_m:
            label += f"\n{bh.depth_m}m"
        cv2.putText(img, bh.bh_id, (cx + r + 3, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35 * scale,
                    color, 1, cv2.LINE_AA)

    return img


def draw_control_points(
    image_bgr: np.ndarray,
    gcps: list[ControlPoint],
    scale: float = 1.0,
) -> np.ndarray:
    """Draw GCPs on drawing image with residual-coded colors."""
    img = image_bgr.copy()
    for i, gcp in enumerate(gcps):
        if not gcp.enabled:
            continue
        cx = int(gcp.image_pt.x * scale)
        cy = int(gcp.image_pt.y * scale)

        if gcp.residual_m is None:
            color = (255, 255, 0)   # yellow: unsolved
        elif gcp.residual_m < 2.0:
            color = (0, 255, 100)   # green: good
        elif gcp.residual_m < 8.0:
            color = (0, 165, 255)   # orange: moderate
        else:
            color = (0, 60, 255)    # red: bad

        cv2.drawMarker(img, (cx, cy), color,
                       cv2.MARKER_CROSS, 16, 2)
        cv2.putText(img, f"GCP{i+1}", (cx + 8, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    return img


def draw_transform_overlay(
    drawing_bgr: np.ndarray,
    map_bgr: np.ndarray,
    transform: TransformResult,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Warp the drawing onto the map tile using the solved transform
    and blend them as a semi-transparent overlay.

    Returns blended BGR image the size of the map tile.
    """
    from modules.transform import TransformType
    import numpy as np

    h, w = map_bgr.shape[:2]
    matrix = np.array(transform.matrix, dtype=float)

    if transform.transform_type == TransformType.HOMOGRAPHY:
        # Note: this warps drawing→map in pixel space only if transform is in pixel space
        # For geo-space transforms, additional conversion is needed
        H = matrix.reshape(3, 3)
        warped = cv2.warpPerspective(drawing_bgr, H, (w, h))
    else:
        M = matrix.reshape(2, 3)
        warped = cv2.warpAffine(drawing_bgr, M, (w, h))

    # Convert drawing to grayscale pseudo-colour for overlay
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_BONE)

    blended = cv2.addWeighted(map_bgr, 1 - alpha, colored, alpha, 0)
    return blended


def save_debug_mosaic(
    images: list[tuple[str, np.ndarray]],
    output_path: str | Path,
    max_height: int = 800,
) -> Path:
    """
    Save a horizontal mosaic of labelled debug images.

    Parameters
    ----------
    images      : list of (label, BGR_array)
    output_path : where to save
    max_height  : resize images to this height
    """
    panels = []
    for label, img in images:
        h, w = img.shape[:2]
        scale = max_height / h
        small = cv2.resize(img, (int(w * scale), max_height))

        # Add label bar
        bar = np.zeros((30, small.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, label, (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 180), 1)
        panels.append(np.vstack([bar, small]))

    mosaic = np.hstack(panels)
    path = Path(output_path)
    cv2.imwrite(str(path), mosaic)
    return path
