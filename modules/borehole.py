"""
modules/borehole.py
-------------------
Stage 5: Borehole detection and extraction from the drawing.

Strategies (in order of preference):
  A. External input      – accept pre-detected pixel coords (JSON / upstream)
  B. OCR label matching  – find BH-N text position; use as centre
  C. Symbol detection    – detect filled circles (●) via Hough circle transform
  D. Combined            – merge A+B+C; resolve conflicts; rank by confidence

The module exposes a unified interface: regardless of input source,
it returns a list of BoreholePixel objects with bh_id + pixel_pt.

Symbol description (from images):
  - Filled black circle ● ~8-12px radius at drawing scale
  - Label "BH-N" or "BH-N (depth M)" nearby
  - Sometimes annotated with (0W), (P), depth values

Design notes:
  - DO NOT hardcode pixel locations; all detection is relative to image size.
  - The module accepts externally-provided coordinates from an upstream
    pipeline (e.g. a dedicated CAD parser) without modification.
  - Borehole IDs must be normalized to "BH-N" format.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import (
    BoundingBox, BoreholePixel, BoreholeSource,
    DrawingTextResult, PixelPoint, TextRegion,
)
from modules.ocr import normalize_bh_label, parse_depth_from_label


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_boreholes(
    image_bgr: np.ndarray,
    text_result: DrawingTextResult,
    *,
    external_coords: Optional[list[dict]] = None,
) -> list[BoreholePixel]:
    """
    Main entry point for borehole extraction.

    Parameters
    ----------
    image_bgr      : preprocessed drawing image
    text_result    : output of OCR stage
    external_coords: optional list of dicts with keys:
                       bh_id (str), x (float), y (float),
                       depth_m (float, optional)

    Returns list of BoreholePixel sorted by bh_id numerically.
    """
    boreholes: dict[str, BoreholePixel] = {}

    # Priority 1: External / upstream input
    if external_coords:
        for item in external_coords:
            bh_id = normalize_bh_label(str(item.get("bh_id", "")))
            if not bh_id:
                continue
            boreholes[bh_id] = BoreholePixel(
                bh_id=bh_id,
                pixel_pt=PixelPoint(x=float(item["x"]), y=float(item["y"])),
                depth_m=item.get("depth_m"),
                source=BoreholeSource.EXTERNAL,
                symbol_conf=1.0,
            )
        logger.info(f"Loaded {len(boreholes)} boreholes from external source.")

    # Priority 2: OCR label position
    ocr_bhs = _detect_by_ocr_labels(text_result)
    for bh in ocr_bhs:
        if bh.bh_id not in boreholes:
            boreholes[bh.bh_id] = bh

    # Priority 3: Symbol (circle) detection
    symbol_bhs = _detect_by_hough_circles(image_bgr)
    matched = _match_symbols_to_labels(symbol_bhs, list(boreholes.values()))

    # Add unmatched symbol detections with tentative IDs
    for bh in matched:
        if bh.bh_id not in boreholes:
            boreholes[bh.bh_id] = bh

    # Sort numerically by BH number
    result = sorted(
        boreholes.values(),
        key=lambda b: _bh_sort_key(b.bh_id),
    )
    logger.info(f"Final borehole count: {len(result)}")
    return result


def load_external_coords(json_path: str | Path) -> list[dict]:
    """
    Load externally-provided borehole pixel coordinates from a JSON file.

    Expected format:
    [
      {"bh_id": "BH-1", "x": 452.0, "y": 731.0, "depth_m": 53.5},
      ...
    ]
    """
    path = Path(json_path)
    with open(path) as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} external borehole coords from {path.name}")
    return data


# ---------------------------------------------------------------------------
# Detection strategies
# ---------------------------------------------------------------------------

def _detect_by_ocr_labels(
    text_result: DrawingTextResult,
) -> list[BoreholePixel]:
    """
    Use OCR text region bounding boxes to infer borehole positions.

    Strategy:
      - Find text regions matching "BH-N" pattern.
      - The borehole symbol (●) is typically directly adjacent to the label.
      - Use the label bbox centre as an approximate borehole position.
      - Refine with nearby symbol detection if possible.
    """
    boreholes = []
    bh_pattern = re.compile(
        r"\b(?:BH|B\.H\.)[.\-\s]?(\d{1,3})\b", re.IGNORECASE
    )

    for region in text_result.regions:
        if not bh_pattern.search(region.text):
            continue
        if region.confidence < 0.3:
            continue

        bh_id   = normalize_bh_label(region.text)
        depth_m = parse_depth_from_label(region.text)
        centre  = region.bbox.center

        boreholes.append(BoreholePixel(
            bh_id=bh_id,
            pixel_pt=centre,
            bbox=region.bbox,
            source=BoreholeSource.OCR_LABEL,
            label_text=region.text,
            depth_m=depth_m,
            symbol_conf=float(region.confidence),
        ))

    logger.debug(f"OCR label detection: {len(boreholes)} BH labels found.")
    return boreholes


def _detect_by_hough_circles(
    image_bgr: np.ndarray,
    min_radius_frac: float = 0.003,   # fraction of image min dimension
    max_radius_frac: float = 0.012,
) -> list[BoreholePixel]:
    """
    Detect filled circles using Hough Circle Transform.

    Borehole symbols on geotechnical drawings are typically:
      - Solid black filled circles
      - Radius ~5–15 px at typical scan resolution (300 DPI, 1:180 scale)

    Adaptive radius bounds based on image size → robust across scales.
    """
    h, w = image_bgr.shape[:2]
    min_dim = min(h, w)
    min_r = max(4, int(min_dim * min_radius_frac))
    max_r = max(min_r + 2, int(min_dim * max_radius_frac))

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Enhance filled circles: invert + threshold → filled regions appear bright
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    # Morphological close to fill internal noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=min_r * 3,
        param1=50,
        param2=25,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if circles is None:
        logger.debug("Hough circle detection: no circles found.")
        return []

    circles = np.round(circles[0]).astype(int)

    # Filter: only keep circles where the interior is sufficiently dark (black fill)
    candidates = []
    for (cx, cy, r) in circles:
        mask = np.zeros_like(gray)
        cv2.circle(mask, (cx, cy), max(1, r-2), 255, -1)
        mean_val = cv2.mean(gray, mask=mask)[0]
        if mean_val < 100:    # dark fill → likely borehole symbol
            candidates.append(BoreholePixel(
                bh_id=f"BH-?-{cx}-{cy}",   # tentative; matched to label later
                pixel_pt=PixelPoint(x=float(cx), y=float(cy)),
                bbox=BoundingBox(
                    x_min=float(cx-r), y_min=float(cy-r),
                    x_max=float(cx+r), y_max=float(cy+r),
                ),
                source=BoreholeSource.CV_SYMBOL,
                symbol_conf=0.6,
            ))

    logger.debug(f"Hough circle detection: {len(candidates)} candidates.")
    return candidates


def _match_symbols_to_labels(
    symbols: list[BoreholePixel],
    labelled: list[BoreholePixel],
    max_distance_frac: float = 0.05,   # fraction of image diagonal
) -> list[BoreholePixel]:
    """
    Match detected symbol circles to known labelled positions.

    For each symbol, find the nearest labelled BH and assign its ID
    if within distance threshold. Remaining unmatched symbols get
    tentative sequential IDs.
    """
    if not symbols:
        return []

    label_pts = np.array(
        [[b.pixel_pt.x, b.pixel_pt.y] for b in labelled], dtype=float
    ) if labelled else None

    result = []
    used_ids: set[str] = set()
    tentative_count = len(labelled) + 1

    # Estimate image diagonal from symbol positions for threshold
    if symbols:
        xs = [s.pixel_pt.x for s in symbols]
        ys = [s.pixel_pt.y for s in symbols]
        diag = np.hypot(max(xs) - min(xs), max(ys) - min(ys))
        max_dist = max(20, diag * max_distance_frac)
    else:
        max_dist = 50

    for sym in symbols:
        sx, sy = sym.pixel_pt.x, sym.pixel_pt.y
        best_bh_id = None
        best_dist  = max_dist

        if label_pts is not None:
            dists = np.sqrt((label_pts[:, 0] - sx)**2 + (label_pts[:, 1] - sy)**2)
            idx   = int(np.argmin(dists))
            if dists[idx] < best_dist:
                candidate_id = labelled[idx].bh_id
                if candidate_id not in used_ids:
                    best_bh_id = candidate_id
                    best_dist  = dists[idx]

        if best_bh_id:
            used_ids.add(best_bh_id)
            # Refine: use symbol centre (more precise than OCR bbox centre)
            matched = sym.model_copy(update={
                "bh_id": best_bh_id,
                "source": BoreholeSource.CV_SYMBOL,
                "symbol_conf": max(sym.symbol_conf, 0.75),
            })
            result.append(matched)
        else:
            # Unmatched symbol → tentative ID
            tid = f"BH-?{tentative_count}"
            tentative_count += 1
            result.append(sym.model_copy(update={
                "bh_id": tid,
                "symbol_conf": 0.4,
            }))

    return result


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _bh_sort_key(bh_id: str) -> tuple[int, str]:
    m = re.search(r"(\d+)", bh_id)
    return (int(m.group(1)) if m else 9999, bh_id)
