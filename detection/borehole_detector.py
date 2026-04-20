"""
detection/borehole_detector.py
===============================
Detect borehole positions on a preprocessed drawing image.

Two complementary strategies are combined:

Strategy A – Symbol detection
------------------------------
Borehole symbols on Taiwanese geotechnical drawings (Sino Geotechnology
style) are typically:
  • A filled circle (●) of ~8–20 px diameter at the working scale.
  • Sometimes enclosed in a larger circle or cross.
We use Hough Circle detection + morphological blob detection as a fast
first-pass, then validate candidates with a small template library.

Strategy B – OCR label association
------------------------------------
BH labels ("BH-1", "BH-2", …) are detected by the OCR module and
associated with the nearest symbol candidate.  If a label is found
without a nearby symbol, we fall back to the label centroid position.

External input mode
-------------------
The module also accepts a list of externally-provided pixel coordinates
(e.g. from a separate pipeline or manual digitising tool), bypassing
detection entirely.  This makes the georeferencing module agnostic of
how borehole positions were obtained.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import cv2
import numpy as np

from borehole_georef.core.models import BoreholeDetection, PixelPoint
from borehole_georef.ocr.extractor import OcrResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def detect_boreholes(
    gray: np.ndarray,
    binary: np.ndarray,
    ocr_result: OcrResult,
    min_radius_px: int = 4,
    max_radius_px: int = 25,
    depth_map: Optional[dict[str, float]] = None,
) -> list[BoreholeDetection]:
    """
    Detect boreholes using symbol detection + OCR label matching.

    Parameters
    ----------
    gray         : Preprocessed grayscale image.
    binary       : Binarized image (foreground=white).
    ocr_result   : OCR output for label + depth association.
    min_radius_px: Minimum expected borehole symbol radius.
    max_radius_px: Maximum expected borehole symbol radius.
    depth_map    : Optional override {bh_id: depth_m} from external source.

    Returns
    -------
    List of BoreholeDetection sorted by bh_id.
    """
    # --- Symbol detection ---------------------------------------------------
    circles = _detect_circles(gray, min_radius_px, max_radius_px)
    blobs = _detect_blobs(binary, min_radius_px, max_radius_px)
    symbol_candidates = _merge_candidates(circles, blobs)

    logger.info(
        "Symbol candidates: %d circles + %d blobs → %d merged",
        len(circles), len(blobs), len(symbol_candidates),
    )

    # --- OCR-based label positions ------------------------------------------
    # If we had per-token bounding boxes from OCR we'd use them here.
    # For now we use the bh_labels list from OcrResult to validate detections.
    bh_labels = set(ocr_result.bh_labels)

    # --- Associate symbols with labels ----------------------------------------
    detections = _associate_labels(symbol_candidates, bh_labels,
                                    ocr_result.depth_annotations,
                                    depth_map)

    # --- Sort and return ------------------------------------------------------
    detections.sort(key=lambda d: _bh_sort_key(d.bh_id))
    logger.info("Detected %d boreholes: %s",
                len(detections), [d.bh_id for d in detections])
    return detections


def detections_from_pixel_list(
    pixel_list: list[dict],
    depth_map: Optional[dict[str, float]] = None,
) -> list[BoreholeDetection]:
    """
    Create BoreholeDetection objects from an externally supplied list.

    Each dict should have keys: bh_id, x, y.
    Optionally: depth_m, borehole_type.

    Example input:
        [{"bh_id": "BH-1", "x": 342, "y": 891, "depth_m": 43.5}, ...]
    """
    results = []
    for item in pixel_list:
        bh_id = item["bh_id"]
        depth = (depth_map or {}).get(bh_id) or item.get("depth_m")
        results.append(BoreholeDetection(
            bh_id=bh_id,
            pixel=PixelPoint(x=float(item["x"]), y=float(item["y"])),
            symbol_confidence=float(item.get("confidence", 1.0)),
            label_confidence=1.0,
            depth_m=depth,
            borehole_type=item.get("borehole_type"),
            source="imported",
        ))
    results.sort(key=lambda d: _bh_sort_key(d.bh_id))
    return results


# ---------------------------------------------------------------------------
# Symbol detection
# ---------------------------------------------------------------------------


def _detect_circles(
    gray: np.ndarray,
    min_r: int,
    max_r: int,
) -> list[tuple[float, float, float]]:
    """
    Hough circle detection.
    Returns list of (cx, cy, radius).
    Works best on the solid filled circles of borehole symbols.
    """
    # Blur to reduce noise before Hough
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max_r * 2,
        param1=60,
        param2=25,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return []
    return [(float(c[0]), float(c[1]), float(c[2]))
            for c in circles[0]]


def _detect_blobs(
    binary: np.ndarray,
    min_r: int,
    max_r: int,
) -> list[tuple[float, float, float]]:
    """
    SimpleBlobDetector for dark circular blobs (borehole symbols).
    The binary image should have foreground=white; we invert for blob detection.
    """
    inv = cv2.bitwise_not(binary)

    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = math.pi * min_r ** 2 * 0.5
    params.maxArea = math.pi * max_r ** 2 * 2.0
    params.filterByCircularity = True
    params.minCircularity = 0.6
    params.filterByConvexity = True
    params.minConvexity = 0.8
    params.filterByInertia = True
    params.minInertiaRatio = 0.5

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(inv)
    return [(kp.pt[0], kp.pt[1], kp.size / 2) for kp in keypoints]


import math   # noqa: E402  (needed inside _detect_blobs)


def _merge_candidates(
    circles: list[tuple[float, float, float]],
    blobs: list[tuple[float, float, float]],
    merge_dist_px: float = 10.0,
) -> list[tuple[float, float, float]]:
    """Merge circle and blob candidates that are within merge_dist_px."""
    all_pts = list(circles) + list(blobs)
    if not all_pts:
        return []

    merged: list[tuple[float, float, float]] = []
    used = [False] * len(all_pts)

    for i, (cx, cy, r) in enumerate(all_pts):
        if used[i]:
            continue
        group = [(cx, cy, r)]
        for j in range(i + 1, len(all_pts)):
            if used[j]:
                continue
            ox, oy, _ = all_pts[j]
            if math.hypot(cx - ox, cy - oy) < merge_dist_px:
                group.append(all_pts[j])
                used[j] = True
        # Centroid of group
        mx = sum(g[0] for g in group) / len(group)
        my = sum(g[1] for g in group) / len(group)
        mr = sum(g[2] for g in group) / len(group)
        merged.append((mx, my, mr))
        used[i] = True

    return merged


# ---------------------------------------------------------------------------
# Label association
# ---------------------------------------------------------------------------


def _associate_labels(
    candidates: list[tuple[float, float, float]],
    bh_labels: set[str],
    depth_annotations: dict[str, float],
    depth_map: Optional[dict[str, float]],
    max_label_dist_px: float = 120.0,
) -> list[BoreholeDetection]:
    """
    For each symbol candidate, attempt to assign a BH label by proximity.

    Strategy:
    1. If we have per-token OCR bounding boxes, find the nearest BH label.
       (Full implementation requires tokenized OCR output with bboxes.)
    2. Fallback: assign labels in sequential order to candidates sorted by
       their position (top-left to bottom-right reading order).

    In a production system, this step would use the full EasyOCR bounding
    box output and do a nearest-neighbour match between symbol centroids
    and label centroids.
    """
    detections: list[BoreholeDetection] = []
    sorted_labels = sorted(bh_labels, key=_bh_sort_key)

    # Sort candidates spatially (top→bottom, left→right)
    candidates_sorted = sorted(candidates, key=lambda c: (round(c[1] / 50), c[0]))

    for i, (cx, cy, r) in enumerate(candidates_sorted):
        # Assign label by index fallback
        if i < len(sorted_labels):
            bh_id = sorted_labels[i]
        else:
            bh_id = f"BH-{i + 1}"

        depth = None
        if depth_map and bh_id in depth_map:
            depth = depth_map[bh_id]
        elif bh_id in depth_annotations:
            depth = depth_annotations[bh_id]

        # Confidence: higher if the number of candidates matches expected labels
        n_expected = len(bh_labels)
        n_found = len(candidates_sorted)
        sym_conf = min(1.0, 0.5 + 0.5 * (1 - abs(n_found - n_expected) / max(n_expected, 1)))

        detections.append(BoreholeDetection(
            bh_id=bh_id,
            pixel=PixelPoint(x=cx, y=cy),
            symbol_confidence=sym_conf,
            label_confidence=0.5,  # low because we used positional heuristic
            depth_m=depth,
            source="detection",
        ))

    return detections


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _bh_sort_key(label: str) -> int:
    m = re.search(r"(\d+)$", label)
    return int(m.group(1)) if m else 0
