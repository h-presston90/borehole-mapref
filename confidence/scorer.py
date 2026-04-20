"""
confidence/scorer.py
====================
Compute site-level georeferencing confidence and generate QA flags.

The confidence system operates at two levels:

1. Site-level confidence
   How well has the drawing been aligned to the map?
   Inputs: transform RMSE, number of inlier CPs, alignment method,
           spatial consistency of control points.

2. Point-level confidence (computed in transform/solver.py per-borehole)
   How accurately is each individual borehole positioned?
   Inputs: transform RMSE, symbol detection score, extrapolation risk,
           distance to nearest CP.

This module focuses on (1) and the final QA summary.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from borehole_georef.core.models import (
    AlignmentMethod,
    CandidateSite,
    ConfidenceLevel,
    ControlPointSet,
    GeorefBorehole,
    PipelineResult,
    TransformResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Site-level confidence scoring
# ---------------------------------------------------------------------------


def score_site_confidence(
    transform: Optional[TransformResult],
    cps: Optional[ControlPointSet],
    candidate: Optional[CandidateSite],
    method: AlignmentMethod,
) -> tuple[float, ConfidenceLevel, list[str]]:
    """
    Compute a scalar confidence score [0, 1] and ConfidenceLevel for the
    overall site alignment.

    Returns (score, level, qa_messages).
    """
    qa: list[str] = []
    score = 1.0

    # --- Candidate site quality -------------------------------------------
    if candidate is None:
        qa.append("WARNING: No candidate site found; alignment has no geographic anchor")
        score *= 0.1
    elif candidate.confidence_score < 0.4:
        qa.append(
            f"WARNING: Candidate site confidence is low "
            f"({candidate.confidence_score:.2f}); verify site location"
        )
        score *= 0.6

    # --- Transform quality ------------------------------------------------
    if transform is None or not transform.is_valid:
        qa.append("ERROR: No valid transform; georeferencing failed")
        return 0.0, ConfidenceLevel.FAILED, qa

    rmse = transform.rmse_m or 999.0
    if rmse <= 2.0:
        rmse_factor = 1.0
    elif rmse <= 5.0:
        rmse_factor = 0.85
    elif rmse <= 15.0:
        rmse_factor = 0.65
        qa.append(f"WARNING: Transform RMSE {rmse:.1f} m exceeds 5 m threshold")
    elif rmse <= 50.0:
        rmse_factor = 0.35
        qa.append(f"ERROR: Transform RMSE {rmse:.1f} m is very high; results unreliable")
    else:
        rmse_factor = 0.05
        qa.append(f"CRITICAL: Transform RMSE {rmse:.1f} m; human review mandatory")
    score *= rmse_factor

    # --- Number of control points -----------------------------------------
    n_cp = transform.n_control_points
    n_inliers = transform.n_inliers
    if n_cp < 2:
        qa.append("ERROR: Fewer than 2 control points; cannot solve transform")
        score *= 0.0
    elif n_cp == 2:
        qa.append("WARNING: Only 2 CPs; transform is underconstrained (similarity only)")
        score *= 0.7
    elif n_cp == 3:
        score *= 0.85
    elif n_cp >= 4:
        score *= min(1.0, 0.9 + 0.025 * (n_cp - 4))  # bonus for more CPs

    if n_cp > 0 and n_inliers < n_cp * 0.7:
        qa.append(
            f"WARNING: Only {n_inliers}/{n_cp} CPs are inliers; "
            "check for misidentified control points"
        )
        score *= 0.7

    # --- Alignment method penalty -----------------------------------------
    method_factors = {
        AlignmentMethod.MANUAL: 1.0,
        AlignmentMethod.OCR_GEOCODE: 0.9,
        AlignmentMethod.BUILDING_MATCH: 0.85,
        AlignmentMethod.FEATURE_CV: 0.75,
        AlignmentMethod.HYBRID: 0.95,
    }
    score *= method_factors.get(method, 0.7)
    if method == AlignmentMethod.FEATURE_CV:
        qa.append("INFO: Feature-CV alignment should be verified visually")

    # --- Control point geometry check -------------------------------------
    if cps and len(cps.inlier_points()) >= 3:
        geo_qa = _check_cp_geometry(cps)
        qa.extend(geo_qa)
        if any("WARNING" in q or "ERROR" in q for q in geo_qa):
            score *= 0.8

    # --- Transform warnings -----------------------------------------------
    for w in (transform.warnings or []):
        qa.append(f"TRANSFORM: {w}")
        score *= 0.9

    # --- Final level ------------------------------------------------------
    score = max(0.0, min(1.0, score))
    if score >= 0.75:
        level = ConfidenceLevel.HIGH
        qa.append("RESULT: Site confidence HIGH — automated output reliable")
    elif score >= 0.45:
        level = ConfidenceLevel.MEDIUM
        qa.append("RESULT: Site confidence MEDIUM — spot-check recommended")
    elif score > 0.0:
        level = ConfidenceLevel.LOW
        qa.append("RESULT: Site confidence LOW — human review required")
    else:
        level = ConfidenceLevel.FAILED
        qa.append("RESULT: Georeferencing FAILED — do not use output coordinates")

    return score, level, qa


# ---------------------------------------------------------------------------
# Control-point geometry checks
# ---------------------------------------------------------------------------


def _check_cp_geometry(cps: ControlPointSet) -> list[str]:
    """
    Check whether control points are well-distributed across the drawing.
    Poorly distributed CPs (e.g. all on one side) lead to poor extrapolation.
    """
    qa: list[str] = []
    pts = cps.pixel_array()
    if len(pts) < 3:
        return qa

    # Convex hull area as fraction of bounding box area
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(pts)
        hull_area = hull.volume  # in 2D, .volume gives area
    except Exception:
        return qa

    x_range = pts[:, 0].max() - pts[:, 0].min()
    y_range = pts[:, 1].max() - pts[:, 1].min()
    bbox_area = x_range * y_range
    if bbox_area < 1:
        return qa

    coverage = hull_area / bbox_area
    if coverage < 0.3:
        qa.append(
            f"WARNING: Control points cover only {coverage*100:.0f}% of their "
            "bounding box — extrapolation to distant boreholes will be inaccurate"
        )
    elif coverage < 0.5:
        qa.append(
            f"INFO: Control point coverage is moderate ({coverage*100:.0f}%); "
            "consider adding CPs at drawing corners"
        )

    # Check for collinear CPs (very bad for affine/homography)
    if len(pts) >= 3:
        _, singular_values, _ = np.linalg.svd(pts - pts.mean(axis=0))
        condition = singular_values[0] / max(singular_values[-1], 1e-12)
        if condition > 100:
            qa.append(
                "WARNING: Control points are nearly collinear; "
                "add CPs off the main axis"
            )

    return qa


# ---------------------------------------------------------------------------
# Consistency checks against map context
# ---------------------------------------------------------------------------


def check_map_consistency(
    boreholes: list[GeorefBorehole],
    candidate: CandidateSite,
) -> list[str]:
    """
    Check whether transformed borehole positions fall within the expected
    geographic extent of the candidate site.
    """
    qa: list[str] = []
    if not candidate.bbox:
        return qa

    bbox = candidate.bbox
    for bh in boreholes:
        in_bbox = (
            bbox.west <= bh.lon <= bbox.east
            and bbox.south <= bh.lat <= bbox.north
        )
        if not in_bbox:
            qa.append(
                f"WARNING: {bh.bh_id} ({bh.lon:.6f}, {bh.lat:.6f}) "
                "lies outside candidate site bounding box"
            )

    return qa


# ---------------------------------------------------------------------------
# Human review flag
# ---------------------------------------------------------------------------


def requires_human_review(result: PipelineResult) -> bool:
    """
    Return True if the result requires mandatory human review before use.
    """
    if result.site_confidence in (ConfidenceLevel.LOW, ConfidenceLevel.FAILED):
        return True
    if result.transform and (result.transform.rmse_m or 999) > 10:
        return True
    if result.transform and result.transform.n_inliers < 3:
        return True
    any_low = any(
        bh.point_confidence in (ConfidenceLevel.LOW, ConfidenceLevel.FAILED)
        for bh in result.boreholes
    )
    if any_low:
        return True
    return False
