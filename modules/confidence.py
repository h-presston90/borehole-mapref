"""
modules/confidence.py
---------------------
Stage 6: Confidence scoring and Quality Assurance.

This module assigns reliability scores at two levels:

  SITE-LEVEL (georeferencing quality):
    - How well does the transform fit the control points?
    - Is the transform geometrically stable?
    - Does the inferred scale match the stated scale bar?
    - Does the inferred north match the drawn north arrow?

  POINT-LEVEL (individual borehole):
    - Distance from nearest GCP (further → less reliable)
    - Is the point inside the drawing boundary / site footprint?
    - Was the borehole detected reliably (symbol vs OCR vs external)?
    - Does interpolated depth make geological sense? (optional)

Output:
  - ConfidenceLevel (HIGH / MEDIUM / LOW / FAILED) per item
  - Numeric score 0.0–1.0
  - List of QA flags (human-readable warnings)
  - Flag: needs_human_review (bool)
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from loguru import logger

from core.models import (
    BoreholeGeo, BoreholePixel, BoreholeSource, ConfidenceLevel,
    ControlPoint, PipelineResult, ScaleBarResult, TransformResult,
)
from core.config import settings


# ---------------------------------------------------------------------------
# Site-level confidence
# ---------------------------------------------------------------------------

def score_transform(
    transform: TransformResult,
    scale_result: Optional[ScaleBarResult] = None,
    stated_north_deg: Optional[float] = None,
) -> tuple[ConfidenceLevel, list[str]]:
    """
    Evaluate overall georeferencing quality.

    Returns (ConfidenceLevel, list_of_qa_flags).
    """
    flags: list[str] = []
    score = 1.0   # start optimistic; deductions applied below

    # --- GCP count ---
    n = transform.num_control_points
    if n == 0:
        return ConfidenceLevel.FAILED, ["No control points: transform not validated."]
    if n < 3:
        score -= 0.3
        flags.append(f"WARNING: Only {n} GCP(s). Transform underconstrained.")
    elif n < 4:
        score -= 0.1
        flags.append(f"INFO: {n} GCPs. Affine / similarity only; no outlier rejection.")

    # --- RMSE ---
    rmse = transform.rmse_meters
    if rmse > settings.rmse_low_threshold_m:
        score -= 0.4
        flags.append(f"ERROR: RMSE {rmse:.1f}m exceeds low threshold "
                     f"({settings.rmse_low_threshold_m}m). Human review required.")
    elif rmse > settings.rmse_high_threshold_m:
        score -= 0.2
        flags.append(f"WARNING: RMSE {rmse:.1f}m exceeds high threshold "
                     f"({settings.rmse_high_threshold_m}m). Spot-check recommended.")
    else:
        flags.append(f"OK: RMSE {rmse:.2f}m within acceptable range.")

    # --- Scale consistency check ---
    if scale_result and scale_result.scale_ratio:
        expected_mpp = _scale_ratio_to_mpp(scale_result.scale_ratio)
        actual_mpp   = transform.scale_m_per_px
        ratio = actual_mpp / expected_mpp if expected_mpp > 0 else 1.0
        if not (0.7 < ratio < 1.4):
            score -= 0.2
            flags.append(
                f"WARNING: Solved scale {actual_mpp:.4f} m/px differs significantly "
                f"from scale bar ({expected_mpp:.4f} m/px, ratio={ratio:.2f}). "
                f"Check scale bar interpretation."
            )
        else:
            flags.append(f"OK: Scale consistent (ratio={ratio:.2f}).")

    # --- North arrow consistency ---
    if stated_north_deg is not None:
        rot_diff = abs(transform.rotation_deg - stated_north_deg)
        rot_diff = min(rot_diff, 360 - rot_diff)   # wrap
        if rot_diff > 15:
            score -= 0.15
            flags.append(
                f"WARNING: Transform rotation {transform.rotation_deg:.1f}° differs "
                f"from north arrow {stated_north_deg:.1f}° by {rot_diff:.1f}°."
            )
        else:
            flags.append(f"OK: Rotation consistent with north arrow (Δ={rot_diff:.1f}°).")

    # --- Transform stability (condition number for affine) ---
    if len(transform.matrix) == 6:
        M = np.array(transform.matrix[:4]).reshape(2, 2)
        cond = np.linalg.cond(M)
        if cond > 100:
            score -= 0.2
            flags.append(f"WARNING: Transform matrix ill-conditioned (κ={cond:.0f}). "
                         f"GCPs may be collinear or nearly so.")

    # Map score to level
    score = max(0.0, min(1.0, score))
    if score >= 0.75:
        level = ConfidenceLevel.HIGH
    elif score >= 0.45:
        level = ConfidenceLevel.MEDIUM
    else:
        level = ConfidenceLevel.LOW

    return level, flags


# ---------------------------------------------------------------------------
# Point-level confidence
# ---------------------------------------------------------------------------

def score_borehole(
    bh_geo: BoreholeGeo,
    bh_pixel: BoreholePixel,
    control_points: list[ControlPoint],
    transform: TransformResult,
    drawing_width_px: int,
    drawing_height_px: int,
) -> tuple[ConfidenceLevel, float, list[str]]:
    """
    Evaluate confidence for a single borehole coordinate.

    Returns (ConfidenceLevel, numeric_score_0_to_1, qa_flags).
    """
    flags:  list[str] = []
    score = 1.0

    # --- Distance from nearest GCP ---
    gcp_dist_px = _nearest_gcp_distance(bh_pixel, control_points)
    diag = math.hypot(drawing_width_px, drawing_height_px)
    rel_dist = gcp_dist_px / max(diag, 1.0)

    if rel_dist > 0.5:
        score -= 0.35
        flags.append(f"WARNING: BH is far from nearest GCP "
                     f"({gcp_dist_px:.0f}px). Extrapolation risk.")
    elif rel_dist > 0.25:
        score -= 0.15
        flags.append(f"INFO: BH at moderate distance from nearest GCP.")

    # --- Detection source reliability ---
    source_scores = {
        BoreholeSource.EXTERNAL:   0.0,
        BoreholeSource.MANUAL:     0.0,
        BoreholeSource.OCR_LABEL:  0.05,
        BoreholeSource.CV_SYMBOL:  0.10,
    }
    score -= source_scores.get(bh_pixel.source, 0.10)
    if bh_pixel.source == BoreholeSource.CV_SYMBOL and bh_pixel.symbol_conf < 0.5:
        score -= 0.1
        flags.append(f"WARNING: Low symbol detection confidence ({bh_pixel.symbol_conf:.2f}).")

    # --- Tentative ID (not confirmed) ---
    if "?" in bh_geo.bh_id:
        score -= 0.25
        flags.append(f"ERROR: Borehole ID not confirmed — '{bh_geo.bh_id}'. Manual review needed.")

    # --- Boundary check: point inside drawing extent ---
    in_bounds = (
        0 <= bh_pixel.pixel_pt.x <= drawing_width_px and
        0 <= bh_pixel.pixel_pt.y <= drawing_height_px
    )
    if not in_bounds:
        score -= 0.3
        flags.append(f"ERROR: Borehole pixel coords outside drawing bounds.")

    # --- Transform RMSE contribution ---
    if transform.rmse_meters > settings.rmse_low_threshold_m:
        score -= 0.2

    score = max(0.0, min(1.0, score))
    if score >= 0.75:
        level = ConfidenceLevel.HIGH
    elif score >= 0.45:
        level = ConfidenceLevel.MEDIUM
    else:
        level = ConfidenceLevel.LOW

    return level, score, flags


# ---------------------------------------------------------------------------
# Batch QA over full pipeline result
# ---------------------------------------------------------------------------

def run_qa(result: PipelineResult) -> PipelineResult:
    """
    Run full QA over a PipelineResult; populate confidence fields in-place.

    Called as the final pipeline stage before export.
    Mutates result.boreholes_geo confidence and flags, and sets
    result.overall_confidence.
    """
    warnings: list[str] = list(result.warnings)

    # --- Transform-level QA ---
    if result.transform is None:
        result.overall_confidence = ConfidenceLevel.FAILED
        result.warnings = ["No transform computed — pipeline incomplete."]
        return result

    site_conf, site_flags = score_transform(
        result.transform,
        scale_result=result.scale_result,
        stated_north_deg=(result.project.north_angle_deg
                          if result.project else None),
    )
    warnings.extend(site_flags)

    # --- Per-borehole QA ---
    dw = result.source_image.width_px
    dh = result.source_image.height_px

    pixel_lookup = {b.bh_id: b for b in result.boreholes_pixel}

    updated_bhs = []
    low_count = 0

    for bh_geo in result.boreholes_geo:
        bh_pixel = pixel_lookup.get(bh_geo.bh_id)
        if bh_pixel is None:
            bh_geo.qa_flags.append("ERROR: No pixel source found for this BH.")
            bh_geo.point_confidence = ConfidenceLevel.LOW
            low_count += 1
            updated_bhs.append(bh_geo)
            continue

        pt_conf, pt_score, pt_flags = score_borehole(
            bh_geo, bh_pixel,
            result.control_points,
            result.transform,
            dw, dh,
        )
        bh_geo.point_confidence = pt_conf
        bh_geo.qa_flags         = pt_flags
        bh_geo.point_residual_m = bh_pixel.symbol_conf   # reuse for numeric score

        if pt_conf == ConfidenceLevel.LOW:
            low_count += 1

        updated_bhs.append(bh_geo)

    result.boreholes_geo = updated_bhs

    # --- Overall confidence ---
    n_bh = len(result.boreholes_geo)
    low_fraction = low_count / max(n_bh, 1)

    if site_conf == ConfidenceLevel.FAILED:
        result.overall_confidence = ConfidenceLevel.FAILED
    elif site_conf == ConfidenceLevel.LOW or low_fraction > 0.5:
        result.overall_confidence = ConfidenceLevel.LOW
    elif site_conf == ConfidenceLevel.HIGH and low_fraction < 0.1:
        result.overall_confidence = ConfidenceLevel.HIGH
    else:
        result.overall_confidence = ConfidenceLevel.MEDIUM

    result.warnings = warnings
    logger.info(
        f"QA complete: overall={result.overall_confidence.value}, "
        f"{low_count}/{n_bh} boreholes LOW confidence."
    )
    return result


def needs_human_review(result: PipelineResult) -> bool:
    """Return True if the result requires human verification."""
    return result.overall_confidence in (
        ConfidenceLevel.LOW, ConfidenceLevel.FAILED
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nearest_gcp_distance(
    bh: BoreholePixel, gcps: list[ControlPoint]
) -> float:
    """Return pixel distance from borehole to nearest enabled GCP."""
    active = [g for g in gcps if g.enabled]
    if not active:
        return float("inf")
    pts = np.array([[g.image_pt.x, g.image_pt.y] for g in active])
    bpt = np.array([bh.pixel_pt.x, bh.pixel_pt.y])
    return float(np.min(np.sqrt(np.sum((pts - bpt)**2, axis=1))))


def _scale_ratio_to_mpp(ratio: float, scan_dpi: float = 300.0) -> float:
    """
    Convert a drawing scale ratio (e.g. 180 for 1:180) to metres per pixel.

    At 300 DPI: 1 inch = 1/300 m (on paper) → ratio/300 m in reality.
    """
    inches_per_pixel = 1.0 / scan_dpi
    meters_per_inch  = 0.0254
    return ratio * inches_per_pixel * meters_per_inch


def generate_qa_report(result: PipelineResult) -> str:
    """Generate a human-readable QA report string."""
    lines = [
        "=" * 60,
        f"QA REPORT — {result.project.project_id}",
        f"Drawing : {result.source_image.file_path.name}",
        f"Boreholes: {len(result.boreholes_geo)}",
        f"Overall confidence: {result.overall_confidence.value}",
        "=" * 60,
    ]

    if result.transform:
        t = result.transform
        lines += [
            f"\nTRANSFORM",
            f"  Type    : {t.transform_type.value}",
            f"  Method  : {t.alignment_method.value}",
            f"  GCPs    : {t.num_control_points}",
            f"  RMSE    : {t.rmse_meters:.2f} m",
            f"  Scale   : {t.scale_m_per_px:.4f} m/px",
            f"  Rotation: {t.rotation_deg:.1f}°",
        ]

    lines.append("\nWARNINGS:")
    for w in result.warnings:
        lines.append(f"  • {w}")

    lines.append("\nBOREHOLES:")
    for bh in result.boreholes_geo:
        flag_str = "; ".join(bh.qa_flags[:2]) if bh.qa_flags else "OK"
        lines.append(
            f"  {bh.bh_id:8s} lon={bh.lon:.6f} lat={bh.lat:.6f} "
            f"conf={bh.point_confidence.value:6s} | {flag_str}"
        )

    lines.append("=" * 60)
    return "\n".join(lines)
