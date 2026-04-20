"""
core/pipeline.py
================
Top-level pipeline orchestrator.

Calling pipeline.run() executes the full sequence:
  ingest → preprocess → OCR → site search → map tile fetch →
  alignment (semi-auto) → borehole detection → transform →
  confidence → export

In a real deployment, the alignment step is interactive: the FastAPI
backend calls up to the alignment step, then pauses and waits for the
human operator to confirm or adjust control points via the UI, then
resumes from the transform step.

For CLI / batch use, you can supply pre-built control points to skip the
interactive step.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from borehole_georef.confidence.scorer import (
    check_map_consistency,
    requires_human_review,
    score_site_confidence,
)
from borehole_georef.core.models import (
    AlignmentMethod,
    BoreholeDetection,
    ConfidenceLevel,
    ControlPoint,
    ControlPointSet,
    GeoPoint,
    PipelineResult,
    PixelPoint,
    ProjectMetadata,
    TransformType,
)
from borehole_georef.detection.borehole_detector import (
    detect_boreholes,
    detections_from_pixel_list,
)
from borehole_georef.ingestion.loader import load_drawing
from borehole_georef.ocr.extractor import extract_text
from borehole_georef.preprocessing.processor import preprocess_drawing
from borehole_georef.search.geocoder import find_candidate_sites, manual_site
from borehole_georef.search.map_tiles import fetch_map_image
from borehole_georef.transform.solver import georeference_boreholes, solve_transform

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------


def run(
    source_path: str | Path,
    project: ProjectMetadata,
    *,
    # Alignment overrides
    control_points_data: Optional[list[dict]] = None,
    manual_lat: Optional[float] = None,
    manual_lon: Optional[float] = None,
    # Borehole input overrides
    borehole_pixels: Optional[list[dict]] = None,
    # Options
    transform_type: Optional[TransformType] = None,
    ocr_backend: str = "easyocr",
    map_provider: str = "auto",
    export_dir: Optional[Path] = None,
) -> PipelineResult:
    """
    Run the full borehole georeferencing pipeline.

    Parameters
    ----------
    source_path         : Path to the drawing (image or PDF).
    project             : ProjectMetadata with site hints.
    control_points_data : Pre-built CPs as list of dicts:
                          [{id, px_x, px_y, geo_lon, geo_lat}, ...]
                          If None, only site search is performed and the
                          result is returned for human review.
    manual_lat/lon      : Skip geocoding; use this as the site center.
    borehole_pixels     : Pre-digitised borehole positions (skip detection).
                          [{bh_id, x, y, depth_m, borehole_type}, ...]
    transform_type      : Force a specific transform (otherwise auto).
    ocr_backend         : "easyocr" or "tesseract".
    map_provider        : "google" | "osm" | "auto".
    export_dir          : If set, write GeoJSON + QA report here.

    Returns
    -------
    PipelineResult
    """
    logger.info("=== Pipeline start: %s ===", source_path)

    # -----------------------------------------------------------------------
    # Stage 1: Ingest
    # -----------------------------------------------------------------------
    gray, color, drawing_meta = load_drawing(source_path)
    logger.info("Stage 1 complete: drawing loaded")

    # -----------------------------------------------------------------------
    # Stage 2: Preprocess
    # -----------------------------------------------------------------------
    enhanced, binary, drawing_meta = preprocess_drawing(
        gray, drawing_meta,
        parse_scale_bar=True,
    )
    # Propagate scale from project metadata if not detected
    if drawing_meta.pixel_size_m is None and project.drawing_scale and drawing_meta.dpi:
        drawing_meta = drawing_meta.model_copy(update={
            "pixel_size_m": project.drawing_scale / (drawing_meta.dpi * 39.3701)
        })
    logger.info("Stage 2 complete: preprocessing done, pixel_size=%.5f m/px",
                drawing_meta.pixel_size_m or 0)

    # -----------------------------------------------------------------------
    # Stage 3: OCR
    # -----------------------------------------------------------------------
    ocr_result = extract_text(enhanced, backend=ocr_backend)
    # Propagate any scale found by OCR back to metadata
    if ocr_result.scale_denominator and drawing_meta.pixel_size_m is None:
        if drawing_meta.dpi:
            drawing_meta = drawing_meta.model_copy(update={
                "pixel_size_m": ocr_result.scale_denominator / (drawing_meta.dpi * 39.3701)
            })
    drawing_meta = drawing_meta.model_copy(update={"ocr_text": ocr_result.raw_text})
    logger.info("Stage 3 complete: OCR extracted %d BH labels, scale=%s",
                len(ocr_result.bh_labels), ocr_result.scale_text)

    # -----------------------------------------------------------------------
    # Stage 4: Candidate site search
    # -----------------------------------------------------------------------
    if manual_lat is not None and manual_lon is not None:
        candidate = manual_site(manual_lat, manual_lon, name="Manual entry")
        logger.info("Stage 4: using manual site @ %.6f, %.6f", manual_lat, manual_lon)
    else:
        candidates = find_candidate_sites(
            ocr_result,
            city_hint=project.city or "台灣",
        )
        candidate = candidates[0] if candidates else None
        logger.info(
            "Stage 4 complete: %d candidates, best=%s (score=%.2f)",
            len(candidates),
            candidate.formatted_address if candidate else "None",
            candidate.confidence_score if candidate else 0,
        )

    # -----------------------------------------------------------------------
    # Stage 5: Map tile retrieval (for alignment reference)
    # -----------------------------------------------------------------------
    map_img = None
    map_bbox = None
    if candidate:
        try:
            map_img, map_bbox = fetch_map_image(candidate, provider=map_provider)
            logger.info("Stage 5: map tile fetched, bbox=%s", map_bbox)
        except Exception as exc:
            logger.warning("Stage 5: map tile fetch failed: %s", exc)

    # -----------------------------------------------------------------------
    # Stage 6: Alignment — build control point set
    # -----------------------------------------------------------------------
    cps: Optional[ControlPointSet] = None
    alignment_method = AlignmentMethod.MANUAL

    if control_points_data:
        cps = _build_control_points(project.project_id, control_points_data)
        alignment_method = AlignmentMethod.MANUAL
        logger.info("Stage 6: %d control points loaded from input", len(cps.points))
    else:
        # No CPs supplied → return partial result for human review
        logger.info(
            "Stage 6: No control points provided; "
            "returning partial result for human review"
        )
        partial = PipelineResult(
            project=project,
            drawing=drawing_meta,
            candidate_site=candidate,
            site_confidence=ConfidenceLevel.FAILED,
            site_confidence_score=0.0,
            alignment_method=AlignmentMethod.MANUAL,
            qa_summary=[
                "PARTIAL: No control points supplied. "
                "Use the UI to pick CPs on the drawing and map, "
                "then rerun with control_points_data."
            ],
            human_review_required=True,
        )
        _maybe_export(partial, export_dir)
        return partial

    # -----------------------------------------------------------------------
    # Stage 7: Solve transform
    # -----------------------------------------------------------------------
    transform = solve_transform(cps, transform_type=transform_type)
    logger.info(
        "Stage 7: transform solved, type=%s RMSE=%.2f m",
        transform.transform_type, transform.rmse_m or 0,
    )

    # -----------------------------------------------------------------------
    # Stage 8: Borehole detection / ingestion
    # -----------------------------------------------------------------------
    if borehole_pixels:
        detections: list[BoreholeDetection] = detections_from_pixel_list(
            borehole_pixels,
            depth_map=ocr_result.depth_annotations,
        )
        logger.info("Stage 8: %d boreholes loaded from external pixel list", len(detections))
    else:
        detections = detect_boreholes(enhanced, binary, ocr_result)
        logger.info("Stage 8: %d boreholes detected", len(detections))

    # -----------------------------------------------------------------------
    # Stage 9: Coordinate transform
    # -----------------------------------------------------------------------
    boreholes = []
    if transform.is_valid:
        boreholes = georeference_boreholes(detections, transform, cps)
    logger.info("Stage 9: %d boreholes georeferenced", len(boreholes))

    # -----------------------------------------------------------------------
    # Stage 10: Confidence scoring + QA
    # -----------------------------------------------------------------------
    site_score, site_level, qa_msgs = score_site_confidence(
        transform, cps, candidate, alignment_method
    )
    if candidate:
        map_qa = check_map_consistency(boreholes, candidate)
        qa_msgs.extend(map_qa)

    result = PipelineResult(
        project=project,
        drawing=drawing_meta,
        candidate_site=candidate,
        control_points=cps,
        transform=transform,
        boreholes=boreholes,
        site_confidence=site_level,
        site_confidence_score=site_score,
        alignment_method=alignment_method,
        qa_summary=qa_msgs,
        human_review_required=requires_human_review(
            PipelineResult(  # temp obj for check
                project=project, drawing=drawing_meta,
                transform=transform, boreholes=boreholes,
                site_confidence=site_level,
            )
        ),
    )

    logger.info(
        "=== Pipeline complete: %s  site_confidence=%s  review=%s ===",
        source_path, site_level, result.human_review_required,
    )
    _maybe_export(result, export_dir)
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_control_points(
    drawing_id: str,
    data: list[dict],
) -> ControlPointSet:
    """
    Build a ControlPointSet from a list of dicts.
    Expected keys: id (optional), px_x, px_y, geo_lon, geo_lat.
    """
    points = []
    for i, d in enumerate(data):
        points.append(ControlPoint(
            id=str(d.get("id", i)),
            pixel=PixelPoint(x=float(d["px_x"]), y=float(d["px_y"])),
            geo=GeoPoint(lon=float(d["geo_lon"]), lat=float(d["geo_lat"])),
            source=d.get("source", "manual"),
            weight=float(d.get("weight", 1.0)),
        ))
    return ControlPointSet(drawing_id=drawing_id, points=points)


def _maybe_export(result: PipelineResult, export_dir: Optional[Path]) -> None:
    if not export_dir:
        return
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    pid = result.project.project_id

    # GeoJSON
    geojson_path = export_dir / f"{pid}_boreholes.geojson"
    geojson_path.write_text(
        json.dumps(result.to_geojson(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # QA report
    qa_path = export_dir / f"{pid}_qa.txt"
    lines = [
        f"Project: {pid}",
        f"Drawing: {result.drawing.source_path}",
        f"Site confidence: {result.site_confidence.value} "
        f"({result.site_confidence_score:.2f})",
        f"Transform RMSE: {result.transform.rmse_m if result.transform else 'N/A'} m",
        f"Boreholes: {len(result.boreholes)}",
        "---",
    ] + result.qa_summary
    qa_path.write_text("\n".join(lines), encoding="utf-8")

    logger.info("Exported results to %s", export_dir)
