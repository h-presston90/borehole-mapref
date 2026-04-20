"""
ui/api.py
=========
FastAPI backend for the borehole georeferencing semi-automated UI.

Session model
-------------
Each drawing being processed is tracked as a "session" (in-memory dict
keyed by session_id).  A production deployment would use a database or
Redis instead.

Workflow endpoints
------------------
POST /sessions/new          Upload drawing + project metadata → session_id
GET  /sessions/{id}/state   Return current pipeline state (partial result)
POST /sessions/{id}/site    Confirm or override candidate site
POST /sessions/{id}/cps     Submit control points from the UI map
POST /sessions/{id}/run     Execute transform + detection + georef stages
GET  /sessions/{id}/result  Download final GeoJSON + QA report
POST /sessions/{id}/export  Export to file

Static files
------------
The Vue/Leaflet frontend is served from ui/static/.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from borehole_georef.core.models import (
    CandidateSite,
    ConfidenceLevel,
    GeoPoint,
    PipelineResult,
    ProjectMetadata,
    TransformType,
)
from borehole_georef.core.pipeline import run
from borehole_georef.search.geocoder import find_candidate_sites, manual_site
from borehole_georef.search.map_tiles import fetch_map_image

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Borehole Georeferencing API",
    description="Semi-automated pipeline for recovering borehole coordinates "
                "from scanned site drawings.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store (replace with Redis / DB in production)
_SESSIONS: dict[str, dict[str, Any]] = {}
UPLOAD_DIR = Path("/tmp/borehole_georef_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class ProjectCreateRequest(BaseModel):
    project_id: str
    project_name: Optional[str] = None
    address_hint: Optional[str] = None
    city: Optional[str] = "台灣"
    country: str = "Taiwan"
    drawing_scale: Optional[float] = None


class SiteConfirmRequest(BaseModel):
    """Operator confirms or overrides the candidate site."""
    lat: float
    lon: float
    radius_m: float = 500.0
    confirmed_name: Optional[str] = None


class ControlPointsRequest(BaseModel):
    """List of control point correspondences from the UI."""
    points: list[dict]   # [{id, px_x, px_y, geo_lon, geo_lat}]


class RunRequest(BaseModel):
    transform_type: Optional[str] = None  # "similarity"|"affine"|"homography"
    borehole_pixels: Optional[list[dict]] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/sessions/new")
async def create_session(
    file: UploadFile = File(...),
    project_id: str = Form(...),
    project_name: Optional[str] = Form(None),
    address_hint: Optional[str] = Form(None),
    city: Optional[str] = Form("台灣"),
    drawing_scale: Optional[float] = Form(None),
):
    """
    Upload a drawing and initialise a new processing session.
    Returns {session_id, drawing_path, ocr_hints}.
    """
    session_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{session_id}_{file.filename}"
    content = await file.read()
    save_path.write_bytes(content)

    project = ProjectMetadata(
        project_id=project_id,
        project_name=project_name,
        address_hint=address_hint,
        city=city,
        drawing_scale=drawing_scale,
    )

    # Run partial pipeline: ingest + preprocess + OCR + site search only
    from borehole_georef.ingestion.loader import load_drawing
    from borehole_georef.ocr.extractor import extract_text
    from borehole_georef.preprocessing.processor import preprocess_drawing

    gray, color, drawing_meta = load_drawing(save_path)
    enhanced, binary, drawing_meta = preprocess_drawing(gray, drawing_meta)
    ocr_result = extract_text(enhanced)

    candidates = find_candidate_sites(ocr_result, city_hint=city or "台灣")

    _SESSIONS[session_id] = {
        "project": project,
        "drawing_path": str(save_path),
        "drawing_meta": drawing_meta,
        "enhanced": enhanced,
        "binary": binary,
        "ocr_result": ocr_result,
        "candidates": candidates,
        "confirmed_site": candidates[0] if candidates else None,
        "control_points": None,
        "result": None,
    }

    return {
        "session_id": session_id,
        "drawing": {
            "width_px": drawing_meta.width_px,
            "height_px": drawing_meta.height_px,
            "dpi": drawing_meta.dpi,
            "pixel_size_m": drawing_meta.pixel_size_m,
            "scale_text": ocr_result.scale_text,
        },
        "ocr": {
            "bh_labels": ocr_result.bh_labels,
            "road_names": ocr_result.road_names,
            "scale_text": ocr_result.scale_text,
        },
        "candidates": [
            {
                "rank": c.rank,
                "name": c.name,
                "address": c.formatted_address,
                "lat": c.center.lat if c.center else None,
                "lon": c.center.lon if c.center else None,
                "confidence": c.confidence_score,
                "source": c.source,
            }
            for c in candidates[:5]
        ],
    }


@app.get("/sessions/{session_id}/state")
async def get_session_state(session_id: str):
    """Return the current state of a session."""
    session = _get_session(session_id)
    result: Optional[PipelineResult] = session.get("result")
    return {
        "session_id": session_id,
        "has_site": session["confirmed_site"] is not None,
        "has_control_points": session["control_points"] is not None,
        "has_result": result is not None,
        "site_confidence": result.site_confidence.value if result else None,
        "n_boreholes": len(result.boreholes) if result else 0,
    }


@app.post("/sessions/{session_id}/site")
async def confirm_site(session_id: str, req: SiteConfirmRequest):
    """Operator confirms or manually sets the site location."""
    session = _get_session(session_id)
    confirmed = manual_site(
        lat=req.lat,
        lon=req.lon,
        radius_m=req.radius_m,
        name=req.confirmed_name or "Operator-confirmed site",
    )
    session["confirmed_site"] = confirmed

    # Fetch map tile for this confirmed site
    try:
        map_img, map_bbox = fetch_map_image(confirmed, provider="auto")
        session["map_img"] = map_img
        session["map_bbox"] = map_bbox
        bbox_dict = {
            "west": map_bbox.west, "south": map_bbox.south,
            "east": map_bbox.east, "north": map_bbox.north,
        }
    except Exception as exc:
        logger.warning("Map tile fetch failed: %s", exc)
        bbox_dict = None

    return {
        "status": "confirmed",
        "lat": req.lat,
        "lon": req.lon,
        "map_bbox": bbox_dict,
    }


@app.post("/sessions/{session_id}/cps")
async def submit_control_points(session_id: str, req: ControlPointsRequest):
    """
    Receive control points picked by the operator in the UI.
    Each point: {id, px_x, px_y, geo_lon, geo_lat}.
    """
    session = _get_session(session_id)
    session["control_points"] = req.points
    return {
        "status": "ok",
        "n_points": len(req.points),
    }


@app.post("/sessions/{session_id}/run")
async def run_pipeline(session_id: str, req: RunRequest):
    """
    Execute the transform + detection + georeferencing stages.
    Requires site and control points to be set.
    """
    session = _get_session(session_id)

    if not session.get("confirmed_site"):
        raise HTTPException(400, "No site confirmed; call /site first")
    if not session.get("control_points"):
        raise HTTPException(400, "No control points; call /cps first")

    t_type = None
    if req.transform_type:
        t_type = TransformType(req.transform_type)

    site: CandidateSite = session["confirmed_site"]

    result = run(
        source_path=session["drawing_path"],
        project=session["project"],
        control_points_data=session["control_points"],
        manual_lat=site.center.lat if site.center else None,
        manual_lon=site.center.lon if site.center else None,
        borehole_pixels=req.borehole_pixels,
        transform_type=t_type,
    )
    session["result"] = result

    return {
        "status": "done",
        "site_confidence": result.site_confidence.value,
        "site_confidence_score": result.site_confidence_score,
        "rmse_m": result.transform.rmse_m if result.transform else None,
        "n_boreholes": len(result.boreholes),
        "human_review_required": result.human_review_required,
        "qa_summary": result.qa_summary,
        "boreholes": [
            {
                "bh_id": bh.bh_id,
                "lon": bh.lon,
                "lat": bh.lat,
                "depth_m": bh.depth_m,
                "confidence": bh.point_confidence.value,
                "confidence_score": bh.point_confidence_score,
                "interpolated": bh.interpolated,
                "flags": bh.qa_flags,
            }
            for bh in result.boreholes
        ],
    }


@app.get("/sessions/{session_id}/result/geojson")
async def get_geojson(session_id: str):
    """Return the final GeoJSON FeatureCollection."""
    session = _get_session(session_id)
    result = session.get("result")
    if not result:
        raise HTTPException(400, "No result yet; call /run first")
    return JSONResponse(content=result.to_geojson())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_session(session_id: str) -> dict:
    if session_id not in _SESSIONS:
        raise HTTPException(404, f"Session {session_id!r} not found")
    return _SESSIONS[session_id]


# ---------------------------------------------------------------------------
# Development server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
