"""
ui/server.py (v4 — three-phase workflow: Find → Fit → Lock)
"""
from __future__ import annotations
import asyncio, json, shutil, tempfile, uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel

from core.config import settings
from pipeline import PipelineConfig, PipelineRunner, PipelineState

_runners: dict[str, PipelineRunner] = {}
_upload_dir = Path(tempfile.mkdtemp(prefix="bh_"))

app = FastAPI(title="Borehole Georeferencer v4", version="4.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

from ui.drawing_server import router as drawing_router
app.include_router(drawing_router)


# ── Models ──────────────────────────────────────────────────────────────────

class NewProjectReq(BaseModel):
    city_hint:          Optional[str]  = None
    drawing_no:         Optional[str]  = None
    map_zoom:           int            = 18
    use_vision:         bool           = True
    use_ollama:         bool           = True

class SiteReq(BaseModel):
    site_index:  Optional[int]   = None
    manual_lon:  Optional[float] = None
    manual_lat:  Optional[float] = None
    site_name:   Optional[str]   = None

class OverlayStateReq(BaseModel):
    """Drag-to-fit overlay state sent from the browser."""
    center_lon:  float           # where drawing centre sits on map
    center_lat:  float
    scale_mpp:   float           # metres per drawing pixel (user-adjusted)
    rotation_deg: float          # drawing rotation (user-adjusted)

class GCPReq(BaseModel):
    image_x: float; image_y: float
    lon: float;     lat: float

class LockReq(BaseModel):
    """Confirm current overlay state and convert to GCPs."""
    overlay: OverlayStateReq


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {"status": "ok", "active_projects": len(_runners)}


@app.post("/api/projects/new")
async def new_project(req: NewProjectReq):
    pid = str(uuid.uuid4())[:8]
    config = PipelineConfig(
        input_path=Path("__placeholder__"),
        output_dir=Path("./data/outputs") / pid,
        city_hint=req.city_hint,
        drawing_no=req.drawing_no,
        map_zoom=req.map_zoom,
        use_vision_locator=req.use_vision,
        use_vision_bh_verify=req.use_vision,
    )
    runner = PipelineRunner(config)
    runner.result.project = runner.result.project.model_copy(
        update={"project_id": pid}
    )
    _runners[pid] = runner
    return {"project_id": pid}


@app.post("/api/projects/{pid}/upload")
async def upload(pid: str, file: UploadFile = File(...)):
    """Phase 1 entry: upload drawing, run OCR + Ollama + Vision."""
    runner = _get(pid)
    suffix   = Path(file.filename or "draw.jpg").suffix.lower()
    savepath = _upload_dir / f"{pid}{suffix}"
    with open(savepath, "wb") as f:
        shutil.copyfileobj(file.file, f)
    runner.config = PipelineConfig(
        **{**runner.config.__dict__, "input_path": savepath}
    )
    try:
        runner.run_stage_1_ingest()
        runner.run_stage_2_ocr()   # includes Vision + Ollama
    except Exception as e:
        raise HTTPException(500, str(e))

    # Run site search immediately so Phase 1 returns candidates
    try:
        runner.run_stage_3_site_search()
    except Exception as e:
        logger.warning(f"Site search failed: {e}")

    hint    = getattr(runner, "_vision_hint", None)
    ollama  = getattr(runner, "_ollama_hint", None)
    tr      = runner.result.text_result
    sr      = runner.result.site_search

    return {
        "project_id":   pid,
        "image_size":   [runner.result.source_image.width_px,
                         runner.result.source_image.height_px],
        "bh_labels":    tr.bh_labels if tr else [],
        "scale_ratio":  runner.result.scale_result.scale_ratio
                        if runner.result.scale_result else None,
        "north_angle":  runner.result.project.north_angle_deg,
        "site_search": {
            "auto_selected": sr.selected_index if sr else None,
            "candidates": [
                {"rank": c.rank, "name": c.name, "address": c.address,
                 "lon": c.center.lon, "lat": c.center.lat, "score": round(c.search_score,3)}
                for c in (sr.candidates if sr else [])
            ],
        },
        "ollama": _hint_dict(ollama),
        "vision": _hint_dict(hint),
    }


@app.post("/api/projects/{pid}/select-site")
async def select_site(pid: str, req: SiteReq):
    """Phase 1 end: confirm site, fetch map tile."""
    runner = _get(pid)
    if req.manual_lon is not None and req.manual_lat is not None:
        runner.set_manual_site(req.manual_lon, req.manual_lat, req.site_name)
    elif req.site_index is not None:
        runner.set_selected_site(req.site_index)
    else:
        raise HTTPException(400, "Provide site_index or manual_lon/lat.")

    try:
        runner.run_stage_4_map_retrieval()
    except Exception as e:
        raise HTTPException(500, f"Map retrieval: {e}")

    # Also run coarse align to seed initial overlay params
    try:
        runner.run_stage_5_alignment()
    except Exception as e:
        logger.warning(f"Alignment (non-fatal): {e}")

    tile    = runner.result.map_tile
    project = runner.result.project
    site    = runner.result.site_search.selected

    # Compute initial overlay state for Phase 2
    initial_overlay = _compute_initial_overlay(runner)

    return {
        "site":    {"lon": site.center.lon, "lat": site.center.lat, "name": site.name},
        "tile":    {"zoom": tile.zoom, "mpp": tile.meters_per_pixel,
                    "bbox": {"west":  tile.geo_bbox.west,  "south": tile.geo_bbox.south,
                             "east":  tile.geo_bbox.east,  "north": tile.geo_bbox.north}},
        "overlay": initial_overlay,
        "coarse_score": round(runner._coarse_score, 3),
        "next_action": runner.next_action,
    }


@app.get("/api/projects/{pid}/boundary")
async def get_boundary(pid: str):
    """Return site boundary polygon and BH relative positions."""
    runner = _get(pid)
    if not runner._image_bgr is not None:
        raise HTTPException(400, "Image not loaded.")

    from modules.site_boundary import detect_site_boundary, compute_bh_relative_positions
    try:
        content_bbox = getattr(runner, "_content_bbox", None)
        boundary = detect_site_boundary(
            runner._image_bgr,
            runner.result.scale_result,
            content_bbox,
        )
    except Exception as e:
        logger.warning(f"Boundary detection failed: {e}")
        boundary = None

    bh_rel = []
    if boundary and runner.result.boreholes_pixel:
        bh_rel = compute_bh_relative_positions(
            runner.result.boreholes_pixel, boundary
        )

    return {
        "boundary":   boundary.as_dict() if boundary else None,
        "bh_relative": bh_rel,
    }


@app.post("/api/projects/{pid}/overlay-preview")
async def overlay_preview(pid: str, req: OverlayStateReq):
    """
    Phase 2: user drags overlay — return projected BH positions for preview.
    Does NOT modify pipeline state. Just projects pixel coords using
    the current drag-state transform.
    """
    runner = _get(pid)
    if not runner.result.boreholes_pixel:
        # Run BH extraction if not done yet
        try:
            runner.run_stage_6_boreholes()
        except Exception:
            pass

    bh_preview = _project_with_overlay(runner, req)
    return {"boreholes_preview": bh_preview}


@app.post("/api/projects/{pid}/lock")
async def lock_overlay(pid: str, req: LockReq):
    """
    Phase 2 → Phase 3: user clicks LOCK.
    Converts overlay drag state to 4 corner GCPs, solves transform,
    runs BH detection, transforms coordinates, runs QA.
    """
    runner = _get(pid)

    # Convert overlay state → 4 corner GCPs
    gcps = _overlay_to_gcps(runner, req.overlay)
    for g in gcps:
        # Reset then re-add all at once
        pass

    # Clear existing GCPs and add new ones from overlay
    runner.result = runner.result.model_copy(update={"control_points": []})
    for g in gcps:
        runner.result.control_points.append(g)

    # Solve transform
    from modules.transform import solve_transform
    from core.models import AlignmentMethod, TransformType
    active = [g for g in runner.result.control_points if g.enabled]
    if len(active) >= 3:
        transform = solve_transform(
            active,
            preferred_type=TransformType.AFFINE,
            alignment_method=AlignmentMethod.MANUAL_GCP,
        )
        runner.result = runner.result.model_copy(update={"transform": transform})

    # Run remaining stages
    try:
        runner.run_stage_6_boreholes()
        runner.run_stage_7_transform()
        runner.run_stage_8_qa()
    except Exception as e:
        raise HTTPException(500, str(e))

    return {
        "overall_confidence": runner.result.overall_confidence.value,
        "rmse_m": runner.result.transform.rmse_meters if runner.result.transform else None,
        "transform": _tx_dict(runner),
        "boreholes": _bh_list(runner),
        "warnings":  runner.result.warnings,
    }


@app.post("/api/projects/{pid}/gcp")
async def add_gcp(pid: str, req: GCPReq):
    runner = _get(pid)
    runner.add_gcp(req.image_x, req.image_y, req.lon, req.lat)
    return {"transform": _tx_dict(runner), "gcps": _gcps(runner), "next_action": runner.next_action}


@app.delete("/api/projects/{pid}/gcp/{cp_id}")
async def del_gcp(pid: str, cp_id: str):
    runner = _get(pid)
    runner.remove_gcp(cp_id)
    return {"transform": _tx_dict(runner), "gcps": _gcps(runner)}


@app.get("/api/projects/{pid}/export/geojson")
async def export_geojson(pid: str):
    runner = _get(pid)
    if not runner.result.boreholes_geo:
        raise HTTPException(404, "No coordinates computed yet.")
    paths = runner.export()
    p = paths.get("geojson")
    if not p or not p.exists():
        raise HTTPException(500, "Export failed.")
    return FileResponse(str(p), media_type="application/geo+json", filename=p.name)


@app.get("/api/projects/{pid}/status")
async def status(pid: str):
    return _get(pid).status()


@app.websocket("/ws/{pid}")
async def ws(ws: WebSocket, pid: str):
    await ws.accept()
    try:
        while True:
            r = _runners.get(pid)
            if r:
                await ws.send_json(r.status())
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        pass


# ── Static ──────────────────────────────────────────────────────────────────
STATIC = Path(__file__).parent / "static"
if STATIC.exists():
    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get(pid: str) -> PipelineRunner:
    r = _runners.get(pid)
    if not r:
        raise HTTPException(404, f"Project '{pid}' not found.")
    return r


def _hint_dict(hint) -> Optional[dict]:
    if hint is None:
        return None
    return {
        "confidence":   hint.confidence,
        "city":         hint.city,
        "district":     hint.district,
        "address":      hint.address,
        "drawing_no":   hint.drawing_no,
        "scale_ratio":  hint.scale_ratio,
        "best_query":   hint.best_query,
        "notes":        hint.notes,
    }


def _compute_initial_overlay(runner: PipelineRunner) -> dict:
    """
    Compute initial overlay parameters for Phase 2 (drag-to-fit).
    Uses coarse align result if available, else scale+north estimate.
    """
    tile    = runner.result.map_tile
    project = runner.result.project
    scale   = runner.result.scale_result

    # Centre = selected site centre
    site = runner.result.site_search.selected
    center_lon = site.center.lon if site else (tile.geo_bbox.west + tile.geo_bbox.east) / 2
    center_lat = site.center.lat if site else (tile.geo_bbox.south + tile.geo_bbox.north) / 2

    # Scale: use known scale bar, else tile mpp as fallback
    mpp = (scale.meters_per_pixel if scale and scale.meters_per_pixel
           else tile.meters_per_pixel)

    rotation = project.north_angle_deg or 0.0

    return {
        "center_lon":   center_lon,
        "center_lat":   center_lat,
        "scale_mpp":    round(mpp, 6),
        "rotation_deg": round(rotation, 2),
    }


def _overlay_to_gcps(runner: PipelineRunner, ov: OverlayStateReq) -> list:
    """
    Convert overlay drag state to 4 corner ControlPoints.

    The overlay state defines:
      - drawing centre → (center_lon, center_lat)
      - scale in m/px
      - rotation in degrees

    We project the 4 drawing corners through this transform to get GCPs.
    """
    import math
    from core.models import ControlPoint, GeoPoint, PixelPoint

    img = runner._image_bgr
    if img is None:
        return []
    dh, dw = img.shape[:2]

    METRES_PER_DEG_LAT = 111_320.0
    mpdl = METRES_PER_DEG_LAT * math.cos(math.radians(ov.center_lat))

    theta  = math.radians(-ov.rotation_deg)
    cos_t  = math.cos(theta)
    sin_t  = math.sin(theta)

    corners = [(0, 0), (dw, 0), (dw, dh), (0, dh)]
    gcps    = []
    for ix, iy in corners:
        # Offset from drawing centre
        dx_px = ix - dw / 2
        dy_px = iy - dh / 2
        # Rotate
        rx = cos_t * dx_px - sin_t * dy_px
        ry = sin_t * dx_px + cos_t * dy_px
        # Scale to metres, convert to geo offset
        d_lon = rx * ov.scale_mpp / mpdl
        d_lat = -ry * ov.scale_mpp / METRES_PER_DEG_LAT   # negate: image y is down
        gcps.append(ControlPoint(
            image_pt=PixelPoint(x=float(ix), y=float(iy)),
            geo_pt=GeoPoint(lon=ov.center_lon + d_lon,
                            lat=ov.center_lat + d_lat),
            source="overlay_lock",
        ))
    return gcps


def _project_with_overlay(runner: PipelineRunner, ov: OverlayStateReq) -> list:
    """Project BH pixels through current overlay state for live preview."""
    import math
    from core.models import GeoPoint

    img = runner._image_bgr
    if img is None:
        return []
    dh, dw = img.shape[:2]

    METRES_PER_DEG_LAT = 111_320.0
    mpdl = METRES_PER_DEG_LAT * math.cos(math.radians(ov.center_lat))
    theta = math.radians(-ov.rotation_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    result = []
    for bh in runner.result.boreholes_pixel:
        dx = bh.pixel_pt.x - dw / 2
        dy = bh.pixel_pt.y - dh / 2
        rx = cos_t * dx - sin_t * dy
        ry = sin_t * dx + cos_t * dy
        lon = ov.center_lon + rx * ov.scale_mpp / mpdl
        lat = ov.center_lat - ry * ov.scale_mpp / METRES_PER_DEG_LAT
        result.append({
            "bh_id":   bh.bh_id,
            "lon":     round(lon, 8),
            "lat":     round(lat, 8),
            "depth_m": bh.depth_m,
        })
    return result


def _tx_dict(runner) -> Optional[dict]:
    t = runner.result.transform
    if not t:
        return None
    return {"type": t.transform_type.value, "rmse_m": round(t.rmse_meters, 3),
            "confidence": t.confidence.value, "rotation": round(t.rotation_deg, 2),
            "scale_mpp": round(t.scale_m_per_px, 5), "warnings": t.warnings}


def _gcps(runner) -> list:
    return [{"cp_id": g.cp_id, "image_x": g.image_pt.x, "image_y": g.image_pt.y,
             "lon": g.geo_pt.lon, "lat": g.geo_pt.lat,
             "source": g.source, "residual_m": g.residual_m, "enabled": g.enabled}
            for g in runner.result.control_points]


def _bh_list(runner) -> list:
    return [{"bh_id": b.bh_id, "lon": b.lon, "lat": b.lat,
             "depth_m": b.depth_m, "confidence": b.point_confidence.value,
             "qa_flags": b.qa_flags}
            for b in runner.result.boreholes_geo]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=settings.frontend_port)
