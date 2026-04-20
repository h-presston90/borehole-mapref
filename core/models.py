"""
core/models.py
--------------
All Pydantic data models for the borehole georeferencing pipeline.
Each pipeline stage consumes and produces typed objects.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ConfidenceLevel(str, Enum):
    HIGH   = "HIGH"
    MEDIUM = "MEDIUM"
    LOW    = "LOW"
    FAILED = "FAILED"


class TransformType(str, Enum):
    SIMILARITY  = "similarity"   # 4 DOF: rotation + uniform scale + translation
    AFFINE      = "affine"       # 6 DOF: + shear / non-uniform scale
    HOMOGRAPHY  = "homography"   # 8 DOF: full projective
    PIECEWISE   = "piecewise"    # local affine patches
    TPS         = "tps"          # thin-plate spline


class AlignmentMethod(str, Enum):
    MANUAL_GCP      = "manual_gcp"
    OCR_GEOCODING   = "ocr_geocoding"
    FOOTPRINT_MATCH = "footprint_match"
    FEATURE_CV      = "feature_cv"
    SCALE_NORTH     = "scale_north"
    HYBRID          = "hybrid"


class BoreholeSource(str, Enum):
    CV_SYMBOL  = "cv_symbol"
    OCR_LABEL  = "ocr_label"
    MANUAL     = "manual"
    EXTERNAL   = "external"


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------

class PixelPoint(BaseModel):
    x: float = Field(..., description="Column pixels from left")
    y: float = Field(..., description="Row pixels from top")


class GeoPoint(BaseModel):
    lon: float = Field(..., ge=-180, le=180)
    lat: float = Field(..., ge=-90,  le=90)


class BoundingBox(BaseModel):
    x_min: float; y_min: float
    x_max: float; y_max: float

    @property
    def center(self) -> PixelPoint:
        return PixelPoint(x=(self.x_min+self.x_max)/2,
                          y=(self.y_min+self.y_max)/2)

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


class GeoBoundingBox(BaseModel):
    west: float; south: float
    east: float; north: float

    @property
    def center(self) -> GeoPoint:
        return GeoPoint(lon=(self.west+self.east)/2,
                        lat=(self.south+self.north)/2)


# ---------------------------------------------------------------------------
# Project / drawing metadata
# ---------------------------------------------------------------------------

class ProjectMetadata(BaseModel):
    project_id:      str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    project_name:    Optional[str]   = None
    client_name:     Optional[str]   = None
    drawing_date:    Optional[str]   = None
    drawing_no:      Optional[str]   = None    # e.g. JG-040904
    scale_ratio:     Optional[float] = None    # e.g. 180 → 1:180
    north_angle_deg: Optional[float] = None    # CCW from image-up
    address_hint:    Optional[str]   = None
    city_hint:       Optional[str]   = None    # e.g. "台北市"
    created_at:      datetime = Field(default_factory=datetime.utcnow)


class SourceImageMetadata(BaseModel):
    file_path:    Path
    width_px:     int
    height_px:    int
    dpi:          Optional[float] = None
    color_mode:   str = "RGB"
    file_format:  str = "JPEG"
    page_number:  int = 0
    preprocessed: bool = False

    class Config:
        arbitrary_types_allowed = True


# ---------------------------------------------------------------------------
# OCR results
# ---------------------------------------------------------------------------

class TextRegion(BaseModel):
    text:       str
    bbox:       BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)


class DrawingTextResult(BaseModel):
    regions:      list[TextRegion] = []
    road_names:   list[str]        = []
    bh_labels:    list[str]        = []   # ["BH-1", "BH-2", ...]
    scale_text:   Optional[str]    = None
    project_text: list[str]        = []
    address_candidates: list[str]  = []   # geocodeable strings found


class ScaleBarResult(BaseModel):
    pixel_length:     Optional[float] = None
    real_length_m:    Optional[float] = None
    meters_per_pixel: Optional[float] = None
    scale_ratio:      Optional[float] = None
    confidence:       float = 0.0
    method:           str   = "unknown"  # scale_bar | scale_text | manual


# ---------------------------------------------------------------------------
# Site search
# ---------------------------------------------------------------------------

class CandidateSite(BaseModel):
    rank:         int
    name:         Optional[str]            = None
    address:      Optional[str]            = None
    center:       GeoPoint
    bbox:         Optional[GeoBoundingBox] = None
    source:       str   = "geocoding"
    search_score: float = 0.0
    notes:        Optional[str] = None


class SiteSearchResult(BaseModel):
    query_text:     str
    candidates:     list[CandidateSite] = []
    selected_index: Optional[int]       = None

    @property
    def selected(self) -> Optional[CandidateSite]:
        if self.selected_index is not None and self.candidates:
            return self.candidates[self.selected_index]
        return None


# ---------------------------------------------------------------------------
# Map tiles
# ---------------------------------------------------------------------------

class MapTileResult(BaseModel):
    image_path:       Path
    geo_bbox:         GeoBoundingBox
    zoom:             int
    provider:         str   = "google_static"
    width_px:         int
    height_px:        int
    meters_per_pixel: float

    class Config:
        arbitrary_types_allowed = True


# ---------------------------------------------------------------------------
# Ground control points & transform
# ---------------------------------------------------------------------------

class ControlPoint(BaseModel):
    cp_id:      str = Field(default_factory=lambda: str(uuid.uuid4())[:6])
    image_pt:   PixelPoint
    geo_pt:     GeoPoint
    source:     str   = "manual"
    residual_m: Optional[float] = None
    enabled:    bool  = True


class TransformResult(BaseModel):
    transform_type:     TransformType
    alignment_method:   AlignmentMethod
    # Row-major flat list: 6 values for similarity/affine, 9 for homography
    matrix:             list[float]
    num_control_points: int
    rmse_pixels:        float
    rmse_meters:        float
    scale_m_per_px:     float
    rotation_deg:       float
    confidence:         ConfidenceLevel
    warnings:           list[str] = []


# ---------------------------------------------------------------------------
# Boreholes
# ---------------------------------------------------------------------------

class BoreholePixel(BaseModel):
    bh_id:       str
    pixel_pt:    PixelPoint
    bbox:        Optional[BoundingBox] = None
    source:      BoreholeSource = BoreholeSource.CV_SYMBOL
    label_text:  Optional[str]  = None
    depth_m:     Optional[float]= None
    symbol_conf: float          = 1.0


class BoreholeGeo(BaseModel):
    bh_id:            str
    lon:              float
    lat:              float
    depth_m:          Optional[float]  = None
    pixel_pt:         PixelPoint
    transform_type:   TransformType
    point_confidence: ConfidenceLevel  = ConfidenceLevel.MEDIUM
    point_residual_m: Optional[float]  = None
    qa_flags:         list[str]        = []
    notes:            Optional[str]    = None


# ---------------------------------------------------------------------------
# Top-level pipeline result
# ---------------------------------------------------------------------------

class PipelineResult(BaseModel):
    project:            ProjectMetadata
    source_image:       Optional[SourceImageMetadata]  = None
    text_result:        Optional[DrawingTextResult]  = None
    scale_result:       Optional[ScaleBarResult]     = None
    site_search:        Optional[SiteSearchResult]   = None
    map_tile:           Optional[MapTileResult]      = None
    control_points:     list[ControlPoint]           = []
    transform:          Optional[TransformResult]    = None
    boreholes_pixel:    list[BoreholePixel]          = []
    boreholes_geo:      list[BoreholeGeo]            = []
    overall_confidence: ConfidenceLevel              = ConfidenceLevel.LOW
    warnings:           list[str]                    = []
    errors:             list[str]                    = []
    processing_time_s:  Optional[float]              = None
    created_at:         datetime = Field(default_factory=datetime.utcnow)

    def summary(self) -> dict[str, Any]:
        return {
            "project_id": self.project.project_id,
            "drawing":    str(self.source_image.file_path.name),
            "boreholes":  len(self.boreholes_geo),
            "confidence": self.overall_confidence,
            "transform":  self.transform.transform_type if self.transform else None,
            "rmse_m":     self.transform.rmse_meters    if self.transform else None,
            "warnings":   self.warnings,
        }

    class Config:
        arbitrary_types_allowed = True
