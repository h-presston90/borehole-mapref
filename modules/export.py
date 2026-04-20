"""
modules/export.py
-----------------
Stage 7: Export georeferenced borehole data in standard formats.

Output formats:
  - GeoJSON      : standard; works in QGIS, Mapbox, Leaflet, etc.
  - CSV          : simple tabular; lon, lat, bh_id, depth_m, confidence
  - Shapefile    : via geopandas; for ArcGIS / QGIS workflows
  - GeoPackage   : modern alternative to shapefile
  - JSON report  : full PipelineResult serialized (for archiving / re-run)

Each output file is accompanied by a QA metadata sidecar (JSON).
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

from core.models import BoreholeGeo, PipelineResult


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_all(
    result: PipelineResult,
    output_dir: str | Path,
    base_name: Optional[str] = None,
) -> dict[str, Path]:
    """
    Export to all supported formats.

    Returns dict mapping format name → output Path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_name or result.project.project_id
    paths: dict[str, Path] = {}

    paths["geojson"]  = export_geojson( result, out_dir / f"{base}_boreholes.geojson")
    paths["csv"]      = export_csv(     result, out_dir / f"{base}_boreholes.csv")
    paths["report"]   = export_json_report(result, out_dir / f"{base}_pipeline_report.json")

    try:
        paths["shapefile"] = export_shapefile(result, out_dir / f"{base}_boreholes.shp")
    except ImportError:
        logger.warning("geopandas not installed; skipping shapefile export.")

    logger.info(f"Exported {len(paths)} files to {out_dir}")
    return paths


def export_geojson(
    result: PipelineResult,
    output_path: str | Path,
) -> Path:
    """
    Export boreholes as GeoJSON FeatureCollection.

    Each borehole becomes a Point Feature with full properties.
    CRS: EPSG:4326 (WGS84).
    """
    features = []
    for bh in result.boreholes_geo:
        properties = {
            "bh_id":            bh.bh_id,
            "depth_m":          bh.depth_m,
            "confidence":       bh.point_confidence.value,
            "point_residual_m": bh.point_residual_m,
            "qa_flags":         bh.qa_flags,
            "transform_type":   bh.transform_type.value,
            "source_drawing":   str(result.source_image.file_path.name),
            "project_id":       result.project.project_id,
            "drawing_no":       result.project.drawing_no,
            "notes":            bh.notes,
        }
        # Remove None values for cleaner GeoJSON
        properties = {k: v for k, v in properties.items() if v is not None}

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [bh.lon, bh.lat],
            },
            "properties": properties,
        })

    geojson = {
        "type":     "FeatureCollection",
        "name":     f"Boreholes_{result.project.project_id}",
        "crs": {
            "type": "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
        },
        "metadata": {
            "generated_at":     datetime.utcnow().isoformat(),
            "overall_confidence": result.overall_confidence.value,
            "transform_type":   (result.transform.transform_type.value
                                 if result.transform else None),
            "rmse_meters":      (result.transform.rmse_meters
                                 if result.transform else None),
            "num_gcps":         (result.transform.num_control_points
                                 if result.transform else 0),
            "warnings":         result.warnings,
        },
        "features": features,
    }

    path = Path(output_path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(geojson, f, ensure_ascii=False, indent=2)

    logger.info(f"GeoJSON exported: {path} ({len(features)} features)")
    return path


def export_csv(
    result: PipelineResult,
    output_path: str | Path,
) -> Path:
    """
    Export boreholes as CSV with key columns.

    Columns:
      bh_id, longitude, latitude, depth_m, confidence,
      point_residual_m, transform_type, drawing_no, qa_flags
    """
    path = Path(output_path)
    fieldnames = [
        "bh_id", "longitude", "latitude", "depth_m",
        "confidence", "point_residual_m", "transform_type",
        "drawing_no", "project_id", "qa_flags",
    ]

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for bh in result.boreholes_geo:
            writer.writerow({
                "bh_id":            bh.bh_id,
                "longitude":        f"{bh.lon:.8f}",
                "latitude":         f"{bh.lat:.8f}",
                "depth_m":          bh.depth_m or "",
                "confidence":       bh.point_confidence.value,
                "point_residual_m": f"{bh.point_residual_m:.3f}" if bh.point_residual_m else "",
                "transform_type":   bh.transform_type.value,
                "drawing_no":       result.project.drawing_no or "",
                "project_id":       result.project.project_id,
                "qa_flags":         " | ".join(bh.qa_flags),
            })

    logger.info(f"CSV exported: {path}")
    return path


def export_shapefile(
    result: PipelineResult,
    output_path: str | Path,
) -> Path:
    """
    Export boreholes as ESRI Shapefile via geopandas.
    Requires: pip install geopandas pyogrio (or fiona)
    """
    import geopandas as gpd
    from shapely.geometry import Point

    records = []
    for bh in result.boreholes_geo:
        records.append({
            "bh_id":     bh.bh_id,
            "depth_m":   bh.depth_m,
            "confidence":bh.point_confidence.value,
            "rmse_m":    bh.point_residual_m,
            "draw_no":   result.project.drawing_no or "",
            "proj_id":   result.project.project_id,
            "geometry":  Point(bh.lon, bh.lat),
        })

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    path = Path(output_path)
    gdf.to_file(str(path))
    logger.info(f"Shapefile exported: {path}")
    return path


def export_json_report(
    result: PipelineResult,
    output_path: str | Path,
) -> Path:
    """
    Serialize the full PipelineResult to JSON for archiving / re-processing.

    This includes all intermediate data (OCR text, GCPs, transform matrix, etc.)
    so the result can be reproduced or resumed without re-running the pipeline.
    """
    path = Path(output_path)
    data = result.model_dump(mode="json")

    # Convert Path objects to strings for JSON serialization
    def _stringify_paths(obj):
        if isinstance(obj, dict):
            return {k: _stringify_paths(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_stringify_paths(v) for v in obj]
        if isinstance(obj, Path):
            return str(obj)
        return obj

    data = _stringify_paths(data)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    logger.info(f"JSON report exported: {path}")
    return path


def load_pipeline_result(json_path: str | Path) -> PipelineResult:
    """Deserialize a previously-exported PipelineResult JSON."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    return PipelineResult.model_validate(data)
