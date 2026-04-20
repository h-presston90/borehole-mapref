"""
api/overpass.py
---------------
OpenStreetMap Overpass API client for building footprint and road data.

Purpose in pipeline:
  - Retrieve building footprints near the candidate site
  - Retrieve road/intersection geometry
  - Use these as additional GCP sources for drawing-to-map alignment

Why OSM matters:
  - Building outlines in the drawing can be matched to OSM footprints
  - Road intersections visible in the drawing can be precisely geocoded
  - OSM data is free and globally available
  - Complements Google Maps API (which gives imagery but not raw geometry)

Overpass API:
  - Query language: Overpass QL
  - Public endpoint: https://overpass-api.de/api/interpreter
  - Rate limit: polite usage (< 10 queries/min); cache aggressively
  - Returns GeoJSON or JSON

Limitations:
  - OSM building data quality varies by region
  - Taiwan (especially Taipei) has good OSM coverage
  - Buildings may not match drawing's construction era
  - Drawing footprints may show proposed / under-construction buildings
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import httpx
from loguru import logger

from core.models import GeoBoundingBox, GeoPoint
from core.config import settings


OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_CACHE_DIR = Path("./data/tile_cache/overpass")
RATE_LIMIT_DELAY = 2.0   # seconds between requests


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_buildings(
    bbox: GeoBoundingBox,
    timeout: int = 30,
) -> list[dict]:
    """
    Fetch building footprints from OSM for a geographic bounding box.

    Returns list of building dicts, each with:
      {
        "osm_id":    int,
        "type":      "way" | "relation",
        "tags":      dict,          # name, addr:*, building type, etc.
        "geometry":  list of {lat, lon},   # polygon vertices
        "centroid":  {"lat": float, "lon": float},
      }

    Typical query time: 2–5 seconds for a city block.
    """
    query = _build_building_query(bbox, timeout)
    raw = _overpass_query(query)
    if not raw:
        return []
    return _parse_elements(raw, geom_type="building")


def fetch_roads(
    bbox: GeoBoundingBox,
    road_types: Optional[list[str]] = None,
    timeout: int = 30,
) -> list[dict]:
    """
    Fetch road centrelines from OSM.

    Parameters
    ----------
    bbox       : geographic bounding box
    road_types : OSM highway values to include
                 (default: primary, secondary, tertiary, residential)

    Returns list of road dicts:
      {
        "osm_id":   int,
        "name":     str | None,
        "name_zh":  str | None,   # Chinese name if available
        "highway":  str,          # OSM highway tag value
        "geometry": list of {lat, lon},
      }
    """
    types = road_types or [
        "primary", "secondary", "tertiary",
        "residential", "unclassified",
    ]
    query = _build_road_query(bbox, types, timeout)
    raw = _overpass_query(query)
    if not raw:
        return []
    return _parse_elements(raw, geom_type="road")


def fetch_road_intersections(
    bbox: GeoBoundingBox,
    road_name_a: Optional[str] = None,
    road_name_b: Optional[str] = None,
) -> list[GeoPoint]:
    """
    Find road intersections within the bounding box.

    If road names are provided, filters to intersections between those roads.
    This is useful for creating GCPs: a named intersection visible in the
    drawing can be precisely located in OSM.

    Returns list of GeoPoint (lon, lat) for each intersection.
    """
    roads = fetch_roads(bbox)
    if not roads:
        return []

    # Build node → road membership
    node_roads: dict[str, list[str]] = {}
    for road in roads:
        name = road.get("name") or road.get("name_zh") or road.get("osm_id", "")
        for pt in road["geometry"]:
            key = f"{pt['lat']:.7f},{pt['lon']:.7f}"
            node_roads.setdefault(key, []).append(str(name))

    intersections = []
    for coord_key, road_ids in node_roads.items():
        unique_roads = list(set(road_ids))
        if len(unique_roads) < 2:
            continue

        # Filter by name if requested
        if road_name_a and road_name_b:
            has_a = any(road_name_a in r for r in unique_roads)
            has_b = any(road_name_b in r for r in unique_roads)
            if not (has_a and has_b):
                continue

        lat, lon = map(float, coord_key.split(","))
        intersections.append(GeoPoint(lat=lat, lon=lon))

    logger.info(f"Found {len(intersections)} road intersections in bbox.")
    return intersections


def buildings_to_gcps(
    drawing_footprints: list[dict],
    osm_buildings: list[dict],
    max_matches: int = 4,
) -> list[dict]:
    """
    Match drawing building outlines to OSM footprints to generate GCPs.

    This is a high-level interface; the actual geometric matching
    is handled in modules/alignment.py via footprint_match strategy.

    Parameters
    ----------
    drawing_footprints : list of dicts with pixel polygon vertices
                         [{"vertices": [(x,y), ...], "label": str}]
    osm_buildings      : from fetch_buildings()

    Returns list of GCP dicts ready for ControlPoint construction:
      [{"image_x": float, "image_y": float, "lon": float, "lat": float,
        "source": "footprint_match", "match_score": float}]

    NOTE: Full implementation requires solving a 2D shape matching problem.
    This function provides the framework; the matching algorithm should be
    implemented based on project-specific needs (Hausdorff distance,
    ICP, or Procrustes analysis on building corner sets).
    """
    gcps = []
    if not drawing_footprints or not osm_buildings:
        logger.warning("No drawing footprints or OSM buildings for GCP generation.")
        return gcps

    logger.info(
        f"Footprint matching: {len(drawing_footprints)} drawing outlines "
        f"vs {len(osm_buildings)} OSM buildings — "
        f"[placeholder: implement shape matching]"
    )

    # PLACEHOLDER: In a full implementation, this would:
    # 1. Normalize both sets of polygons (translate to centroid, scale to unit size)
    # 2. Compute shape similarity (Procrustes / Hausdorff)
    # 3. Find best-matching pairs above a similarity threshold
    # 4. Use corner correspondences as GCPs

    return gcps


def search_named_place(
    name: str,
    bbox: Optional[GeoBoundingBox] = None,
) -> Optional[GeoPoint]:
    """
    Search for a named place (building, area, landmark) in OSM.

    Useful when the drawing contains a building name or landmark.
    Returns the centroid of the first match, or None.
    """
    bbox_filter = ""
    if bbox:
        bbox_filter = (
            f"({bbox.south},{bbox.west},{bbox.north},{bbox.east})"
        )

    query = f"""
    [out:json][timeout:15];
    (
      node["name"~"{name}",i]{bbox_filter};
      way["name"~"{name}",i]{bbox_filter};
      relation["name"~"{name}",i]{bbox_filter};
    );
    out center 5;
    """
    raw = _overpass_query(query)
    if not raw or not raw.get("elements"):
        return None

    el = raw["elements"][0]
    if "center" in el:
        return GeoPoint(lon=el["center"]["lon"], lat=el["center"]["lat"])
    if "lat" in el:
        return GeoPoint(lon=el["lon"], lat=el["lat"])
    return None


# ---------------------------------------------------------------------------
# Overpass query builder helpers
# ---------------------------------------------------------------------------

def _build_building_query(bbox: GeoBoundingBox, timeout: int) -> str:
    b = f"{bbox.south},{bbox.west},{bbox.north},{bbox.east}"
    return f"""
    [out:json][timeout:{timeout}];
    (
      way["building"]({b});
      relation["building"]({b});
    );
    out body geom;
    """


def _build_road_query(
    bbox: GeoBoundingBox,
    types: list[str],
    timeout: int,
) -> str:
    b = f"{bbox.south},{bbox.west},{bbox.north},{bbox.east}"
    type_filter = "|".join(types)
    return f"""
    [out:json][timeout:{timeout}];
    (
      way["highway"~"^({type_filter})$"]({b});
    );
    out body geom;
    """


# ---------------------------------------------------------------------------
# HTTP client with caching
# ---------------------------------------------------------------------------

def _overpass_query(query: str) -> Optional[dict]:
    """Execute an Overpass QL query with disk caching."""
    OVERPASS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.md5(query.encode()).hexdigest()
    cache_path = OVERPASS_CACHE_DIR / f"{cache_key}.json"

    if cache_path.exists():
        logger.debug(f"Overpass cache hit: {cache_key[:8]}")
        with open(cache_path) as f:
            return json.load(f)

    time.sleep(RATE_LIMIT_DELAY)   # respect rate limit

    try:
        resp = httpx.post(
            OVERPASS_URL,
            data={"data": query},
            headers={"User-Agent": settings.osm_user_agent},
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        with open(cache_path, "w") as f:
            json.dump(data, f)
        logger.debug(f"Overpass: {len(data.get('elements', []))} elements returned.")
        return data
    except Exception as e:
        logger.error(f"Overpass query failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Response parsers
# ---------------------------------------------------------------------------

def _parse_elements(raw: dict, geom_type: str) -> list[dict]:
    """Parse Overpass JSON response into clean dicts."""
    elements = raw.get("elements", [])
    results = []

    for el in elements:
        el_type = el.get("type")
        tags = el.get("tags", {})

        geometry = []
        if el_type == "way" and "geometry" in el:
            geometry = [{"lat": pt["lat"], "lon": pt["lon"]}
                        for pt in el["geometry"]]
        elif el_type == "relation":
            # Relations (multipolygon buildings) — use outer member
            for member in el.get("members", []):
                if member.get("role") == "outer" and "geometry" in member:
                    geometry = [{"lat": pt["lat"], "lon": pt["lon"]}
                                for pt in member["geometry"]]
                    break

        if not geometry:
            continue

        # Centroid
        lats = [p["lat"] for p in geometry]
        lons = [p["lon"] for p in geometry]
        centroid = {"lat": sum(lats)/len(lats), "lon": sum(lons)/len(lons)}

        record: dict = {
            "osm_id":   el.get("id"),
            "type":     el_type,
            "tags":     tags,
            "geometry": geometry,
            "centroid": centroid,
        }

        if geom_type == "road":
            record["name"]     = tags.get("name") or tags.get("name:en")
            record["name_zh"]  = tags.get("name:zh") or tags.get("name:zh-Hant")
            record["highway"]  = tags.get("highway", "unknown")

        results.append(record)

    return results
