"""
api/geocoding.py
----------------
Wrappers for external geocoding and Places APIs.

Supported providers:
  - Google Maps Geocoding API   → precise address → lat/lng
  - Google Maps Places API      → text search for site name / nearby features
  - Nominatim (OSM)             → free fallback (rate-limited)

Pipeline role:
  - Takes OCR-extracted road names, addresses, project names
  - Returns candidate GeoPoints ranked by relevance
  - These seed the map tile retrieval step

API cost considerations (Google):
  - Geocoding: ~$0.005 / request
  - Places Text Search: ~$0.017 / request
  - Mitigation: cache results; try cheapest endpoint first
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

import httpx
from loguru import logger

from core.models import CandidateSite, GeoPoint, GeoBoundingBox
from core.config import settings


# ---------------------------------------------------------------------------
# Google Geocoding API
# ---------------------------------------------------------------------------

GOOGLE_GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
GOOGLE_PLACES_URL  = "https://maps.googleapis.com/maps/api/place/textsearch/json"
NOMINATIM_URL      = "https://nominatim.openstreetmap.org/search"


def geocode_address(
    query: str,
    region: str = "tw",       # bias results to Taiwan
    language: str = "zh-TW",
) -> list[CandidateSite]:
    """
    Geocode a free-text address/query using Google Maps Geocoding API.

    Parameters
    ----------
    query    : address or road intersection text from OCR
    region   : ISO 3166-1 alpha-2 region code for result bias
    language : preferred language for returned address components

    Returns list of CandidateSite sorted by Google's confidence score.
    """
    if not settings.google_maps_api_key:
        logger.warning("No Google Maps API key; using Nominatim fallback.")
        return geocode_nominatim(query)

    params = {
        "address":  query,
        "region":   region,
        "language": language,
        "key":      settings.google_maps_api_key,
    }

    try:
        resp = httpx.get(GOOGLE_GEOCODE_URL, params=params, timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error(f"Google Geocoding API error: {e}")
        return []

    if data.get("status") not in ("OK", "ZERO_RESULTS"):
        logger.warning(f"Geocoding returned status: {data.get('status')}")

    candidates = []
    for rank, result in enumerate(data.get("results", [])):
        loc  = result["geometry"]["location"]
        vp   = result["geometry"].get("viewport", {})
        ne   = vp.get("northeast", {})
        sw   = vp.get("southwest", {})

        bbox = None
        if ne and sw:
            bbox = GeoBoundingBox(
                west=sw["lng"], south=sw["lat"],
                east=ne["lng"], north=ne["lat"],
            )

        candidates.append(CandidateSite(
            rank=rank,
            name=result.get("formatted_address"),
            address=result.get("formatted_address"),
            center=GeoPoint(lon=loc["lng"], lat=loc["lat"]),
            bbox=bbox,
            source="google_geocoding",
            search_score=1.0 / (rank + 1),
        ))

    logger.info(f"Geocoding '{query}' → {len(candidates)} candidates")
    return candidates


def places_text_search(
    query: str,
    location: Optional[GeoPoint] = None,
    radius_m: int = 2000,
    language: str = "zh-TW",
) -> list[CandidateSite]:
    """
    Use Google Places Text Search API to find a site by name or description.

    Useful when the drawing contains a project/building name rather than
    a precise street address.

    Parameters
    ----------
    query     : text to search, e.g. "台北市大安區建案工地"
    location  : optional center point to bias results
    radius_m  : search radius in metres (only effective with location)
    """
    if not settings.google_maps_api_key:
        logger.warning("No Google Maps API key; skipping Places search.")
        return []

    params: dict = {
        "query":    query,
        "language": language,
        "key":      settings.google_maps_api_key,
    }
    if location:
        params["location"] = f"{location.lat},{location.lon}"
        params["radius"]   = radius_m

    try:
        resp = httpx.get(GOOGLE_PLACES_URL, params=params, timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error(f"Places API error: {e}")
        return []

    candidates = []
    for rank, place in enumerate(data.get("results", [])[:settings.max_candidate_sites]):
        loc = place["geometry"]["location"]
        vp  = place["geometry"].get("viewport", {})
        ne  = vp.get("northeast", {})
        sw  = vp.get("southwest", {})

        bbox = GeoBoundingBox(
            west=sw.get("lng", loc["lng"]-0.001),
            south=sw.get("lat", loc["lat"]-0.001),
            east=ne.get("lng", loc["lng"]+0.001),
            north=ne.get("lat", loc["lat"]+0.001),
        ) if ne and sw else None

        candidates.append(CandidateSite(
            rank=rank,
            name=place.get("name"),
            address=place.get("formatted_address"),
            center=GeoPoint(lon=loc["lng"], lat=loc["lat"]),
            bbox=bbox,
            source="google_places",
            search_score=place.get("rating", 0) / 5.0,
        ))

    return candidates


def geocode_nominatim(
    query: str,
    country_codes: str = "tw",
) -> list[CandidateSite]:
    """
    Free fallback: Nominatim (OpenStreetMap).

    Rate limit: max 1 request/second. Always set a descriptive User-Agent.
    Results are less precise than Google for Taiwan addresses.
    """
    params = {
        "q":              query,
        "format":         "json",
        "addressdetails": 1,
        "limit":          settings.max_candidate_sites,
        "countrycodes":   country_codes,
    }
    headers = {"User-Agent": settings.osm_user_agent}

    time.sleep(1.0)   # Nominatim rate limit

    try:
        resp = httpx.get(NOMINATIM_URL, params=params,
                         headers=headers, timeout=15.0)
        resp.raise_for_status()
        results = resp.json()
    except Exception as e:
        logger.error(f"Nominatim error: {e}")
        return []

    candidates = []
    for rank, r in enumerate(results):
        bb = r.get("boundingbox")   # [south, north, west, east]
        bbox = GeoBoundingBox(
            west=float(bb[2]), south=float(bb[0]),
            east=float(bb[3]), north=float(bb[1]),
        ) if bb else None

        candidates.append(CandidateSite(
            rank=rank,
            name=r.get("display_name"),
            address=r.get("display_name"),
            center=GeoPoint(lon=float(r["lon"]), lat=float(r["lat"])),
            bbox=bbox,
            source="nominatim",
            search_score=float(r.get("importance", 0)),
        ))

    return candidates


def build_geocoding_queries(
    text_result,    # DrawingTextResult
    project,        # ProjectMetadata
) -> list[str]:
    """
    Construct ranked list of geocoding queries from OCR output.

    Strategy (most → least specific):
      1. Full address if directly readable
      2. Road intersection (road A ∩ road B)
      3. Individual road names with city hint
      4. Project name + city hint
      5. Drawing number (sometimes searchable)
    """
    queries: list[str] = []

    city = project.city_hint or ""
    addr = project.address_hint or ""

    if addr:
        queries.append(addr)

    # Road intersections
    roads = text_result.road_names
    if len(roads) >= 2:
        queries.append(f"{city} {roads[0]}與{roads[1]}交叉口")
    for road in roads[:3]:
        queries.append(f"{city} {road}")

    # Project name
    if project.project_name:
        queries.append(f"{city} {project.project_name}")

    return [q.strip() for q in queries if q.strip()]
