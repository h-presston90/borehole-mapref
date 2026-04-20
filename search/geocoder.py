"""
search/geocoder.py
==================
Translate textual drawing hints into geographic bounding boxes using
external APIs, then rank candidates for the alignment stage.

API strategy
------------

1. Google Geocoding API
   - Input  : address string or road name + city
   - Output : lat/lng + viewport bounding box
   - Use    : Convert OCR-extracted address fragments to a candidate bbox.
   - Limits : 40,000 free requests/month; $5 per 1000 after.

2. Google Places API (Text Search)
   - Input  : freeform query, e.g. "○○新建工程 台北市"
   - Output : place name, geometry, types
   - Use    : When project name is recognised but address is not.
   - Limits : $17–32 per 1000 requests depending on fields requested.

3. OSM Nominatim (free)
   - Input  : address or road name
   - Output : bounding box + osm_id
   - Use    : Free fallback or cross-check; acceptable rate limit (1 req/s).
   - Limits : 1 request per second; attribution required.

4. Manual entry fallback
   - User supplies lat/lng directly → skip all API steps.

The caller assembles a list of hints (road names, address fragments,
project name, city) and this module tries each API in order of
confidence, returning a ranked list of CandidateSite objects.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import requests

from borehole_georef.core.models import BoundingBox, CandidateSite, GeoPoint
from borehole_georef.ocr.extractor import OcrResult

logger = logging.getLogger(__name__)

GOOGLE_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
NOMINATIM_USER_AGENT = "borehole-georef/1.0"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def find_candidate_sites(
    ocr_result: OcrResult,
    city_hint: str = "台灣",
    max_candidates: int = 5,
    use_google: bool = True,
    use_nominatim: bool = True,
) -> list[CandidateSite]:
    """
    Build candidate site list from OCR hints.

    Returns candidates sorted by descending confidence_score.
    """
    candidates: list[CandidateSite] = []

    # --- Assemble query strings from OCR fragments --------------------------
    queries = _build_queries(ocr_result, city_hint)
    logger.info("Candidate search queries: %s", queries)

    # --- Google Geocoding ---------------------------------------------------
    if use_google and GOOGLE_API_KEY:
        for query in queries[:3]:  # limit API calls
            sites = _google_geocode(query, max_results=2)
            candidates.extend(sites)
            if candidates:
                break  # stop at first successful hit
    else:
        if use_google and not GOOGLE_API_KEY:
            logger.warning("GOOGLE_MAPS_API_KEY not set; skipping Google geocoding")

    # --- OSM Nominatim ------------------------------------------------------
    if use_nominatim and len(candidates) < max_candidates:
        for query in queries[:3]:
            sites = _nominatim_geocode(query, max_results=2)
            candidates.extend(sites)
            time.sleep(1.1)  # Nominatim rate limit
            if len(candidates) >= max_candidates:
                break

    # --- Deduplicate and rank -----------------------------------------------
    candidates = _deduplicate(candidates)
    candidates = sorted(candidates, key=lambda c: c.confidence_score, reverse=True)
    return candidates[:max_candidates]


def manual_site(
    lat: float,
    lon: float,
    radius_m: float = 500.0,
    name: str = "Manual entry",
) -> CandidateSite:
    """
    Create a CandidateSite from manually supplied coordinates.
    radius_m controls the search bbox fed to map tile retrieval.
    """
    deg_per_m = 1.0 / 111320.0
    bbox = BoundingBox(
        west=lon - radius_m * deg_per_m,
        south=lat - radius_m * deg_per_m,
        east=lon + radius_m * deg_per_m,
        north=lat + radius_m * deg_per_m,
    )
    return CandidateSite(
        rank=0,
        name=name,
        formatted_address=f"{lat:.6f}, {lon:.6f}",
        bbox=bbox,
        center=GeoPoint(lon=lon, lat=lat),
        confidence_score=1.0,
        source="manual",
    )


# ---------------------------------------------------------------------------
# Query builder
# ---------------------------------------------------------------------------


def _build_queries(ocr: OcrResult, city: str) -> list[str]:
    """
    Produce a ranked list of search query strings from OCR fragments.
    More specific queries first.
    """
    queries: list[str] = []

    # Most specific: road names + city
    for road in ocr.road_names[:3]:
        queries.append(f"{road} {city}")

    # Address fragments
    for frag in ocr.address_fragments[:3]:
        if len(frag) > 4:
            queries.append(f"{frag} {city}")

    # Project name (may contain site address)
    if ocr.project_name:
        queries.append(f"{ocr.project_name} {city}")

    # Just city as last resort (very broad)
    if not queries:
        queries.append(city)

    # Deduplicate preserving order
    seen: set[str] = set()
    result = []
    for q in queries:
        if q not in seen:
            seen.add(q)
            result.append(q)
    return result


# ---------------------------------------------------------------------------
# Google Geocoding API
# ---------------------------------------------------------------------------


def _google_geocode(query: str, max_results: int = 3) -> list[CandidateSite]:
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {
        "address": query,
        "key": GOOGLE_API_KEY,
        "language": "zh-TW",
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("Google Geocoding failed for %r: %s", query, exc)
        return []

    if data.get("status") not in ("OK", "ZERO_RESULTS"):
        logger.warning("Google Geocoding status: %s", data.get("status"))
        return []

    results = data.get("results", [])[:max_results]
    sites = []
    for i, r in enumerate(results):
        geo = r.get("geometry", {})
        loc = geo.get("location", {})
        vp = geo.get("viewport", {})
        ne = vp.get("northeast", {})
        sw = vp.get("southwest", {})

        center = GeoPoint(lon=loc.get("lng", 0), lat=loc.get("lat", 0))
        bbox = None
        if ne and sw:
            bbox = BoundingBox(
                west=sw["lng"], south=sw["lat"],
                east=ne["lng"], north=ne["lat"],
            )

        # Score: first result highest, penalise if result type is too broad
        types = r.get("types", [])
        broad_types = {"country", "administrative_area_level_1",
                       "administrative_area_level_2"}
        score = max(0.1, 0.9 - i * 0.15)
        if set(types) & broad_types:
            score *= 0.3

        sites.append(CandidateSite(
            rank=i,
            name=r.get("formatted_address", ""),
            formatted_address=r.get("formatted_address"),
            bbox=bbox,
            center=center,
            confidence_score=score,
            source="google_geocoding",
            raw=r,
        ))
    return sites


# ---------------------------------------------------------------------------
# OSM Nominatim
# ---------------------------------------------------------------------------


def _nominatim_geocode(query: str, max_results: int = 3) -> list[CandidateSite]:
    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": query,
        "format": "json",
        "limit": max_results,
        "addressdetails": 1,
    }
    headers = {"User-Agent": NOMINATIM_USER_AGENT}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        results = resp.json()
    except Exception as exc:
        logger.warning("Nominatim failed for %r: %s", query, exc)
        return []

    sites = []
    for i, r in enumerate(results):
        bb = r.get("boundingbox")  # [south, north, west, east]
        bbox = None
        if bb and len(bb) == 4:
            try:
                bbox = BoundingBox(
                    west=float(bb[2]), south=float(bb[0]),
                    east=float(bb[3]), north=float(bb[1]),
                )
            except Exception:
                pass

        center = GeoPoint(lon=float(r.get("lon", 0)),
                          lat=float(r.get("lat", 0)))
        score = max(0.05, 0.7 - i * 0.15)
        # Boost score if result is a building/amenity rather than street/city
        osm_type = r.get("type", "")
        if osm_type in {"building", "amenity", "place"}:
            score = min(1.0, score * 1.3)

        sites.append(CandidateSite(
            rank=i,
            name=r.get("display_name", ""),
            formatted_address=r.get("display_name"),
            bbox=bbox,
            center=center,
            confidence_score=score,
            source="nominatim",
            raw=r,
        ))
    return sites


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def _deduplicate(
    candidates: list[CandidateSite],
    dist_threshold_deg: float = 0.002,   # ~200 m
) -> list[CandidateSite]:
    """Remove near-duplicate candidates (within threshold of each other)."""
    kept: list[CandidateSite] = []
    for c in candidates:
        if c.center is None:
            continue
        is_dup = False
        for k in kept:
            if k.center is None:
                continue
            d = ((c.center.lon - k.center.lon) ** 2
                 + (c.center.lat - k.center.lat) ** 2) ** 0.5
            if d < dist_threshold_deg:
                is_dup = True
                break
        if not is_dup:
            kept.append(c)
    return kept
