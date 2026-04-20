"""
modules/site_search.py
----------------------
Stage 3: Orchestrate candidate site search from OCR output + project hints.

This module bridges OCR text → geocoding APIs → candidate site list.
It ranks and deduplicates candidates, then presents them for selection
(automated if confidence is high; human selection otherwise).

API strategy:
  1. Google Geocoding    — precise address/road → lat/lon (cheapest: $0.005)
  2. Google Places       — building name / project search  ($0.017)
  3. Nominatim fallback  — free, less accurate for Taiwan

Search query construction (ranked by specificity):
  1. Full address if present in OCR
  2. Road intersection  (路A ∩ 路B + 市)
  3. Individual road name + city
  4. Project name + city
  5. Drawing number (sometimes findable)

Deduplication: merge candidates within 100m of each other.
"""
from __future__ import annotations

import math
from typing import Optional

from loguru import logger

from core.models import (
    CandidateSite, DrawingTextResult, GeoPoint,
    ProjectMetadata, SiteSearchResult,
)
from core.config import settings
from api.geocoding import (
    build_geocoding_queries,
    geocode_address,
    places_text_search,
)


MERGE_DISTANCE_M = 150.0   # candidates within this distance are considered same site


def search_candidate_sites(
    text_result: DrawingTextResult,
    project: ProjectMetadata,
    location_bias: Optional[GeoPoint] = None,
) -> SiteSearchResult:
    """
    Main entry point: search for candidate sites using all available
    text clues from the drawing.

    Returns SiteSearchResult with ranked candidates.
    Auto-selects if only one candidate or top candidate is far ahead.
    """
    queries = build_geocoding_queries(text_result, project)

    if not queries:
        logger.warning("No geocoding queries could be constructed from drawing text.")
        return SiteSearchResult(query_text="(no query)", candidates=[])

    logger.info(f"Site search: {len(queries)} queries to try.")
    all_candidates: list[CandidateSite] = []

    for q in queries[:6]:   # cap API calls
        results = geocode_address(q)
        all_candidates.extend(results)
        if len(all_candidates) >= settings.max_candidate_sites * 2:
            break

    # Supplement with Places API if project name known
    if project.project_name and len(all_candidates) < 2:
        city = project.city_hint or ""
        places = places_text_search(
            f"{city} {project.project_name}",
            location=location_bias,
        )
        all_candidates.extend(places)

    # Deduplicate and rank
    unique = _deduplicate_candidates(all_candidates)
    ranked = _rank_candidates(unique, text_result, project)[:settings.max_candidate_sites]

    # Re-number ranks
    for i, c in enumerate(ranked):
        c.rank = i

    query_str = queries[0] if queries else "(none)"
    result = SiteSearchResult(query_text=query_str, candidates=ranked)

    # Auto-select if obvious winner
    if ranked and _is_clear_winner(ranked):
        result.selected_index = 0
        logger.info(f"Auto-selected site: {ranked[0].address}")
    else:
        logger.info(f"Found {len(ranked)} candidate sites — human selection needed.")

    return result


def manual_select_site(
    search_result: SiteSearchResult,
    selected_index: int,
) -> SiteSearchResult:
    """Record a human's site selection."""
    if selected_index < 0 or selected_index >= len(search_result.candidates):
        raise ValueError(f"Invalid selection index {selected_index}")
    search_result.selected_index = selected_index
    logger.info(
        f"Site manually selected: index={selected_index}, "
        f"address={search_result.candidates[selected_index].address}"
    )
    return search_result


def add_manual_site(
    search_result: SiteSearchResult,
    lon: float,
    lat: float,
    name: Optional[str] = None,
) -> SiteSearchResult:
    """
    Add a manually-specified site center (e.g. user clicked on map).
    Automatically selects this as the chosen site.
    """
    new_site = CandidateSite(
        rank=0,
        name=name or "Manual selection",
        address=name or f"{lat:.6f}, {lon:.6f}",
        center=GeoPoint(lon=lon, lat=lat),
        source="manual",
        search_score=1.0,
    )
    search_result.candidates.insert(0, new_site)
    for i, c in enumerate(search_result.candidates):
        c.rank = i
    search_result.selected_index = 0
    logger.info(f"Manual site added: {lon:.6f}, {lat:.6f}")
    return search_result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _haversine_m(a: GeoPoint, b: GeoPoint) -> float:
    """Approximate distance in metres between two geographic points."""
    R = 6_371_000.0
    lat1, lat2 = math.radians(a.lat), math.radians(b.lat)
    dlat = lat2 - lat1
    dlon = math.radians(b.lon - a.lon)
    h = (math.sin(dlat/2)**2
         + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2)
    return 2 * R * math.asin(math.sqrt(h))


def _deduplicate_candidates(
    candidates: list[CandidateSite],
) -> list[CandidateSite]:
    """
    Merge candidates within MERGE_DISTANCE_M of each other.
    Keeps the highest-scored one from each cluster.
    """
    unique: list[CandidateSite] = []
    for cand in sorted(candidates, key=lambda c: -c.search_score):
        too_close = any(
            _haversine_m(cand.center, u.center) < MERGE_DISTANCE_M
            for u in unique
        )
        if not too_close:
            unique.append(cand)
    return unique


def _rank_candidates(
    candidates: list[CandidateSite],
    text_result: DrawingTextResult,
    project: ProjectMetadata,
) -> list[CandidateSite]:
    """
    Score candidates based on how well they match drawing context.

    Scoring factors:
      +0.3  : candidate address contains a road name from OCR
      +0.2  : candidate address contains city hint
      +0.1  : candidate address contains drawing number
      base  : original search_score
    """
    city_hint = (project.city_hint or "").lower()
    road_names_lower = [r.lower() for r in text_result.road_names]
    proj_name_lower  = (project.project_name or "").lower()

    for c in candidates:
        addr = (c.address or "").lower()
        name = (c.name or "").lower()
        combined = addr + " " + name

        bonus = 0.0
        if city_hint and city_hint in combined:
            bonus += 0.2
        for road in road_names_lower:
            if road and road in combined:
                bonus += 0.3
                break
        if proj_name_lower and proj_name_lower in combined:
            bonus += 0.1

        c.search_score = min(1.0, c.search_score + bonus)

    return sorted(candidates, key=lambda c: -c.search_score)


def _is_clear_winner(candidates: list[CandidateSite]) -> bool:
    """True if top candidate is clearly better than second."""
    if len(candidates) == 1:
        return True
    if len(candidates) >= 2:
        gap = candidates[0].search_score - candidates[1].search_score
        return gap > 0.4 and candidates[0].search_score > 0.6
    return False
