"""
api/vision_locator.py
---------------------
Use Claude Vision API to extract location context from a drawing.

Replaces the brittle OCR-regex-geocoding chain for coarse site location.
The model reads title blocks, notes, road labels, and address fragments
simultaneously — exactly what a human engineer does at first glance.

Cost: ~$0.003 per drawing (one API call).
Requires: ANTHROPIC_API_KEY in environment (standard Anthropic auth).
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import httpx
import numpy as np
from loguru import logger

ANTHROPIC_API = "https://api.anthropic.com/v1/messages"
MODEL         = "claude-sonnet-4-6"   # vision-capable; cheaper than opus for this task

SYSTEM_PROMPT = """You are a geotechnical drawing analyst specialised in Taiwanese
site investigation plans. Given a scanned site plan drawing image, extract every
piece of location information visible anywhere in the image — title block, notes,
stamps, road labels, neighbouring building names, project references.

Return ONLY a valid JSON object with exactly these keys:

{
  "city":         "縣市 e.g. 臺北市, or null",
  "district":     "鄉鎮市區 e.g. 大安區, or null",
  "village":      "村里 if readable, or null",
  "road_names":   ["路名1", "路名2"],
  "address":      "complete address string if readable, else null",
  "project_name": "project or building name if visible, or null",
  "drawing_no":   "drawing number e.g. JG-040904, or null",
  "client_name":  "client or owner name if visible, or null",
  "scale_ratio":  numeric scale denominator e.g. 180 for 1:180, or null,
  "confidence":   0.0 to 1.0,
  "notes":        "one sentence: what location clues you found and why confidence is that value"
}

Confidence rubric:
  0.85+  full address or city + district + road name(s)
  0.55+  city + district only, or single road name with city
  0.30+  city only, or partial address fragments
  0.10+  drawing number or project name only (searchable but ambiguous)
  0.00   no location information found

Return valid JSON only. No markdown fences, no explanation outside the JSON."""


@dataclass
class LocationHint:
    city:         Optional[str]  = None
    district:     Optional[str]  = None
    village:      Optional[str]  = None
    road_names:   list[str]      = field(default_factory=list)
    address:      Optional[str]  = None
    project_name: Optional[str]  = None
    drawing_no:   Optional[str]  = None
    client_name:  Optional[str]  = None
    scale_ratio:  Optional[float]= None
    confidence:   float          = 0.0
    notes:        Optional[str]  = None
    error:        Optional[str]  = None

    @property
    def best_query(self) -> Optional[str]:
        """Return the best geocoding query string from extracted data."""
        parts = []
        if self.city:     parts.append(self.city)
        if self.district: parts.append(self.district)
        for road in self.road_names[:2]:
            parts.append(road)
        if self.address:
            return self.address
        return "".join(parts) if parts else None

    @property
    def is_useful(self) -> bool:
        return self.confidence >= 0.30


def extract_location(
    image_bgr: np.ndarray,
    max_side:  int = 1600,
) -> LocationHint:
    """
    Send drawing to Claude Vision and get structured location context.

    Falls back gracefully if API key missing or call fails.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        logger.warning("ANTHROPIC_API_KEY not set; skipping Vision location extraction.")
        return LocationHint(error="No API key", confidence=0.0)

    # Resize for efficiency (cost and speed)
    h, w = image_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        image_bgr = cv2.resize(image_bgr,
                               (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)

    _, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    b64 = base64.standard_b64encode(buf.tobytes()).decode()

    payload = {
        "model":      MODEL,
        "max_tokens": 600,
        "system":     SYSTEM_PROMPT,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image",
                 "source": {"type":       "base64",
                             "media_type": "image/jpeg",
                             "data":       b64}},
                {"type": "text",
                 "text": "Extract all location information from this drawing."},
            ],
        }],
    }

    try:
        resp = httpx.post(
            ANTHROPIC_API,
            json=payload,
            headers={"x-api-key": api_key,
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            timeout=30.0,
        )
        resp.raise_for_status()
        raw = resp.json()["content"][0]["text"].strip()
        # Strip accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)

        hint = LocationHint(
            city=data.get("city"),
            district=data.get("district"),
            village=data.get("village"),
            road_names=data.get("road_names") or [],
            address=data.get("address"),
            project_name=data.get("project_name"),
            drawing_no=data.get("drawing_no"),
            client_name=data.get("client_name"),
            scale_ratio=data.get("scale_ratio"),
            confidence=float(data.get("confidence", 0.0)),
            notes=data.get("notes"),
        )
        logger.info(
            f"Vision location: conf={hint.confidence:.2f} "
            f"city={hint.city} district={hint.district} "
            f"roads={hint.road_names} drawing={hint.drawing_no}"
        )
        return hint

    except json.JSONDecodeError as e:
        logger.warning(f"Vision API returned non-JSON: {raw[:200]}")
        return LocationHint(error=f"JSON parse error: {e}", confidence=0.0)
    except Exception as e:
        logger.warning(f"Vision API call failed: {e}")
        return LocationHint(error=str(e), confidence=0.0)


def verify_borehole_crops(
    image_bgr:  np.ndarray,
    candidates: list,          # list[BoreholePixel]
    crop_radius: int = 35,
) -> list[bool]:
    """
    Send small crops around Hough-detected BH candidates to Vision.
    Returns list of booleans: True = confirmed borehole symbol.

    Only called for CV_SYMBOL candidates with symbol_conf < 0.7.
    If API unavailable, returns all True (pass-through).
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key or not candidates:
        return [True] * len(candidates)

    h, w = image_bgr.shape[:2]
    content = []

    for bh in candidates:
        cx, cy = int(bh.pixel_pt.x), int(bh.pixel_pt.y)
        x1 = max(0, cx - crop_radius); y1 = max(0, cy - crop_radius)
        x2 = min(w, cx + crop_radius); y2 = min(h, cy + crop_radius)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            content.append(None)
            continue
        _, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        b64 = base64.standard_b64encode(buf.tobytes()).decode()
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
        })

    valid_content = [c for c in content if c is not None]
    if not valid_content:
        return [True] * len(candidates)

    valid_content.append({
        "type": "text",
        "text": (
            f"These are {len(valid_content)} small crops from a Taiwanese "
            f"geotechnical site plan. Each may contain a borehole symbol — "
            f"a solid filled black circle (●), typically 5–15px radius, "
            f"sometimes labelled BH-N nearby. "
            f"Reply with a JSON array of booleans in order: "
            f"true if it looks like a borehole symbol, false otherwise. "
            f"JSON only."
        ),
    })

    payload = {
        "model": MODEL, "max_tokens": 200,
        "messages": [{"role": "user", "content": valid_content}],
    }
    try:
        resp = httpx.post(
            ANTHROPIC_API, json=payload,
            headers={"x-api-key": api_key,
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            timeout=25.0,
        )
        resp.raise_for_status()
        raw = resp.json()["content"][0]["text"].strip()
        flags = json.loads(raw)
        if isinstance(flags, list) and len(flags) == len(candidates):
            return [bool(f) for f in flags]
    except Exception as e:
        logger.warning(f"BH verification Vision call failed: {e}")

    return [True] * len(candidates)
