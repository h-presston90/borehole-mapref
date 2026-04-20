"""
api/ollama_ocr.py
-----------------
Local Ollama vision model for title block reading.

Uses llava (or llava:13b, bakllava) running on the host machine.
Falls back to plain text extraction if Ollama unavailable.

Why Ollama instead of Claude API here:
  - No per-call cost — runs fully local
  - Good enough for structured title block extraction
  - Fast on CPU for a small 400x300px crop

Model requirements:
  ollama pull llava       (4GB, fastest)
  ollama pull llava:13b   (8GB, more accurate)

The server tries host.docker.internal first (Docker),
then 127.0.0.1 (native), then gives up gracefully.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Optional

import cv2
import httpx
import numpy as np
from loguru import logger

# Candidate Ollama endpoints (tried in order)
OLLAMA_ENDPOINTS = [
    "http://host.docker.internal:11434",   # Docker Mac/Windows
    "http://172.17.0.1:11434",             # Docker Linux bridge
    "http://127.0.0.1:11434",              # native / same machine
]
PREFERRED_MODELS = ["llava:13b", "llava", "bakllava", "llava:7b"]


@dataclass
class OllamaHint:
    city:         Optional[str]  = None
    district:     Optional[str]  = None
    address:      Optional[str]  = None
    project_name: Optional[str]  = None
    drawing_no:   Optional[str]  = None
    scale_ratio:  Optional[float]= None
    confidence:   float          = 0.0
    notes:        Optional[str]  = None
    model_used:   Optional[str]  = None
    endpoint:     Optional[str]  = None

    @property
    def best_query(self) -> Optional[str]:
        if self.address:
            return self.address
        parts = []
        if self.city:     parts.append(self.city)
        if self.district: parts.append(self.district)
        return "".join(parts) or None

    @property
    def is_useful(self) -> bool:
        return self.confidence >= 0.25


PROMPT = """This is a cropped section of a Taiwanese geotechnical site plan drawing.
Extract location and project information. Reply ONLY with JSON, no other text:
{
  "city": "縣市 e.g. 臺北市 or null",
  "district": "鄉鎮市區 e.g. 大安區 or null",
  "address": "street address if readable or null",
  "project_name": "project/building name or null",
  "drawing_no": "drawing number e.g. JG-040904 or null",
  "scale_ratio": numeric denominator e.g. 180 for 1:180 or null,
  "confidence": 0.0 to 1.0,
  "notes": "what you found in one sentence"
}"""


def _find_ollama() -> tuple[Optional[str], Optional[str]]:
    """Return (endpoint_url, model_name) for first reachable Ollama with a vision model."""
    for endpoint in OLLAMA_ENDPOINTS:
        try:
            resp = httpx.get(f"{endpoint}/api/tags", timeout=2.0)
            if resp.status_code != 200:
                continue
            models = [m["name"] for m in resp.json().get("models", [])]
            for preferred in PREFERRED_MODELS:
                for m in models:
                    if m.startswith(preferred.split(":")[0]):
                        logger.info(f"Ollama found at {endpoint} — model: {m}")
                        return endpoint, m
        except Exception:
            continue
    return None, None


def extract_location_ollama(
    image_bgr: np.ndarray,
    crop_title_block: bool = True,
) -> OllamaHint:
    """
    Send drawing (or title-block crop) to local Ollama llava for OCR.

    If crop_title_block=True, sends only the left 22% of the image
    (where Sino Geotech title blocks live) — faster and more accurate.
    """
    endpoint, model = _find_ollama()
    if not endpoint:
        logger.debug("Ollama not reachable — skipping local OCR.")
        return OllamaHint(confidence=0.0, notes="Ollama not available")

    # Crop to title block region
    img = image_bgr
    if crop_title_block:
        h, w = img.shape[:2]
        img = img[:, :int(w * 0.24)]   # left strip = title block

    # Resize for speed (llava works well at 560px wide)
    h, w = img.shape[:2]
    if w > 560:
        scale = 560 / w
        img = cv2.resize(img, (560, int(h * scale)), interpolation=cv2.INTER_AREA)

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    b64 = base64.standard_b64encode(buf.tobytes()).decode()

    payload = {
        "model":  model,
        "prompt": PROMPT,
        "images": [b64],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 300},
    }

    try:
        resp = httpx.post(
            f"{endpoint}/api/generate",
            json=payload,
            timeout=45.0,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()

        # Strip markdown fences
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        data = json.loads(raw)
        hint = OllamaHint(
            city=data.get("city"),
            district=data.get("district"),
            address=data.get("address"),
            project_name=data.get("project_name"),
            drawing_no=data.get("drawing_no"),
            scale_ratio=data.get("scale_ratio"),
            confidence=float(data.get("confidence", 0.0)),
            notes=data.get("notes"),
            model_used=model,
            endpoint=endpoint,
        )
        logger.info(
            f"Ollama OCR: conf={hint.confidence:.2f} "
            f"city={hint.city} district={hint.district} "
            f"drawing={hint.drawing_no} model={model}"
        )
        return hint

    except json.JSONDecodeError:
        logger.debug(f"Ollama returned non-JSON: {raw[:200]}")
        # Try to extract anything useful with simple heuristics
        return _heuristic_parse(raw, model, endpoint)
    except Exception as e:
        logger.warning(f"Ollama call failed: {e}")
        return OllamaHint(confidence=0.0, notes=str(e))


def _heuristic_parse(raw: str, model: str, endpoint: str) -> OllamaHint:
    """Fallback: extract useful fragments from non-JSON Ollama response."""
    import re
    hint = OllamaHint(model_used=model, endpoint=endpoint)

    # Drawing number pattern
    m = re.search(r'JG-?\d{5,8}', raw, re.IGNORECASE)
    if m:
        hint.drawing_no = m.group(0)
        hint.confidence = 0.3

    # Scale pattern
    m = re.search(r'1[:/](\d{2,4})', raw)
    if m:
        hint.scale_ratio = float(m.group(1))
        hint.confidence = max(hint.confidence, 0.2)

    # City patterns
    for city in ['臺北市','台北市','新北市','桃園市','台中市','臺中市','高雄市']:
        if city in raw:
            hint.city = city
            hint.confidence = max(hint.confidence, 0.4)
            break

    hint.notes = f"Heuristic parse from: {raw[:120]}"
    return hint
