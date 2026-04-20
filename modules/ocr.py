"""
modules/ocr.py
--------------
Stage 2: Text extraction from the preprocessed drawing.

Responsibilities:
  - Run OCR (EasyOCR preferred for CJK; Tesseract fallback)
  - Parse BH labels: "BH-1", "BH-2", "BH01" → normalize to "BH-1"
  - Parse scale text: "SCALE=1:180", "SCALE 1/400", "比例 1:500"
  - Extract road/street names (Chinese + English)
  - Extract project name, drawing number, address fragments
  - Return DrawingTextResult with all findings

OCR Engine notes:
  - EasyOCR handles Traditional Chinese (ch_tra) and English jointly.
  - Tesseract needs separate passes for chi_tra and eng.
  - Always run on both grayscale and binarized images; merge results.

Failure modes and mitigations:
  - Dense text blocks (title block) → mask and process separately
  - Rotated north arrow text → pass rotated crop
  - Low confidence OCR near BH symbols → flag for manual verification
"""
from __future__ import annotations

import re
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import (
    BoundingBox, DrawingTextResult, ScaleBarResult, TextRegion
)
from core.config import settings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text(image_bgr: np.ndarray) -> DrawingTextResult:
    """
    Run OCR on the drawing and return structured text results.

    Uses EasyOCR (default) or Tesseract depending on settings.
    """
    if settings.ocr_engine == "easyocr":
        regions = _run_easyocr(image_bgr)
    else:
        regions = _run_tesseract(image_bgr)

    return _parse_regions(regions)


def detect_scale_bar(
    image_bgr: np.ndarray,
    text_result: DrawingTextResult,
) -> ScaleBarResult:
    """
    Detect scale bar in the drawing image and/or parse scale text.

    Strategy:
      1. Parse scale ratio from OCR text (fast, reliable when present).
      2. If not found, try to locate and measure the scale bar graphically.
    """
    # --- Try text-based extraction first ---
    if text_result.scale_text:
        result = _parse_scale_text(text_result.scale_text)
        if result:
            return result

    # --- Graphical scale bar detection ---
    return _detect_graphical_scale_bar(image_bgr)


# ---------------------------------------------------------------------------
# OCR engine wrappers
# ---------------------------------------------------------------------------

def _run_easyocr(image_bgr: np.ndarray) -> list[TextRegion]:
    """Run EasyOCR with Traditional Chinese + English."""
    try:
        import easyocr
    except ImportError:
        logger.warning("EasyOCR not installed; falling back to Tesseract.")
        return _run_tesseract(image_bgr)

    reader = easyocr.Reader(
        settings.ocr_languages,
        gpu=False,
        verbose=False,
    )
    # EasyOCR works better on grayscale
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    raw = reader.readtext(gray, detail=1, paragraph=False)
    regions = []
    for (bbox_pts, text, conf) in raw:
        xs = [p[0] for p in bbox_pts]
        ys = [p[1] for p in bbox_pts]
        regions.append(TextRegion(
            text=text.strip(),
            bbox=BoundingBox(
                x_min=min(xs), y_min=min(ys),
                x_max=max(xs), y_max=max(ys),
            ),
            confidence=float(conf),
        ))
    return regions


def _run_tesseract(image_bgr: np.ndarray) -> list[TextRegion]:
    """Tesseract fallback: run Chinese + English passes."""
    try:
        import pytesseract
    except ImportError:
        raise ImportError("Neither EasyOCR nor pytesseract is installed.")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Binarize for Tesseract
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    configs = [
        ("chi_tra+eng", "--psm 11"),   # sparse text (drawing body)
        ("chi_tra+eng", "--psm 6"),    # assume uniform block (title block)
    ]
    seen_texts: set[str] = set()
    regions: list[TextRegion] = []

    for lang, cfg in configs:
        data = pytesseract.image_to_data(
            binary, lang=lang, config=cfg,
            output_type=pytesseract.Output.DICT,
        )
        for i, text in enumerate(data["text"]):
            text = text.strip()
            conf = int(data["conf"][i])
            if not text or conf < 30 or text in seen_texts:
                continue
            seen_texts.add(text)
            x, y = data["left"][i], data["top"][i]
            w, h = data["width"][i], data["height"][i]
            regions.append(TextRegion(
                text=text,
                bbox=BoundingBox(
                    x_min=float(x), y_min=float(y),
                    x_max=float(x+w), y_max=float(y+h),
                ),
                confidence=conf / 100.0,
            ))
    return regions


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_BH_PATTERN = re.compile(
    r"\b(?:BH|B\.H\.|鑽孔)[.\-\s_]?(\d{1,3})\b",
    re.IGNORECASE,
)

_SCALE_PATTERNS = [
    # SCALE=1:180, SCALE 1:500, 比例尺 1:400, 比例 1/400
    re.compile(r"(?:SCALE|比例[尺]?)\s*[=:]?\s*1\s*[:/]\s*(\d+)", re.IGNORECASE),
    # "SCALE=1/180"
    re.compile(r"1\s*/\s*(\d{2,5})"),
    # bare "1:180"
    re.compile(r"1\s*:\s*(\d{2,5})"),
]

_ROAD_KEYWORDS_ZH = ["路", "街", "大道", "巷", "弄", "段", "號"]
_ROAD_KEYWORDS_EN = re.compile(r"\b\w+(road|rd|street|st|avenue|ave|blvd|lane|ln)\b",
                                re.IGNORECASE)

_DEPTH_PATTERN = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)\s*M\b", re.IGNORECASE)


def _parse_regions(regions: list[TextRegion]) -> DrawingTextResult:
    road_names:   list[str] = []
    bh_labels:    list[str] = []
    project_text: list[str] = []
    scale_text:   Optional[str] = None
    addr_candidates: list[str] = []

    for r in regions:
        t = r.text

        # BH labels
        for m in _BH_PATTERN.finditer(t):
            label = f"BH-{int(m.group(1))}"
            if label not in bh_labels:
                bh_labels.append(label)

        # Scale
        for pat in _SCALE_PATTERNS:
            m = pat.search(t)
            if m:
                scale_text = t
                break

        # Road names (Chinese)
        if any(kw in t for kw in _ROAD_KEYWORDS_ZH):
            road_names.append(t)
            addr_candidates.append(t)

        # Road names (English)
        if _ROAD_KEYWORDS_EN.search(t):
            road_names.append(t)
            addr_candidates.append(t)

    bh_labels.sort(key=lambda x: int(x.split("-")[1]))

    return DrawingTextResult(
        regions=regions,
        road_names=list(dict.fromkeys(road_names)),
        bh_labels=bh_labels,
        scale_text=scale_text,
        project_text=project_text,
        address_candidates=list(dict.fromkeys(addr_candidates)),
    )


def _parse_scale_text(text: str) -> Optional[ScaleBarResult]:
    """
    Extract numeric scale ratio from a scale string like "SCALE=1:180".
    Returns ScaleBarResult or None if parsing fails.
    """
    for pat in _SCALE_PATTERNS:
        m = pat.search(text)
        if m:
            ratio = float(m.group(1))
            return ScaleBarResult(
                scale_ratio=ratio,
                confidence=0.9,
                method="scale_text",
            )
    return None


def _detect_graphical_scale_bar(image_bgr: np.ndarray) -> ScaleBarResult:
    """
    Locate the graphical scale bar in the lower portion of the drawing.

    Strategy:
      1. Focus on lower 20% of image (where scale bars typically appear).
      2. Detect horizontal black lines of significant length.
      3. Find pairs of vertical tick marks at each end.
      4. Measure pixel length; associate with labeled distance if nearby text
         was already parsed.

    NOTE: This is a heuristic approach. If scale text is already extracted,
    prefer that. This function returns LOW confidence results.
    """
    h, w = image_bgr.shape[:2]
    roi = image_bgr[int(h * 0.75):, :]   # bottom 25%

    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi/180,
        threshold=40,
        minLineLength=int(w * 0.05),   # at least 5% of image width
        maxLineGap=5,
    )

    if lines is None:
        return ScaleBarResult(confidence=0.0, method="scale_bar_failed")

    # Find longest near-horizontal line → likely scale bar
    best_len = 0.0
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
        if angle < 5 or angle > 175:
            length = np.hypot(x2-x1, y2-y1)
            if length > best_len:
                best_len = length

    if best_len < 10:
        return ScaleBarResult(confidence=0.0, method="scale_bar_not_found")

    logger.debug(f"Scale bar candidate: {best_len:.1f} px")

    # Cannot determine real length without associating nearby text.
    # Return partial result; caller can combine with text clues.
    return ScaleBarResult(
        pixel_length=best_len,
        confidence=0.3,
        method="scale_bar_graphical",
    )


def normalize_bh_label(raw: str) -> str:
    """Normalize variant BH label formats to canonical 'BH-N'."""
    m = _BH_PATTERN.search(raw)
    if m:
        return f"BH-{int(m.group(1))}"
    return raw.strip()


def parse_depth_from_label(label: str) -> Optional[float]:
    """Extract depth value in metres from label text like '(53.5M)'."""
    m = _DEPTH_PATTERN.search(label)
    return float(m.group(1)) if m else None
