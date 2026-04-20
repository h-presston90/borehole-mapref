"""
ocr/extractor.py
================
Extract textual context from a preprocessed drawing image.

Why OCR matters here
--------------------
Site drawings nearly always contain:
  * Project name (e.g. "○○○新建工程")
  * Road names or intersections (e.g. "中山北路三段")
  * Scale text ("SCALE=1:180")
  * Borehole labels ("BH-1", "BH-2", ...)
  * Depth annotations ("43.5M")
  * Drawing number ("JG-040904")

These text fragments, even partially recognised, dramatically reduce the
search space for the site geocoding step.  A rough address or road name
lets us call a geocoding API to get a 500 m bounding box rather than
searching city-wide.

Backend selection
-----------------
The module supports two OCR backends:
  1. EasyOCR  – better for mixed Chinese/English, no system install needed.
  2. Tesseract (pytesseract) – faster, requires tesseract system binary,
     supports chi_tra for traditional Chinese.

Set OCR_BACKEND env var to "easyocr" (default) or "tesseract".
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class OcrResult:
    """Structured OCR output from a single drawing."""
    raw_text: str = ""
    drawing_number: Optional[str] = None      # e.g. JG-040904
    project_name: Optional[str] = None
    scale_text: Optional[str] = None          # e.g. "1:180"
    scale_denominator: Optional[float] = None
    road_names: list[str] = field(default_factory=list)
    address_fragments: list[str] = field(default_factory=list)
    bh_labels: list[str] = field(default_factory=list)    # BH-1, BH-2, …
    depth_annotations: dict[str, float] = field(default_factory=dict)  # BH-1→43.5


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_text(
    gray: np.ndarray,
    backend: Optional[str] = None,
    lang: str = "ch_tra+en",
) -> OcrResult:
    """
    Run OCR on the drawing and return a structured OcrResult.

    Parameters
    ----------
    gray    : Preprocessed grayscale image (uint8).
    backend : "easyocr" | "tesseract" | None (auto-detect).
    lang    : Language string.  For EasyOCR: list of codes.
              For Tesseract: tesseract lang string.
    """
    backend = backend or os.environ.get("OCR_BACKEND", "easyocr")
    logger.info("OCR backend: %s", backend)

    raw_boxes: list[tuple[str, float]] = []  # (text, confidence)

    if backend == "easyocr":
        raw_boxes = _run_easyocr(gray, lang)
    elif backend == "tesseract":
        raw_boxes = _run_tesseract(gray, lang)
    else:
        raise ValueError(f"Unknown OCR backend: {backend!r}")

    raw_text = " ".join(t for t, _ in raw_boxes)
    result = OcrResult(raw_text=raw_text)
    _parse_structured(result, raw_boxes)
    logger.info(
        "OCR done: %d tokens, drawing=%s, scale=%s, BHs=%s",
        len(raw_boxes),
        result.drawing_number,
        result.scale_text,
        result.bh_labels,
    )
    return result


# ---------------------------------------------------------------------------
# OCR backends
# ---------------------------------------------------------------------------


def _run_easyocr(
    gray: np.ndarray,
    lang: str = "ch_tra+en",
) -> list[tuple[str, float]]:
    """
    Run EasyOCR.  Returns list of (text, confidence).
    EasyOCR works well on Traditional Chinese + English mixed text.
    """
    try:
        import easyocr  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "EasyOCR not installed.  Run: pip install easyocr"
        ) from exc

    # EasyOCR language codes: 'ch_tra' for traditional Chinese, 'en' for English
    lang_list = [c.strip() for c in lang.replace("+", ",").split(",")]
    reader = easyocr.Reader(lang_list, gpu=False, verbose=False)

    results = reader.readtext(gray, detail=1, paragraph=False)
    boxes = []
    for (bbox, text, conf) in results:
        if conf > 0.1 and text.strip():
            boxes.append((text.strip(), float(conf)))
    return boxes


def _run_tesseract(
    gray: np.ndarray,
    lang: str = "chi_tra+eng",
) -> list[tuple[str, float]]:
    """
    Run Tesseract via pytesseract.  Returns list of (text, confidence).
    lang should be Tesseract language codes, e.g. 'chi_tra+eng'.
    """
    try:
        import pytesseract  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pytesseract not installed.  Run: pip install pytesseract\n"
            "Also install Tesseract: apt-get install tesseract-ocr "
            "tesseract-ocr-chi-tra"
        ) from exc

    # Upscale helps Tesseract accuracy on small text
    scale = 2.0
    h, w = gray.shape[:2]
    upscaled = cv2.resize(gray, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_CUBIC)

    data = pytesseract.image_to_data(
        upscaled,
        lang=lang,
        output_type=pytesseract.Output.DICT,
        config="--psm 11",  # sparse text
    )
    boxes = []
    for text, conf in zip(data["text"], data["conf"]):
        text = str(text).strip()
        conf_f = float(conf)
        if text and conf_f > 10:
            boxes.append((text, conf_f / 100.0))
    return boxes


# ---------------------------------------------------------------------------
# Structured parsing
# ---------------------------------------------------------------------------

# Regex patterns
_RE_BH_LABEL = re.compile(r"\b(BH[-–]?\d{1,3})\b", re.IGNORECASE)
_RE_DEPTH = re.compile(r"\b(\d{1,3}(?:\.\d{1,2})?)\s*M\b", re.IGNORECASE)
_RE_SCALE = re.compile(r"(?:SCALE\s*[=:＝：]?\s*)?1\s*[:/：]\s*(\d{2,5})", re.IGNORECASE)
_RE_DRAWING_NUM = re.compile(r"\bJG[-–]?\d{6}\b", re.IGNORECASE)
_RE_ROAD_TW = re.compile(
    r"[\u4e00-\u9fff]{2,8}(?:路|街|大道|巷|弄|avenue|road|street|rd\.?|st\.?)",
    re.IGNORECASE,
)


def _parse_structured(result: OcrResult, boxes: list[tuple[str, float]]) -> None:
    """Fill structured fields on OcrResult from raw OCR tokens."""
    full = " ".join(t for t, _ in boxes)

    # Drawing number
    m = _RE_DRAWING_NUM.search(full)
    if m:
        result.drawing_number = m.group(0).upper().replace("–", "-")

    # Scale
    m = _RE_SCALE.search(full)
    if m:
        result.scale_text = f"1:{m.group(1)}"
        result.scale_denominator = float(m.group(1))

    # BH labels (deduplicated, sorted)
    found_bh: set[str] = set()
    for text, _ in boxes:
        for m in _RE_BH_LABEL.finditer(text):
            bh = m.group(1).upper().replace("–", "-")
            if not bh.startswith("BH-"):
                bh = "BH-" + bh[2:]
            found_bh.add(bh)
    result.bh_labels = sorted(found_bh, key=_bh_sort_key)

    # Depth annotations: try to pair BH labels with nearby depth tokens
    # Simple heuristic: in the same OCR token or adjacent token
    for i, (text, _) in enumerate(boxes):
        bh_m = _RE_BH_LABEL.search(text)
        if bh_m:
            bh_id = bh_m.group(1).upper()
            # look at same token and next two tokens for a depth
            window = " ".join(t for t, _ in boxes[max(0, i-1):i+3])
            d_m = _RE_DEPTH.search(window)
            if d_m:
                result.depth_annotations[bh_id] = float(d_m.group(1))

    # Road names (Traditional Chinese + English)
    roads: set[str] = set()
    for text, _ in boxes:
        for m in _RE_ROAD_TW.finditer(text):
            roads.add(m.group(0))
    result.road_names = list(roads)

    # Address fragments: any token >4 CJK chars that is not a BH label
    addr_frags: list[str] = []
    for text, conf in boxes:
        if conf < 0.5:
            continue
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
        if len(cjk_chars) >= 4 and not _RE_BH_LABEL.search(text):
            addr_frags.append(text)
    result.address_fragments = addr_frags[:10]  # keep top 10


def _bh_sort_key(label: str) -> int:
    m = re.search(r"(\d+)$", label)
    return int(m.group(1)) if m else 0
