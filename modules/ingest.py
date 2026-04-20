"""
modules/ingest.py
-----------------
Stage 1: Document ingestion and image preprocessing.

Responsibilities:
  - Load image files (JPG, PNG, TIFF) or rasterize PDF pages
  - Normalize resolution to target DPI
  - Deskew / correct rotation from scanning
  - Enhance contrast for OCR and CV downstream
  - Detect and strip title-block border if present
  - Return a preprocessed image array + SourceImageMetadata

Failure modes and mitigations:
  - Low DPI scan → upsample with Lanczos, warn user
  - Heavy skew (> 5°) → auto-correct via Hough lines on border
  - PDF with vector graphics → rasterize at 300 DPI via PyMuPDF
  - Multi-page PDF → expose page selector; default to page 0
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from loguru import logger

from core.models import SourceImageMetadata
from core.config import settings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_drawing(
    file_path: str | Path,
    page: int = 0,
    target_dpi: Optional[int] = None,
) -> tuple[np.ndarray, SourceImageMetadata]:
    """
    Load a site plan drawing from disk and preprocess it.

    Parameters
    ----------
    file_path : path to JPG / PNG / TIFF / PDF
    page      : page index for multi-page PDFs (0-based)
    target_dpi: override for target DPI (default from settings)

    Returns
    -------
    (image_bgr, metadata)
        image_bgr : HxWx3 uint8 BGR numpy array (OpenCV convention)
        metadata  : SourceImageMetadata populated from the file
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Drawing not found: {path}")

    target_dpi = target_dpi or settings.target_dpi
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        image_rgb, dpi = _load_pdf_page(path, page, target_dpi)
        fmt = "PDF-rasterized"
    elif suffix in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        image_rgb, dpi = _load_raster(path, target_dpi)
        fmt = suffix.lstrip(".").upper()
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    # Work in BGR (OpenCV default)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    h, w = image_bgr.shape[:2]
    logger.info(f"Loaded {path.name}: {w}×{h} px, ~{dpi:.0f} DPI")

    meta = SourceImageMetadata(
        file_path=path,
        width_px=w,
        height_px=h,
        dpi=dpi,
        color_mode="RGB",
        file_format=fmt,
        page_number=page,
        preprocessed=False,
    )
    return image_bgr, meta


def preprocess_drawing(
    image_bgr: np.ndarray,
    meta: SourceImageMetadata,
    *,
    deskew: bool = True,
    enhance: bool = True,
    strip_border: bool = False,
) -> tuple[np.ndarray, SourceImageMetadata, float]:
    """
    Preprocess a loaded drawing image.

    Returns (preprocessed_bgr, updated_meta, skew_angle_deg)
    """
    img = image_bgr.copy()

    # 1. Resize if too large (memory / performance guard)
    img = _cap_resolution(img)

    # 2. Deskew (correct scan rotation)
    skew_deg = 0.0
    if deskew:
        img, skew_deg = _deskew(img)
        if abs(skew_deg) > 0.2:
            logger.info(f"Deskewed drawing by {skew_deg:.2f}°")

    # 3. Contrast enhancement (CLAHE on luminance channel)
    if enhance:
        img = _enhance_contrast(img)

    h, w = img.shape[:2]
    meta = meta.model_copy(update={
        "width_px": w,
        "height_px": h,
        "preprocessed": True,
    })
    return img, meta, skew_deg


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_raster(path: Path, target_dpi: int) -> tuple[np.ndarray, float]:
    """Load JPG/PNG/TIFF with Pillow; resample to target DPI if needed."""
    pil = Image.open(path).convert("RGB")
    dpi_info = pil.info.get("dpi", (72, 72))
    src_dpi = float(dpi_info[0]) if dpi_info[0] > 10 else 72.0

    if src_dpi < target_dpi * 0.8:
        scale = target_dpi / src_dpi
        new_w = int(pil.width  * scale)
        new_h = int(pil.height * scale)
        pil = pil.resize((new_w, new_h), Image.LANCZOS)
        logger.warning(
            f"Source DPI {src_dpi:.0f} < target {target_dpi}; "
            f"upsampled {scale:.1f}×. Quality may be limited."
        )

    return np.array(pil), src_dpi


def _load_pdf_page(path: Path, page: int, target_dpi: int) -> tuple[np.ndarray, float]:
    """Rasterize one PDF page using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF required for PDF input: pip install pymupdf")

    doc = fitz.open(str(path))
    if page >= len(doc):
        raise ValueError(f"PDF has {len(doc)} pages; requested page {page}")

    pg = doc[page]
    zoom = target_dpi / 72.0          # fitz default is 72 DPI
    mat  = fitz.Matrix(zoom, zoom)
    pix  = pg.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, 3
    )
    doc.close()
    return img_array, float(target_dpi)


def _cap_resolution(img: np.ndarray) -> np.ndarray:
    """Downsample if image exceeds MAX_IMAGE_SIDE_PX on either axis."""
    h, w = img.shape[:2]
    max_side = settings.max_image_side_px
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        logger.debug(f"Image capped: {w}×{h} → {img.shape[1]}×{img.shape[0]}")
    return img


def _deskew(img: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Estimate and correct document skew using Hough line detection
    on the drawing's border / major horizontal lines.

    Strategy:
      1. Convert to grayscale and threshold.
      2. Detect long Hough lines.
      3. Compute median angle of near-horizontal lines.
      4. Rotate to correct.

    Returns (corrected_image, skew_angle_degrees).
    Positive angle = image rotated CW to correct a CCW-tilted scan.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    h, w = img.shape[:2]
    min_line_len = int(min(h, w) * 0.3)    # only long lines

    lines = cv2.HoughLinesP(
        edges, 1, np.pi/180,
        threshold=80,
        minLineLength=min_line_len,
        maxLineGap=20,
    )

    if lines is None:
        return img, 0.0

    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        # Only near-horizontal lines (useful for deskew)
        if abs(angle) < 20 or abs(angle) > 160:
            angles.append(angle if abs(angle) < 20 else angle - 180)

    if not angles:
        return img, 0.0

    skew = float(np.median(angles))
    if abs(skew) < 0.2:     # negligible
        return img, skew

    # Rotate around image centre
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), -skew, 1.0)
    corrected = cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return corrected, skew


def _enhance_contrast(img: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE (Contrast-Limited Adaptive Histogram Equalization)
    on the L channel of LAB space. Preserves colour; improves readability
    of faint lines and text in scanned drawings.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
