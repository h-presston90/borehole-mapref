"""
preprocessing/processor.py
===========================
Prepare a raw scanned drawing image for OCR and feature detection.

Pipeline
--------
1. Deskew  – detect and correct scan rotation using Hough lines on
             the dominant horizontal/vertical engineering lines.
2. Denoise – mild Gaussian blur to suppress scanner noise.
3. Enhance – CLAHE (Contrast-Limited Adaptive Histogram Equalization)
             to normalize uneven illumination common in photocopies.
4. Binarize – adaptive thresholding for subsequent OCR and symbol detection.
5. Scale-bar parse – locate the scale bar region and compute pixel_size_m.
6. North-arrow parse – estimate drawing orientation angle.

All operations are non-destructive to the original; the module returns
both the enhanced grayscale and the binary image.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import cv2
import numpy as np

from borehole_georef.core.models import DrawingMetadata

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def preprocess_drawing(
    gray: np.ndarray,
    meta: DrawingMetadata,
    deskew: bool = True,
    enhance: bool = True,
    parse_scale_bar: bool = True,
) -> tuple[np.ndarray, np.ndarray, DrawingMetadata]:
    """
    Full preprocessing pass.

    Returns
    -------
    enhanced_gray : uint8 gray, deskewed + denoised + CLAHE
    binary        : uint8 binary (0/255), thresholded
    meta          : updated DrawingMetadata (scale bar, pixel_size_m, angle)
    """
    img = gray.copy()

    # --- 1. Deskew -----------------------------------------------------------
    angle_deg = 0.0
    if deskew:
        angle_deg, img = _deskew(img)
        logger.debug("Deskew angle: %.2f°", angle_deg)

    # --- 2. Denoise ----------------------------------------------------------
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # --- 3. CLAHE enhance ----------------------------------------------------
    if enhance:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
        img = clahe.apply(img)

    # --- 4. Binary -----------------------------------------------------------
    binary = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=25,
        C=10,
    )
    # Invert so lines/text are white (foreground)
    # Most engineering drawings: dark ink on white paper → invert for CV
    if _is_mostly_white(img):
        binary = cv2.bitwise_not(binary)

    # --- 5. Scale bar --------------------------------------------------------
    if parse_scale_bar:
        sb_result = _parse_scale_bar(img, binary, meta)
        if sb_result:
            px_len, m_len = sb_result
            meta = meta.model_copy(update={
                "scale_bar_pixels": px_len,
                "scale_bar_meters": m_len,
                "pixel_size_m": m_len / px_len if px_len > 0 else None,
            })
            logger.info(
                "Scale bar: %.1f px = %.1f m  →  pixel_size = %.4f m/px",
                px_len, m_len, meta.pixel_size_m or 0,
            )

    # --- 6. North arrow angle (coarse) ----------------------------------------
    na_angle = _estimate_north_arrow_angle(binary)
    if na_angle is not None:
        meta = meta.model_copy(update={"north_arrow_angle_deg": na_angle})

    return img, binary, meta


# ---------------------------------------------------------------------------
# Deskew
# ---------------------------------------------------------------------------


def _deskew(gray: np.ndarray, max_angle: float = 10.0) -> tuple[float, np.ndarray]:
    """
    Detect dominant line angle via Hough transform and rotate image to
    correct for scan skew up to ±max_angle degrees.
    Returns (angle_corrected_deg, corrected_image).
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 360, threshold=150)

    if lines is None:
        return 0.0, gray

    angles = []
    for line in lines[:50]:
        rho, theta = line[0]
        # theta in [0, pi]; horizontal lines near 0 or pi, vertical near pi/2
        angle_deg = math.degrees(theta)
        # Normalise to deviation from horizontal
        if angle_deg > 90:
            angle_deg -= 180
        if abs(angle_deg) < max_angle:
            angles.append(angle_deg)

    if not angles:
        return 0.0, gray

    # Use median to be robust to outliers
    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.3:   # sub-pixel; skip
        return 0.0, gray

    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
    corrected = cv2.warpAffine(
        gray, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return median_angle, corrected


# ---------------------------------------------------------------------------
# Scale bar parsing
# ---------------------------------------------------------------------------


def _parse_scale_bar(
    gray: np.ndarray,
    binary: np.ndarray,
    meta: DrawingMetadata,
) -> Optional[tuple[float, float]]:
    """
    Attempt to locate the scale bar in the drawing and measure its pixel
    length, then pair it with the known real-world length.

    Strategy
    --------
    * Scale bars on engineering drawings are typically in the lower-right
      or lower-left region (bottom 20%, right/left 40%).
    * We look for a long thin horizontal black rectangle (the bar itself).
    * The nominal scale (from DrawingMetadata.drawing_scale) is a fallback
      when OCR of the bar text fails.

    Returns (pixel_length, metres) or None if not found.
    """
    h, w = binary.shape

    # Region of interest: bottom 25% of the drawing
    roi_y = int(h * 0.75)
    roi = binary[roi_y:, :]

    # Find horizontal line segments via morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (60, 3))
    horizontal = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / max(ch, 1)
        if aspect > 10 and cw > 50:   # long thin bar
            candidates.append((cw, x, y + roi_y))

    if not candidates:
        logger.debug("Scale bar: no long horizontal segment found in ROI")
        return _fallback_from_nominal_scale(meta)

    # Pick longest candidate
    candidates.sort(reverse=True)
    px_len = float(candidates[0][0])

    # Try to determine real-world length from the drawing scale
    if meta.drawing_scale:
        # Scale bar is typically drawn to represent a round number of metres.
        # Without OCR of the bar text, assume common values given the scale.
        common_m = _guess_scale_bar_length_m(meta.drawing_scale, meta.width_px)
        if common_m:
            return px_len, common_m

    return _fallback_from_nominal_scale(meta)


def _guess_scale_bar_length_m(scale_denom: float, image_w: int) -> Optional[float]:
    """
    Given scale denominator (e.g. 180 for 1:180) and image width,
    guess what real-world length the scale bar likely represents.
    Common bar lengths: 5, 10, 15, 20, 25, 50, 100 m.
    """
    common = [5, 10, 15, 20, 25, 50, 100]
    # Expect bar to be roughly 10-25% of image width
    max_bar_px = image_w * 0.25
    for m in common:
        px = (m / scale_denom) * 25.4 / 25.4 * (96)  # rough px at 96dpi
        if px < max_bar_px:
            return float(m)
    return None


def _fallback_from_nominal_scale(meta: DrawingMetadata) -> Optional[tuple[float, float]]:
    """Use nominal scale + DPI to compute pixel_size_m without bar detection."""
    if meta.drawing_scale and meta.dpi:
        # 1:N scale means 1 drawing unit = N real units
        # 1 inch on paper = N inches real = N/39.37 metres
        # 1 pixel at DPI dpi = (1/dpi) inches = N/dpi/39.37 m
        m_per_px = meta.drawing_scale / (meta.dpi * 39.3701)
        logger.debug("Scale fallback: %.6f m/px from 1:%d @ %.0f dpi",
                     m_per_px, meta.drawing_scale, meta.dpi)
        # Return None for tuple (cannot give px_len) but caller can use pixel_size_m
    return None


# ---------------------------------------------------------------------------
# North arrow
# ---------------------------------------------------------------------------


def _estimate_north_arrow_angle(binary: np.ndarray) -> Optional[float]:
    """
    Very coarse estimate: look for a compact dark triangle/arrow in the
    lower region of the drawing and approximate its orientation.
    Returns degrees clockwise from image-up to North, or None.

    Note: This is intentionally approximate.  The alignment module can
    refine it with map-based rotation search.
    """
    # This is a placeholder for a more sophisticated detector.
    # A practical implementation would use template matching against
    # canonical north-arrow templates, or train a small object detector.
    return None


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _is_mostly_white(gray: np.ndarray, threshold: float = 0.5) -> bool:
    """Return True if more than `threshold` fraction of pixels are bright."""
    return float(np.mean(gray > 127)) > threshold
