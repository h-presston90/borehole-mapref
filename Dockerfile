# ═══════════════════════════════════════════════════════════
#  Borehole Georeferencer — Dockerfile
#  Multi-stage build: slim production image (~800MB with OpenCV)
# ═══════════════════════════════════════════════════════════

FROM python:3.11-slim AS base

# System dependencies for OpenCV, rasterio, GDAL
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    tesseract-ocr tesseract-ocr-chi-tra \
    libgdal-dev gdal-bin \
    libproj-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Dependencies (cached layer) ──────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application ───────────────────────────────────────────
COPY . .

# Create data directories
RUN mkdir -p data/raw data/processed data/outputs \
             data/tile_cache data/tile_cache/overpass \
             data/tile_cache/drawing

# Non-root user for security
RUN useradd -m -u 1000 georef
RUN chown -R georef:georef /app
USER georef

# ── Runtime ───────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s \
  CMD python -c "import httpx; httpx.get('http://localhost:8000/api/health')" || exit 1

CMD ["python", "-m", "borehole_georef", "serve", "--host", "0.0.0.0", "--port", "8000"]
