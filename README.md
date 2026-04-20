# Borehole Georeferencer

Semi-automated pipeline for recovering absolute WGS84 coordinates of boreholes
from scanned geotechnical site layout drawings.

---

## Quick Start (2-minute path for your Sino Geotech drawings)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Measure BH pixels (opens drawing in interactive window)
python scripts/measure_bh_pixels.py data/raw/040904.jpg \
  --labels BH-1,BH-2,BH-3,BH-4,BH-5,BH-6,BH-7,BH-8,BH-9,BH-10,BH-11,BH-12
# → saves 040904_bh_coords.json

# 3. Get 4 corner GCP coordinates from Google Maps
#    Right-click corners of the building/site → "What's here?" → copy lat/lon
#    Edit examples/gcps_TEMPLATE.json with those values

# 4. Georeference
python scripts/quick_georeference.py \
  --bh-coords 040904_bh_coords.json \
  --gcps      my_gcps_040904.json \
  --drawing-no JG-040904 \
  --output    results/
# → results/JG-040904_boreholes.geojson  (load in QGIS)
# → results/JG-040904_boreholes.csv
```

Pre-measured BH pixel coordinates for all four drawings are in `examples/`.

---

## Architecture

```
borehole_georef/
├── core/
│   ├── models.py          All Pydantic data types
│   └── config.py          Settings (.env)
├── modules/
│   ├── ingest.py          PDF/image load, deskew, CLAHE
│   ├── ocr.py             EasyOCR/Tesseract, BH label + scale parsing
│   ├── north_arrow.py     North arrow angle detection
│   ├── drawing_parser.py  Title block, site boundary, full analysis
│   ├── borehole.py        Symbol detection (Hough circles) + OCR labels
│   ├── footprint_match.py Building outline ↔ OSM footprint matching
│   ├── alignment.py       Auto / semi-auto / manual georeferencing
│   ├── transform.py       Similarity / affine / homography / TPS math
│   ├── site_search.py     Geocoding orchestration
│   ├── confidence.py      QA scoring at site + point level
│   └── export.py          GeoJSON, CSV, Shapefile, JSON report
├── api/
│   ├── geocoding.py       Google Geocoding + Places + Nominatim
│   ├── maps_static.py     Google Static / Mapbox / OSM tile fetch
│   └── overpass.py        OSM building footprints + road geometry
├── ui/
│   ├── server.py          FastAPI REST API + WebSocket
│   ├── drawing_server.py  Drawing image tile server (inverse warp)
│   └── static/
│       ├── index.html     Leaflet UI with split-panel GCP picking
│       └── drawing_viewer.js  Drawing overlay + GCP workflow
├── scripts/
│   ├── measure_bh_pixels.py    Interactive pixel coordinate picker
│   └── quick_georeference.py   No-API georeferencer (pixels + GCPs → WGS84)
├── examples/
│   ├── bh_040904.json     Pre-measured BH pixels for JG-040904
│   ├── bh_040906.json     Pre-measured BH pixels for JG-040906
│   ├── bh_040914.json     Pre-measured BH pixels for JG-040914
│   ├── bh_041007.json     Pre-measured BH pixels for JG-041007
│   └── gcps_TEMPLATE.json GCP template (fill in lon/lat from Google Maps)
├── tests/
│   ├── test_transform.py       Transform math unit tests
│   ├── test_north_arrow.py     North arrow + scale bar tests
│   ├── test_footprint.py       Building footprint matching tests
│   ├── test_integration.py     Full pipeline integration tests
│   └── conftest.py             Fixtures + auto-copy uploaded drawings
├── pipeline.py            PipelineRunner stateful orchestrator
├── __main__.py            CLI: run / batch / serve / inspect / gcp
├── Makefile
├── Dockerfile
└── docker-compose.yml
```

---

## Pipeline Stages

| Stage | Module | Input | Output |
|---|---|---|---|
| 1 Ingest | `ingest.py` | JPG/PDF path | BGR numpy array, metadata |
| 2 OCR | `ocr.py` + `drawing_parser.py` | Image | BH labels, scale, north angle |
| 3 Site Search | `site_search.py` + `api/geocoding.py` | Road names, project name | Candidate lat/lon |
| 4 Map Retrieval | `api/maps_static.py` | Site center, zoom | Satellite tile |
| 5 Alignment | `alignment.py` | Drawing + tile | GCPs, TransformResult |
| 6 BH Extraction | `borehole.py` | Image + OCR | BoreholePixel list |
| 7 Transform | `transform.py` | BoreholePixels + transform | BoreholeGeo list (WGS84) |
| 8 QA | `confidence.py` | PipelineResult | Scored result with flags |
| Export | `export.py` | PipelineResult | GeoJSON, CSV, Shapefile |

---

## Transform Mathematics

| Type | DOF | When to use |
|---|---|---|
| Similarity | 4 | 2 GCPs; undistorted scan, known scale + north |
| Affine | 6 | 3+ GCPs; standard choice for most drawings |
| Homography | 8 | 4+ GCPs; significant perspective distortion |
| Piecewise | 6×N | 6+ GCPs; local warping from scan deformation |
| TPS | n+3 | 6+ GCPs; severe nonlinear deformation |

**Coordinate conversion:**
```
image_pixel(x,y)  →[affine M 2×3]→  geo(lon,lat)

M = [[a, b, tx],     where a,b encode rotation+scale in lon
     [c, d, ty]]     where c,d encode rotation+scale in lat

lon = a·x + b·y + tx
lat = c·x + d·y + ty
```

---

## Running the Tests

```bash
# Fast (no drawings, no API)
make test-fast

# All offline tests (requires drawings in tests/fixtures/)
make test

# With coverage
make test-cov
```

---

## API Configuration

```bash
cp .env.example .env
# Edit .env:
GOOGLE_MAPS_API_KEY=AIza...    # Geocoding + Places + Static Maps
MAPBOX_TOKEN=pk.eyJ1...        # Alternative map imagery
OSM_USER_AGENT=yourapp/1.0 (you@email.com)
```

**Without any API key:** the pipeline still works — it uses Nominatim for
geocoding (free, rate-limited) and OSM tiles for map imagery. Quality
is lower for Taiwan addresses but functional.

---

## Confidence Levels

| Level | RMSE | Meaning |
|---|---|---|
| HIGH | < 2m | Reliable; use directly |
| MEDIUM | 2–8m | Spot-check recommended |
| LOW | > 8m | Add more GCPs |
| FAILED | — | Transform could not be computed |

---

## Sino Geotechnology Drawing Specifics

See `SINO_GEOTECH_WORKFLOW.md` for drawing-specific guidance.

Key observations from the four sample drawings:
- North arrow is always in **lower-right corner**, rotated 0–20° CW
- Scale bar is immediately **left of the north arrow**
- BH symbols are **filled circles** (~8–12px radius at 300 DPI)
- BH labels follow pattern `BH-N (depth M)` with `(0W)` or `(P)` flags
- Title block occupies the **left 18%** of the sheet
- Scale: 1:180 (040904), 1:400 (040906), 1:500 (040914), 1:300 (041007)
