# Quick Start Guide

## Option A — Local Python (Fastest)

```bash
# 1. Clone and set up
git clone <repo>
cd borehole_georef
python -m venv .venv && source .venv/bin/activate
make install

# 2. Configure API keys
cp .env.example .env
# Edit .env: add GOOGLE_MAPS_API_KEY

# 3. Create data directories
make setup-dirs

# 4. Start web UI
make serve
# → Open http://localhost:8000
```

## Option B — Docker (No Python setup required)

```bash
# 1. Copy env file
cp .env.example .env && nano .env

# 2. Start
docker compose up -d

# → Open http://localhost:8000
# → Logs: docker compose logs -f app
```

---

## Using the Web UI (Step-by-Step)

### 1. Create Project (Setup tab)
- Enter city hint: `台北市大安區`
- Enter drawing number: `JG-040904`
- Click **Create Project**

### 2. Upload Drawing
- Drag-and-drop the site plan JPG/PDF onto the upload zone
- OCR runs automatically → BH labels and scale appear

### 3. Confirm Site Location
- Review candidate sites from geocoding
- Click the correct one, or click **Click Map** and click directly on the satellite

### 4. Add Control Points (Align tab)
- Click **+ Add GCP** → drawing panel opens on the left
- Click a recognisable point on the drawing (road corner, building corner)
- Click the same point on the satellite map on the right
- Repeat 3–5 times until RMSE < 2m (green)

**Good GCP sources for Sino Geotech drawings:**
- Road intersection corners visible in both drawing and satellite
- Neighbouring building corners
- Utility structures (manhole covers, lamp posts) if identifiable

### 5. Compute (Results tab)
- Click **Compute Borehole Coords**
- Boreholes appear on map with colour-coded confidence
- Download GeoJSON or copy CSV

---

## CLI Quick Reference

```bash
# Inspect OCR results without running full pipeline
python -m borehole_georef inspect data/raw/040904.jpg

# Pick GCPs interactively with OpenCV window
python -m borehole_georef gcp data/raw/040904.jpg --output gcps_040904.json

# Run full pipeline with pre-picked GCPs
python -m borehole_georef run data/raw/040904.jpg \
  --city 台北市大安區 \
  --drawing-no JG-040904 \
  --gcps gcps_040904.json \
  --output results/

# Batch process all drawings
python -m borehole_georef batch data/raw/ \
  --city 台北市 \
  --output results/ \
  --pattern "*.jpg"
```

---

## Confidence Colour Coding

| Colour | Level  | RMSE   | Action                        |
|--------|--------|--------|-------------------------------|
| 🟢 Green | HIGH | < 2m   | Use directly                  |
| 🟡 Yellow | MEDIUM | 2–8m | Spot-check recommended        |
| 🔴 Red  | LOW  | > 8m   | Add more GCPs; re-run         |
| ⚫ Grey  | FAILED | —    | Manual GCPs required          |

---

## Troubleshooting

**"No candidate sites found"**
→ Add more specific `--city` hint
→ Check OCR detected road names: `python -m borehole_georef inspect drawing.jpg`
→ Use `--address` with an exact address

**"Auto-alignment failed"**
→ Expected for B&W drawings vs. satellite — use manual GCPs (4 is enough)

**"BH symbols not detected"**
→ Try `external_borehole_coords` with manually-measured pixel positions
→ See `SINO_GEOTECH_WORKFLOW.md` for pixel measurement methods

**Transform RMSE stuck above 5m**
→ Check GCP points are spread across the drawing (not clustered)
→ Remove outlier GCPs (red residual) with the ✕ button
→ Switch from AFFINE to HOMOGRAPHY if drawing has perspective distortion
