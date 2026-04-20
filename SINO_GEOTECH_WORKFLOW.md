# Sino Geotechnology Drawing Workflow Guide

Specific guidance for the four drawings in this project:
`JG-040904`, `JG-040906`, `JG-040914`, `JG-041007`

---

## Drawing Characteristics Observed

| Drawing    | BH Count | Scale   | North Offset | Notes                        |
|------------|----------|---------|--------------|------------------------------|
| JG-040904  | 12       | 1:180   | ~15° CW      | 4-block building, dense BHs  |
| JG-040906  | 8        | 1:400   | ~10° CW      | Elongated site, cross-bracing |
| JG-040914  | 12       | 1:500   | ~0°          | Large rectangular block       |
| JG-041007  | 5        | 1:300   | ~20° CW      | L-shaped building, pools      |

---

## Recommended Pipeline Config Per Drawing

```python
# JG-040904 (12 boreholes, 1:180)
config_040904 = PipelineConfig(
    input_path="data/raw/040904.jpg",
    city_hint="台北市",           # fill in actual district
    map_zoom=19,                  # 1:180 → small site, high zoom
    preferred_transform=TransformType.AFFINE,
    external_borehole_coords=[
        # Pixel coords measured from the image:
        # Use GIMP/Photoshop → Image → Canvas to read pixel coords
        # BH-1 is in upper-right, BH-12 in lower-left
        {"bh_id": "BH-1",  "x": ..., "y": ..., "depth_m": 53.0},
        {"bh_id": "BH-2",  "x": ..., "y": ..., "depth_m": 58.7},
        # ... fill in all 12
    ],
)

# JG-040906 (8 boreholes, 1:400)
config_040906 = PipelineConfig(
    input_path="data/raw/040906.jpg",
    city_hint="台北市",
    map_zoom=18,
    preferred_transform=TransformType.AFFINE,
)
```

---

## How to Measure Borehole Pixel Coordinates

### Method A: GIMP (free)
1. Open the drawing in GIMP
2. Zoom to 100%
3. Hover over each BH symbol centre
4. Read coordinates from the bottom status bar: `(x, y)`
5. Record in a spreadsheet

### Method B: Python (one-liner)
```python
import cv2
img = cv2.imread("data/raw/040904.jpg")
coords = []
def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        coords.append((x, y))
        print(f"Click {len(coords)}: ({x}, {y})")
cv2.namedWindow("Drawing", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Drawing", on_click)
cv2.imshow("Drawing", img)
cv2.waitKey(0)
print("Coords:", coords)
```

### Method C: Web UI
Use the Georeferencer UI (Part 2), switch to the Align tab,
click "ADD CONTROL POINT" and enter coordinates interactively.

---

## Finding Real-World Coordinates for GCPs

For each GCP (ideally: road intersections or building corners visible on both
the drawing AND Google Maps):

1. Open Google Maps → Satellite view
2. Navigate to the site
3. Right-click the point → "What's here?"
4. Copy lat/lon from the popup

**Good GCP candidates in these drawings:**
- Road intersection corners (明顯路口)
- Neighbouring building corners (visible in satellite)
- Utility/lamp post locations if identifiable
- Property boundary corners if on cadastral data

---

## Expected Output: Borehole Coordinates

After running the pipeline with 4+ GCPs, expected output per drawing:

```
JG-040904_boreholes.geojson   (12 features)
JG-040904_boreholes.csv       (12 rows)
JG-040904_pipeline_report.json
```

GeoJSON can be loaded directly into:
- QGIS (drag & drop)
- Google Earth (import KML after conversion)
- Mapbox Studio
- Any web map using Leaflet / Mapbox GL JS

---

## Confidence Interpretation

| RMSE (m) | Confidence | Action                                    |
|----------|------------|-------------------------------------------|
| < 2 m    | HIGH       | Use directly                              |
| 2–8 m    | MEDIUM     | Spot-check 2–3 boreholes against drawings |
| > 8 m    | LOW        | Add more GCPs; re-run alignment           |
| N/A      | FAILED     | Manual GCPs required                      |

For geotechnical site investigation at urban scales (typical site 50–200m),
a RMSE of 2–5m is generally acceptable for planning-level purposes.
For detailed design (foundation layout), target RMSE < 2m.

---

## Troubleshooting

**"No candidate sites found"**
→ Add `city_hint` and `address_hint` to config
→ Try running with Nominatim (set `GOOGLE_MAPS_API_KEY=""` to force fallback)

**"Auto-alignment failed"**
→ Drawings are B&W; ORB rarely matches well against satellite imagery
→ Use semi-auto: provide 4 manual GCPs → RMSE drops to <2m

**"BH labels not detected by OCR"**
→ Set `ocr_engine = "easyocr"` in .env (better CJK support)
→ Or use `external_borehole_coords` to bypass OCR

**"Scale ratio wrong"**
→ Check OCR detected scale correctly: `runner.result.scale_result`
→ Override: `project.scale_ratio = 180.0`

**"North angle seems wrong"**
→ Check `runner.result.project.north_angle_deg`
→ Override: `runner.result.project.north_angle_deg = 15.0`
