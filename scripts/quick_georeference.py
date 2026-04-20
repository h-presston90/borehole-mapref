#!/usr/bin/env python3
"""
scripts/quick_georeference.py
------------------------------
One-script georeferencer for when you already have:
  (a) borehole pixel coordinates  (from measure_bh_pixels.py)
  (b) 4 GCP coordinate pairs      (from Google Maps)

No web server, no OCR, no API calls needed.
Output: GeoJSON + CSV directly to the terminal and to disk.

Usage:
  python scripts/quick_georeference.py \
    --bh-coords  bh_040904.json \
    --gcps        gcps_040904.json \
    --drawing-no  JG-040904 \
    --output      results/

GCP JSON format:
  [
    {"image_x":143,"image_y":222,"lon":121.5431,"lat":25.0421},
    {"image_x":800,"image_y":222,"lon":121.5449,"lat":25.0421},
    {"image_x":800,"image_y":660,"lon":121.5449,"lat":25.0409},
    {"image_x":143,"image_y":660,"lon":121.5431,"lat":25.0409}
  ]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import (
    ControlPoint, GeoPoint, PixelPoint, ProjectMetadata,
    SourceImageMetadata, BoreholePixel, BoreholeGeo,
    PipelineResult, TransformType, AlignmentMethod, BoreholeSource,
)
from modules.transform import solve_transform, transform_point
from modules.confidence import run_qa, generate_qa_report, needs_human_review
from modules.export import export_all


def main():
    ap = argparse.ArgumentParser(
        description="Fast georeferencer: BH pixels + GCPs → WGS84 coordinates"
    )
    ap.add_argument("--bh-coords",  required=True, help="JSON: borehole pixel coords")
    ap.add_argument("--gcps",       required=True, help="JSON: ground control points")
    ap.add_argument("--drawing-no", default="",    help="Drawing number (e.g. JG-040904)")
    ap.add_argument("--output",     default="./results", help="Output directory")
    ap.add_argument("--transform",  default="affine",
                    choices=["similarity","affine","homography"],
                    help="Transform type (default: affine)")
    ap.add_argument("--dpi",        type=float, default=300.0)
    ap.add_argument("--image-w",    type=int,   default=0,
                    help="Drawing width in pixels (optional, for QA)")
    ap.add_argument("--image-h",    type=int,   default=0)
    args = ap.parse_args()

    # ── Load inputs ─────────────────────────────────────────
    bh_raw  = json.loads(Path(args.bh_coords).read_text())
    gcp_raw = json.loads(Path(args.gcps).read_text())

    print(f"\nBorehole Georeferencer — Quick Script")
    print(f"  Drawing: {args.drawing_no or '(none)'}")
    print(f"  BH file: {args.bh_coords}  ({len(bh_raw)} boreholes)")
    print(f"  GCP file:{args.gcps}  ({len(gcp_raw)} control points)")
    print(f"  Transform: {args.transform}")

    # ── Build GCPs ──────────────────────────────────────────
    ttype_map = {
        "similarity": TransformType.SIMILARITY,
        "affine":     TransformType.AFFINE,
        "homography": TransformType.HOMOGRAPHY,
    }
    gcps = [
        ControlPoint(
            image_pt=PixelPoint(x=g["image_x"], y=g["image_y"]),
            geo_pt=GeoPoint(lon=g["lon"], lat=g["lat"]),
            source="manual",
        )
        for g in gcp_raw
    ]

    # ── Solve transform ─────────────────────────────────────
    transform = solve_transform(
        gcps,
        preferred_type=ttype_map[args.transform],
        alignment_method=AlignmentMethod.MANUAL_GCP,
    )
    print(f"\nTransform solved:")
    print(f"  Type:        {transform.transform_type.value}")
    print(f"  RMSE:        {transform.rmse_meters:.3f} m")
    print(f"  Rotation:    {transform.rotation_deg:.2f}°")
    print(f"  Scale:       {transform.scale_m_per_px:.4f} m/px")
    print(f"  Confidence:  {transform.confidence.value}")
    if transform.warnings:
        for w in transform.warnings:
            print(f"  ⚠ {w}")

    # ── Transform boreholes ─────────────────────────────────
    bh_pixels = []
    bh_geos   = []
    for b in bh_raw:
        bh_id = b.get("bh_id") or b.get("label") or f"BH-{len(bh_pixels)+1}"
        px    = PixelPoint(x=float(b["x"]), y=float(b["y"]))
        depth = b.get("depth_m")
        bh_pixels.append(BoreholePixel(
            bh_id=bh_id, pixel_pt=px, depth_m=depth,
            source=BoreholeSource.EXTERNAL,
        ))
        geo = transform_point(px, transform)
        bh_geos.append(BoreholeGeo(
            bh_id=bh_id, lon=geo.lon, lat=geo.lat,
            depth_m=depth, pixel_pt=px,
            transform_type=transform.transform_type,
        ))

    # ── Print results ───────────────────────────────────────
    print(f"\nBorehole Coordinates ({len(bh_geos)} total):")
    print(f"  {'ID':<8} {'Longitude':>13} {'Latitude':>12} {'Depth(m)':>9}")
    print(f"  {'-'*8} {'-'*13} {'-'*12} {'-'*9}")
    for bh in bh_geos:
        d = f"{bh.depth_m:>9.1f}" if bh.depth_m else "        —"
        print(f"  {bh.bh_id:<8} {bh.lon:>13.7f} {bh.lat:>12.7f} {d}")

    # ── Build PipelineResult and QA ─────────────────────────
    result = PipelineResult(
        project=ProjectMetadata(drawing_no=args.drawing_no or None),
        source_image=SourceImageMetadata(
            file_path=Path(args.bh_coords),
            width_px=args.image_w or 1000,
            height_px=args.image_h or 1000,
            dpi=args.dpi,
        ),
        control_points=gcps,
        transform=transform,
        boreholes_pixel=bh_pixels,
        boreholes_geo=bh_geos,
    )
    result = run_qa(result)

    print(f"\nQA: overall confidence = {result.overall_confidence.value}")
    if needs_human_review(result):
        print("  ⚠ Human review recommended — check QA warnings.")

    # ── Export ──────────────────────────────────────────────
    out_dir = Path(args.output)
    paths   = export_all(result, out_dir,
                         base_name=args.drawing_no or "boreholes")
    print(f"\nExported to {out_dir}/:")
    for fmt, p in paths.items():
        print(f"  {fmt:<12} {p.name}")

    print(f"\n{generate_qa_report(result)}")
    return 0 if not needs_human_review(result) else 1


if __name__ == "__main__":
    sys.exit(main())
