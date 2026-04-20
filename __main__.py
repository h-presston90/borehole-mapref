"""
__main__.py
-----------
Entry point: python -m borehole_georef [command] [options]

Commands:
  run      Run the pipeline on one drawing
  batch    Process a directory of drawings
  serve    Start the web UI server
  inspect  Print OCR / detection results without georeferencing
  gcp      Interactive GCP picker (terminal-based pixel coord reader)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import typer
from rich.console import Console

app     = typer.Typer(help="Borehole Georeferencer — geotechnical drawing pipeline")
console = Console()


@app.command()
def run(
    input:        str  = typer.Argument(...,          help="Path to drawing image or PDF"),
    output:       str  = typer.Option("./data/outputs", help="Output directory"),
    city:         str  = typer.Option("",             help="City hint (e.g. 台北市大安區)"),
    address:      str  = typer.Option("",             help="Address hint"),
    project_name: str  = typer.Option("",             help="Project name"),
    drawing_no:   str  = typer.Option("",             help="Drawing number (e.g. JG-040904)"),
    zoom:         int  = typer.Option(18,             help="Map zoom level (17–19)"),
    bh_coords:    str  = typer.Option("",             help="JSON file with pre-detected BH pixel coords"),
    gcps:         str  = typer.Option("",             help="JSON file with manual GCPs"),
    transform:    str  = typer.Option("auto",         help="Transform type: auto/similarity/affine/homography"),
    interactive:  bool = typer.Option(False,          help="Pause for site selection if auto fails"),
):
    """Run the full georeferencing pipeline on a single drawing."""
    import json
    from pipeline import PipelineConfig, PipelineRunner
    from core.models import TransformType, ConfidenceLevel
    from modules.confidence import generate_qa_report
    from modules.export import export_all

    config = PipelineConfig(
        input_path=Path(input),
        output_dir=Path(output),
        city_hint=city or None,
        address_hint=address or None,
        project_name=project_name or None,
        drawing_no=drawing_no or None,
        map_zoom=zoom,
        external_borehole_coords=_load_json(bh_coords) if bh_coords else [],
        manual_gcps=_load_json(gcps) if gcps else [],
        preferred_transform={
            "similarity": TransformType.SIMILARITY,
            "affine":     TransformType.AFFINE,
            "homography": TransformType.HOMOGRAPHY,
        }.get(transform),
    )

    runner = PipelineRunner(config)

    console.print(f"\n[cyan]Processing:[/cyan] {input}")
    runner.run_stage_1_ingest()
    runner.run_stage_2_ocr()

    console.print(f"[dim]OCR: {runner.result.text_result.bh_labels} | "
                  f"scale={runner.result.scale_result.scale_ratio}[/dim]")

    runner.run_stage_3_site_search()

    # Handle site selection
    sr = runner.result.site_search
    if sr and sr.selected_index is None:
        if interactive:
            console.print("\n[yellow]Candidate sites:[/yellow]")
            for c in sr.candidates:
                console.print(f"  [{c.rank}] {c.name} — {c.address}")
            idx = int(typer.prompt("Select site index", default="0"))
            runner.set_selected_site(idx)
        elif sr.candidates:
            console.print("[yellow]Auto-selecting first candidate (use --interactive to choose)[/yellow]")
            runner.set_selected_site(0)
        else:
            console.print("[red]No candidate sites found. Provide --address or --city hint.[/red]")
            raise typer.Exit(1)

    runner.run_stage_4_map_retrieval()
    runner.run_stage_5_alignment()
    runner.run_stage_6_boreholes()
    runner.run_stage_7_transform()
    runner.run_stage_8_qa()

    result = runner.result
    paths  = runner.export()

    conf  = result.overall_confidence.value
    color = {"HIGH": "green", "MEDIUM": "yellow", "LOW": "red", "FAILED": "red"}[conf]
    console.print(f"\n[{color}]Confidence: {conf}[/{color}] | "
                  f"Boreholes: {len(result.boreholes_geo)} | "
                  f"RMSE: {result.transform.rmse_meters:.2f}m" if result.transform else "")
    console.print(f"Outputs: {', '.join(str(p) for p in paths.values())}")
    console.print(f"\n{generate_qa_report(result)}")


@app.command()
def batch(
    input_dir:    str = typer.Argument(...,           help="Directory containing drawings"),
    output:       str = typer.Option("./data/outputs",help="Root output directory"),
    city:         str = typer.Option("",              help="City hint applied to all drawings"),
    zoom:         int = typer.Option(18,              help="Map zoom level"),
    pattern:      str = typer.Option("*.jpg",         help="File glob pattern"),
    fail_fast:    bool= typer.Option(False,           help="Stop on first error"),
):
    """Batch-process all drawings in a directory."""
    from pipeline import PipelineConfig, PipelineRunner
    from modules.confidence import needs_human_review
    import json

    drawings = sorted(Path(input_dir).glob(pattern))
    if not drawings:
        console.print(f"[red]No files matching '{pattern}' in {input_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"\nFound {len(drawings)} drawings to process.\n")

    summary = []
    for drw in drawings:
        console.rule(f"[cyan]{drw.name}[/cyan]")
        try:
            config = PipelineConfig(
                input_path=drw,
                output_dir=Path(output) / drw.stem,
                city_hint=city or None,
                map_zoom=zoom,
            )
            runner = PipelineRunner(config)
            result = runner.run_all()
            runner.export()

            row = {
                "drawing":    drw.name,
                "bh_count":   len(result.boreholes_geo),
                "confidence": result.overall_confidence.value,
                "rmse_m":     round(result.transform.rmse_meters, 2) if result.transform else None,
                "review":     needs_human_review(result),
                "error":      None,
            }
        except Exception as e:
            console.print(f"[red]FAILED: {e}[/red]")
            row = {"drawing": drw.name, "bh_count": 0, "confidence": "FAILED",
                   "rmse_m": None, "review": True, "error": str(e)}
            if fail_fast:
                raise typer.Exit(1)

        summary.append(row)
        _print_batch_row(row)

    # Write batch summary JSON
    summary_path = Path(output) / "batch_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    console.print(f"\nBatch summary → {summary_path}")

    needs_review = [r for r in summary if r["review"]]
    console.print(f"\n[yellow]{len(needs_review)}/{len(summary)} drawings need human review.[/yellow]")


@app.command()
def serve(
    port: int  = typer.Option(8000, help="Port to serve on"),
    host: str  = typer.Option("127.0.0.1", help="Bind address"),
    reload: bool = typer.Option(False, help="Auto-reload on code change (dev mode)"),
):
    """Start the web UI server."""
    import uvicorn
    console.print(f"\n[cyan]Starting Borehole Georeferencer UI[/cyan]")
    console.print(f"Open: http://{host}:{port}\n")
    uvicorn.run(
        "ui.server:app",
        host=host, port=port,
        reload=reload,
        log_level="info",
    )


@app.command()
def inspect(
    input: str = typer.Argument(..., help="Path to drawing image"),
    show_regions: bool = typer.Option(False, help="Show all OCR text regions"),
):
    """Inspect OCR / detection results without running full pipeline."""
    from modules.ingest import load_drawing, preprocess_drawing
    from modules.ocr import extract_text, detect_scale_bar
    from modules.north_arrow import detect_north_arrow
    from modules.drawing_parser import analyze_drawing
    from core.models import ProjectMetadata

    img, meta = load_drawing(input)
    img, meta, skew = preprocess_drawing(img, meta)

    console.print(f"\n[cyan]Image:[/cyan] {meta.width_px}×{meta.height_px} px | "
                  f"DPI: {meta.dpi:.0f} | Skew: {skew:.1f}°")

    text = extract_text(img)
    console.print(f"[cyan]BH labels:[/cyan]  {text.bh_labels}")
    console.print(f"[cyan]Road names:[/cyan] {text.road_names[:5]}")
    console.print(f"[cyan]Scale text:[/cyan] {text.scale_text}")
    console.print(f"[cyan]Addr hints:[/cyan] {text.address_candidates[:3]}")

    scale = detect_scale_bar(img, text)
    console.print(f"[cyan]Scale:[/cyan]      1:{scale.scale_ratio} | "
                  f"{scale.meters_per_pixel:.4f} m/px | conf={scale.confidence:.2f}")

    north_angle, north_conf, north_bbox = detect_north_arrow(img)
    console.print(f"[cyan]North:[/cyan]      {north_angle:.1f}° | conf={north_conf:.2f}")

    if show_regions:
        console.print(f"\n[dim]All OCR regions ({len(text.regions)}):[/dim]")
        for r in sorted(text.regions, key=lambda x: -x.confidence)[:20]:
            console.print(f"  [{r.confidence:.2f}] {repr(r.text)}")


@app.command()
def gcp(
    input: str = typer.Argument(..., help="Path to drawing image"),
    output: str = typer.Option("gcps.json", help="Output JSON file for GCPs"),
):
    """
    Interactive GCP coordinate picker.

    Opens the drawing in an OpenCV window. Click on borehole / reference
    points to record their pixel coordinates. Then enter the corresponding
    real-world lat/lon from Google Maps. Saves result as GCP JSON.
    """
    import json
    import cv2
    import numpy as np
    from modules.ingest import load_drawing, preprocess_drawing

    img, meta = load_drawing(input)
    img, meta, _ = preprocess_drawing(img, meta)

    clicks = []
    gcps_out = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))
            cv2.circle(img_display, (x, y), 8, (0, 80, 255), -1)
            cv2.putText(img_display, f"GCP{len(clicks)}", (x+10, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 1)
            cv2.imshow("GCP Picker — Click reference points (Q to quit)", img_display)
            console.print(f"[cyan]GCP {len(clicks)}:[/cyan] pixel ({x}, {y})")

    # Scale for display
    h, w = img.shape[:2]
    scale = min(1.0, 1400 / max(h, w))
    img_display = cv2.resize(img, (int(w*scale), int(h*scale)))

    cv2.namedWindow("GCP Picker — Click reference points (Q to quit)", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("GCP Picker — Click reference points (Q to quit)", on_click)
    cv2.imshow("GCP Picker — Click reference points (Q to quit)", img_display)

    console.print("\n[yellow]Click reference points on the drawing window.[/yellow]")
    console.print("Press [Q] when done.\n")

    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord('q') or key == 27:
            break
    cv2.destroyAllWindows()

    if not clicks:
        console.print("[red]No points selected.[/red]")
        raise typer.Exit(1)

    console.print(f"\nEnter real-world coordinates for each of the {len(clicks)} GCPs.")
    console.print("(Get lat/lon from Google Maps: right-click → 'What's here?')\n")

    for i, (px, py) in enumerate(clicks):
        # Undo display scale to get original image coords
        orig_x = px / scale
        orig_y = py / scale
        console.print(f"GCP {i+1}: image pixel ({orig_x:.0f}, {orig_y:.0f})")
        lon = float(typer.prompt(f"  Longitude (e.g. 121.543210)"))
        lat = float(typer.prompt(f"  Latitude  (e.g.  25.012345)"))
        gcps_out.append({
            "image_x": orig_x,
            "image_y": orig_y,
            "lon":     lon,
            "lat":     lat,
        })

    Path(output).write_text(json.dumps(gcps_out, indent=2))
    console.print(f"\n[green]Saved {len(gcps_out)} GCPs → {output}[/green]")
    console.print(f"Use with: borehole_georef run {input} --gcps {output}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: str) -> list:
    import json
    try:
        return json.loads(Path(path).read_text())
    except Exception as e:
        console.print(f"[red]Failed to load {path}: {e}[/red]")
        return []


def _print_batch_row(row: dict):
    conf  = row["confidence"]
    color = {"HIGH":"green","MEDIUM":"yellow","LOW":"red","FAILED":"red"}.get(conf,"white")
    review_str = "[red]REVIEW[/red]" if row["review"] else "[green]OK[/green]"
    rmse_str = f"{row['rmse_m']}m" if row["rmse_m"] else "—"
    console.print(
        f"  {row['drawing']:<20} BH:{row['bh_count']:>3} "
        f"[{color}]{conf:8}[/{color}] RMSE:{rmse_str:>7}  {review_str}"
    )


if __name__ == "__main__":
    app()
