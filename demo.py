"""
demo.py
-------
Demonstration of the pipeline using the Sino Geotechnology drawings
(JG-040904, JG-040906, JG-040914, JG-041007).

This script shows three usage patterns:

  A. Fully automated run (likely needs human fallback for site confirmation)
  B. Semi-automatic with pre-provided GCPs
  C. API-driven (for UI integration)

Run: python demo.py --drawing data/raw/040904.jpg --mode semi-auto
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.table import Table
from rich import print as rprint

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from pipeline import PipelineConfig, PipelineRunner, run_pipeline
from core.models import ConfidenceLevel
from modules.export import export_all
from modules.confidence import generate_qa_report

console = Console()


def demo_automated(drawing_path: str, city: str = "台北市"):
    """
    Pattern A: Fully automated run.
    Will stop at site selection if auto-select fails.
    """
    console.rule("[bold cyan]AUTOMATED PIPELINE")

    config = PipelineConfig(
        input_path=drawing_path,
        city_hint=city,
        map_zoom=18,
    )
    result = run_pipeline(config)

    if result.site_search and result.site_search.selected_index is None:
        console.print("\n[yellow]⚠ Auto site selection failed.[/yellow]")
        console.print("Candidates found:")
        for i, c in enumerate(result.site_search.candidates):
            console.print(f"  [{i}] {c.name or c.address}")
        sel = int(input("Select site index: "))
        runner = PipelineRunner(config)
        runner.result = result
        runner.set_selected_site(sel)
        runner.run_stage_4_map_retrieval()
        runner.run_stage_5_alignment()
        runner.run_stage_6_boreholes()
        runner.run_stage_7_transform()
        runner.run_stage_8_qa()
        result = runner.result

    _print_result(result)
    return result


def demo_semi_auto(drawing_path: str, city: str = "台北市"):
    """
    Pattern B: Semi-automatic with manually-provided GCPs.

    This pattern is appropriate when:
    - Auto-alignment fails (too stylized a drawing)
    - You already know some borehole pixel positions from another tool
    - You have the site location from a project report

    GCPs below are PLACEHOLDER values. Replace with actual pixel coords
    from your drawings and the real-world coordinates from Google Maps.
    """
    console.rule("[bold cyan]SEMI-AUTOMATIC PIPELINE")

    # Example: JG-040904 drawing (12 boreholes, scale 1:180)
    # These pixel coords are approximate — replace with real measurements
    EXAMPLE_GCPS = [
        # {"image_x": 452, "image_y": 220, "lon": 121.XXXX, "lat": 25.XXXX},
        # {"image_x": 785, "image_y": 220, "lon": 121.XXXX, "lat": 25.XXXX},
        # {"image_x": 785, "image_y": 550, "lon": 121.XXXX, "lat": 25.XXXX},
        # {"image_x": 452, "image_y": 550, "lon": 121.XXXX, "lat": 25.XXXX},
    ]

    # Example: externally detected borehole pixel positions
    # (from your upstream CAD parser or manual marking)
    EXAMPLE_BH_COORDS = [
        # {"bh_id": "BH-1",  "x": 785, "y": 230, "depth_m": 53.0},
        # {"bh_id": "BH-2",  "x": 580, "y": 230, "depth_m": 58.7},
        # ... add remaining boreholes
    ]

    config = PipelineConfig(
        input_path=drawing_path,
        city_hint=city,
        manual_gcps=EXAMPLE_GCPS,
        external_borehole_coords=EXAMPLE_BH_COORDS,
        map_zoom=18,
    )
    runner = PipelineRunner(config)

    runner.run_stage_1_ingest()
    runner.run_stage_2_ocr()

    console.print(f"\nOCR found: [cyan]{runner.result.text_result.bh_labels}[/cyan]")
    console.print(f"Scale: [cyan]{runner.result.scale_result.scale_ratio}[/cyan]")

    # For demo: use a known site location (replace with your real coordinates)
    # runner.set_manual_site(lon=121.5XX, lat=25.0XX, name="Site name")
    console.print("\n[yellow]NOTE: Set site coordinates in demo.py for your actual projects.[/yellow]")
    console.print("Pipeline ready. Add GCPs via runner.add_gcp() or use the web UI.")
    return runner


def demo_batch(drawing_dir: str, city: str = "台北市"):
    """
    Pattern C: Batch process multiple drawings from a directory.
    Runs automated pipeline on each; flags low-confidence results for review.
    """
    console.rule("[bold cyan]BATCH PIPELINE")
    drawing_dir = Path(drawing_dir)
    drawings = list(drawing_dir.glob("*.jpg")) + list(drawing_dir.glob("*.png"))

    results = []
    for drw in drawings:
        console.print(f"\nProcessing: [cyan]{drw.name}[/cyan]")
        try:
            config = PipelineConfig(
                input_path=drw,
                city_hint=city,
                output_dir=Path("data/outputs") / drw.stem,
            )
            result = run_pipeline(config)
            results.append((drw.name, result))
            console.print(f"  → {len(result.boreholes_geo)} BH | "
                          f"conf={result.overall_confidence.value}")
        except Exception as e:
            console.print(f"  [red]FAILED: {e}[/red]")
            results.append((drw.name, None))

    # Summary table
    table = Table(title="Batch Results")
    table.add_column("Drawing")
    table.add_column("Boreholes", justify="right")
    table.add_column("Confidence")
    table.add_column("RMSE (m)", justify="right")
    table.add_column("Review?")

    for name, result in results:
        if result is None:
            table.add_row(name, "—", "[red]FAILED[/red]", "—", "[red]YES[/red]")
        else:
            rmse = f"{result.transform.rmse_meters:.2f}" if result.transform else "—"
            conf = result.overall_confidence.value
            color = {"HIGH":"green","MEDIUM":"yellow","LOW":"red","FAILED":"red"}[conf]
            review = "YES" if conf in ("LOW","FAILED") else "no"
            table.add_row(name, str(len(result.boreholes_geo)),
                          f"[{color}]{conf}[/{color}]", rmse, review)

    console.print(table)
    return results


def _print_result(result):
    """Pretty-print pipeline result."""
    conf = result.overall_confidence.value
    color = {"HIGH":"green","MEDIUM":"yellow","LOW":"red","FAILED":"red"}[conf]

    console.print(f"\nOverall confidence: [{color}]{conf}[/{color}]")
    console.print(f"Boreholes computed: {len(result.boreholes_geo)}")
    if result.transform:
        console.print(f"Transform RMSE: {result.transform.rmse_meters:.2f} m")

    table = Table(title="Borehole Coordinates")
    table.add_column("BH ID")
    table.add_column("Longitude", justify="right")
    table.add_column("Latitude",  justify="right")
    table.add_column("Depth (m)", justify="right")
    table.add_column("Confidence")

    for bh in result.boreholes_geo:
        c = bh.point_confidence.value
        col = {"HIGH":"green","MEDIUM":"yellow","LOW":"red","FAILED":"red"}[c]
        table.add_row(
            bh.bh_id,
            f"{bh.lon:.7f}",
            f"{bh.lat:.7f}",
            str(bh.depth_m) if bh.depth_m else "—",
            f"[{col}]{c}[/{col}]",
        )
    console.print(table)

    if result.warnings:
        console.print("\n[yellow]Warnings:[/yellow]")
        for w in result.warnings:
            console.print(f"  • {w}")

    console.print(f"\n[dim]{generate_qa_report(result)}[/dim]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Borehole Georeferencer Demo")
    parser.add_argument("--drawing", default="data/raw/040904.jpg")
    parser.add_argument("--mode", choices=["auto","semi-auto","batch"], default="semi-auto")
    parser.add_argument("--city", default="台北市")
    parser.add_argument("--batch-dir", default="data/raw/")
    args = parser.parse_args()

    if args.mode == "auto":
        demo_automated(args.drawing, args.city)
    elif args.mode == "semi-auto":
        demo_semi_auto(args.drawing, args.city)
    elif args.mode == "batch":
        demo_batch(args.batch_dir, args.city)
