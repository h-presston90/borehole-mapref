"""
tests/conftest.py
-----------------
Pytest configuration and shared fixtures.
"""
import shutil
from pathlib import Path

import pytest


# ── Custom markers ────────────────────────────────────────

def pytest_configure(config):
    config.addinivalue_line(
        "markers", "api: requires internet and API keys"
    )
    config.addinivalue_line(
        "markers", "slow: takes > 10 seconds"
    )


# ── Auto-copy uploaded drawings to test fixtures ──────────

def pytest_sessionstart(session):
    """Copy drawings from upload dir to test fixtures at session start."""
    fixture_dir = Path(__file__).parent / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    upload_dir  = Path("/mnt/user-data/uploads")
    if not upload_dir.exists():
        return
    for key in ["040904", "040906", "040914", "041007"]:
        src  = upload_dir / f"{key}.jpg"
        dest = fixture_dir / f"{key}.jpg"
        if src.exists() and not dest.exists():
            shutil.copy(src, dest)
            print(f"\nCopied fixture: {key}.jpg")


# ── Shared fixtures ───────────────────────────────────────

@pytest.fixture(scope="session")
def sample_image_040904():
    """Load and preprocess JG-040904 drawing (session-scoped for speed)."""
    from pathlib import Path
    path = Path(__file__).parent / "fixtures" / "040904.jpg"
    if not path.exists():
        pytest.skip("040904.jpg fixture not available")
    from modules.ingest import load_drawing, preprocess_drawing
    img, meta = load_drawing(path)
    img, meta, _ = preprocess_drawing(img, meta)
    return img, meta


@pytest.fixture(scope="session")
def ocr_result_040904(sample_image_040904):
    """Run OCR on JG-040904 (session-scoped)."""
    from modules.ocr import extract_text, detect_scale_bar
    img, meta = sample_image_040904
    text  = extract_text(img)
    scale = detect_scale_bar(img, text)
    return text, scale


@pytest.fixture
def four_corner_gcps():
    """Standard 4-corner GCP set for a synthetic 900×1200 drawing."""
    from core.models import ControlPoint, GeoPoint, PixelPoint
    return [
        ControlPoint(image_pt=PixelPoint(x=0,   y=0),
                     geo_pt=GeoPoint(lon=121.495, lat=25.005), source="test"),
        ControlPoint(image_pt=PixelPoint(x=900,  y=0),
                     geo_pt=GeoPoint(lon=121.505, lat=25.005), source="test"),
        ControlPoint(image_pt=PixelPoint(x=900,  y=1200),
                     geo_pt=GeoPoint(lon=121.505, lat=24.995), source="test"),
        ControlPoint(image_pt=PixelPoint(x=0,    y=1200),
                     geo_pt=GeoPoint(lon=121.495, lat=24.995), source="test"),
    ]


@pytest.fixture
def synthetic_map_tile(tmp_path):
    """Create a synthetic MapTileResult for testing."""
    import numpy as np
    from PIL import Image
    from core.models import GeoBoundingBox, MapTileResult

    img = Image.fromarray(
        np.random.randint(100, 200, (640, 640, 3), dtype=np.uint8)
    )
    img_path = tmp_path / "synthetic_tile.png"
    img.save(img_path)

    return MapTileResult(
        image_path=img_path,
        geo_bbox=GeoBoundingBox(
            west=121.490, south=24.990,
            east=121.510, north=25.010,
        ),
        zoom=18, provider="synthetic",
        width_px=640, height_px=640,
        meters_per_pixel=1.5,
    )


@pytest.fixture
def pipeline_runner_040904(tmp_path):
    """PipelineRunner loaded with JG-040904 through Stage 2."""
    path = Path(__file__).parent / "fixtures" / "040904.jpg"
    if not path.exists():
        pytest.skip("040904.jpg fixture not available")
    from pipeline import PipelineConfig, PipelineRunner
    config = PipelineConfig(
        input_path=path,
        output_dir=tmp_path,
        city_hint="台北市",
    )
    runner = PipelineRunner(config)
    runner.run_stage_1_ingest()
    runner.run_stage_2_ocr()
    return runner
