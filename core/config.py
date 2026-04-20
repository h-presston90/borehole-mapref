"""
core/config.py
--------------
Application settings via pydantic-settings (reads from .env file).
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API keys
    google_maps_api_key: str = ""
    mapbox_token:        str = ""
    osm_user_agent:      str = "borehole-georef/1.0"

    # Map retrieval
    default_map_zoom:    int   = 18
    map_tile_size_px:    int   = 640   # Google Static Maps max
    tile_cache_dir:      Path  = Path("./data/tile_cache")
    satellite_provider:  str   = "google"  # google | mapbox | osm

    # Pipeline behaviour
    max_candidate_sites: int   = 5
    auto_align_min_gcp:  int   = 4      # min GCPs for auto alignment
    rmse_high_threshold_m: float = 2.0  # below → HIGH confidence
    rmse_low_threshold_m:  float = 8.0  # above → LOW confidence

    # OCR
    ocr_engine:          str   = "easyocr"   # easyocr | tesseract
    ocr_languages:       list[str] = ["ch_tra", "en"]

    # Preprocessing
    target_dpi:          int   = 300
    max_image_side_px:   int   = 4096

    # UI / server
    frontend_port:       int   = 8000
    cors_origins:        list[str] = ["http://localhost:3000"]

    # Logging
    log_level:           str   = "INFO"


# Singleton
settings = Settings()

# Coarse alignment thresholds (overridable in .env)
COARSE_ALIGN_AUTO_SCORE:  float = 0.55
COARSE_ALIGN_SEMI_SCORE:  float = 0.30

# Vision API
VISION_MAX_SIDE_PX: int = 1600
