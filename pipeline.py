"""
pipeline.py  (v3 — integrates Vision locator + coarse align + BH verification)
-------------------------------------------------------------------------------
Stateful PipelineRunner with 8 stages:

  Stage 1  ingest          load + preprocess drawing
  Stage 2  ocr + vision    EasyOCR labels/scale  +  Claude Vision location
  Stage 3  site search     geocoding from Vision hint (or user click)
  Stage 4  map retrieval   satellite tile fetch
  Stage 5  alignment       coarse edge-match → auto/semi/manual GCPs
  Stage 6  borehole detect Hough circles + OCR labels + Vision verify
  Stage 7  transform       pixel coords → WGS84
  Stage 8  qa              confidence scoring + QA report

Automation levels (set per-run):
  FULL     try everything automatically; stop and expose state if stuck
  SEMI     skip auto-align; go straight to user-GCP workflow
  MANUAL   skip stages 3–5 entirely; user provides site + GCPs
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from core.config import settings
from core.models import (
    AlignmentMethod, BoreholeGeo, BoreholeSource, ConfidenceLevel,
    ControlPoint, GeoPoint, PipelineResult,
    ProjectMetadata, TransformType,
)
from modules.ingest      import load_drawing, preprocess_drawing
from modules.ocr         import extract_text, detect_scale_bar
from modules.site_search import search_candidate_sites, manual_select_site, add_manual_site
from modules.alignment   import refine_with_gcps
from modules.borehole    import extract_boreholes
from modules.confidence  import run_qa, generate_qa_report, needs_human_review
from modules.export      import export_all
from modules.transform   import solve_transform, transform_point
from api.maps_static     import fetch_satellite_image


# ── Config ───────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    input_path:               str | Path
    output_dir:               str | Path         = Path("./data/outputs")
    city_hint:                Optional[str]      = None
    address_hint:             Optional[str]      = None
    project_name:             Optional[str]      = None
    drawing_no:               Optional[str]      = None
    map_zoom:                 int                = settings.default_map_zoom
    preferred_transform:      Optional[TransformType] = None
    external_borehole_coords: list[dict]         = field(default_factory=list)
    manual_gcps:              list[dict]         = field(default_factory=list)
    skip_auto_align:          bool               = False
    use_vision_locator:       bool               = True   # NEW
    use_vision_bh_verify:     bool               = True   # NEW
    coarse_align_auto_score:  float              = 0.55   # NEW
    coarse_align_semi_score:  float              = 0.30   # NEW


# ── Pipeline state flags ─────────────────────────────────────────────────────

class PipelineState:
    """Tracks which stages have completed and what action is needed next."""
    NEEDS_SITE_SELECTION   = "needs_site_selection"
    NEEDS_GCP_2            = "needs_gcp_2"      # coarse align: add 2 GCPs
    NEEDS_GCP_4            = "needs_gcp_4"      # manual: add 4 GCPs
    READY                  = "ready"
    FAILED                 = "failed"


# ── Runner ───────────────────────────────────────────────────────────────────

class PipelineRunner:
    def __init__(self, config: PipelineConfig):
        self.config      = config
        self._image_bgr  = None
        self._t_start    = time.time()
        self._coarse_score = 0.0
        self.next_action   = PipelineState.READY

        self.result = PipelineResult(
            project=ProjectMetadata(
                project_name=config.project_name,
                drawing_no=config.drawing_no,
                city_hint=config.city_hint,
                address_hint=config.address_hint,
            ),
        )

    # ── Stage 1: Ingest ──────────────────────────────────────────────────────

    def run_stage_1_ingest(self) -> "PipelineRunner":
        logger.info("=== Stage 1: Ingest ===")
        img, meta = load_drawing(self.config.input_path)
        img, meta, skew = preprocess_drawing(img, meta, deskew=True, enhance=True)
        self._image_bgr = img
        self.result = self.result.model_copy(update={"source_image": meta})
        if abs(skew) > 1.0:
            self.result.warnings.append(f"Drawing deskewed {skew:.1f}°.")
        logger.info(f"Ingest OK: {meta.width_px}×{meta.height_px} px")
        return self

    # ── Stage 2: OCR + Vision location ───────────────────────────────────────

    def run_stage_2_ocr(self) -> "PipelineRunner":
        logger.info("=== Stage 2: OCR + Vision ===")
        self._require_image()

        # 2a — EasyOCR: BH labels, scale text, road names
        text  = extract_text(self._image_bgr)
        scale = detect_scale_bar(self._image_bgr, text)
        self.result = self.result.model_copy(update={
            "text_result":  text,
            "scale_result": scale,
        })
        if scale.scale_ratio:
            self.result.project = self.result.project.model_copy(
                update={"scale_ratio": scale.scale_ratio}
            )

        # 2b — Drawing parser: north arrow, title block metadata
        try:
            from modules.drawing_parser import analyze_drawing
            updated_proj, refined_scale, content_bbox = analyze_drawing(
                self._image_bgr, text,
                self.result.source_image, self.result.project,
            )
            self.result = self.result.model_copy(update={
                "project":      updated_proj,
                "scale_result": refined_scale,
            })
            self._content_bbox = content_bbox
        except Exception as e:
            logger.warning(f"Drawing parser error (non-fatal): {e}")

        # 2c — Vision API location extraction (NEW)
        if self.config.use_vision_locator:
            try:
                from api.vision_locator import extract_location
                hint = extract_location(self._image_bgr)
                self._vision_hint = hint
                if hint.is_useful:
                    updates = {}
                    if hint.city and not self.result.project.city_hint:
                        updates["city_hint"] = hint.city
                    if hint.address and not self.result.project.address_hint:
                        updates["address_hint"] = hint.address
                    if hint.drawing_no and not self.result.project.drawing_no:
                        updates["drawing_no"] = hint.drawing_no
                    if hint.project_name and not self.result.project.project_name:
                        updates["project_name"] = hint.project_name
                    if hint.scale_ratio and not self.result.project.scale_ratio:
                        updates["scale_ratio"] = hint.scale_ratio
                    if updates:
                        self.result.project = self.result.project.model_copy(update=updates)
                    logger.info(
                        f"Vision hint: conf={hint.confidence:.2f} "
                        f"query='{hint.best_query}'"
                    )
            except Exception as e:
                logger.warning(f"Vision location extraction failed (non-fatal): {e}")
                self._vision_hint = None
        else:
            self._vision_hint = None


        # 2d — Ollama local OCR (free, no API key needed)
        if self.config.use_vision_locator:  # reuse flag; Ollama is always local
            try:
                from api.ollama_ocr import extract_location_ollama
                ollama_hint = extract_location_ollama(self._image_bgr)
                self._ollama_hint = ollama_hint
                if ollama_hint.is_useful:
                    updates = {}
                    if ollama_hint.city and not self.result.project.city_hint:
                        updates["city_hint"] = ollama_hint.city
                    if ollama_hint.drawing_no and not self.result.project.drawing_no:
                        updates["drawing_no"] = ollama_hint.drawing_no
                    if ollama_hint.scale_ratio and not self.result.project.scale_ratio:
                        updates["scale_ratio"] = ollama_hint.scale_ratio
                    if updates:
                        self.result.project = self.result.project.model_copy(update=updates)
                    logger.info(f"Ollama hint: conf={ollama_hint.confidence:.2f} model={ollama_hint.model_used}")
            except Exception as e:
                logger.debug(f"Ollama OCR skipped: {e}")
                self._ollama_hint = None
        else:
            self._ollama_hint = None

        logger.info(
            f"OCR: {len(text.bh_labels)} BH labels | "
            f"scale=1:{scale.scale_ratio} | "
            f"north={self.result.project.north_angle_deg}°"
        )
        return self

    # ── Stage 3: Site search ─────────────────────────────────────────────────

    def run_stage_3_site_search(self) -> "PipelineRunner":
        logger.info("=== Stage 3: Site Search ===")
        if self.result.text_result is None:
            from core.models import DrawingTextResult
            self.result = self.result.model_copy(
                update={"text_result": DrawingTextResult()}
            )
        search = search_candidate_sites(
            self.result.text_result,
            self.result.project,
        )
        self.result = self.result.model_copy(update={"site_search": search})

        if search.selected_index is None:
            self.next_action = PipelineState.NEEDS_SITE_SELECTION
            logger.info(
                f"Site search: {len(search.candidates)} candidates — "
                f"human selection needed."
            )
        else:
            logger.info(f"Site auto-selected: {search.selected.address}")
        return self

    def set_selected_site(self, index: int) -> "PipelineRunner":
        self.result.site_search = manual_select_site(self.result.site_search, index)
        if self.next_action == PipelineState.NEEDS_SITE_SELECTION:
            self.next_action = PipelineState.READY
        return self

    def set_manual_site(
        self, lon: float, lat: float, name: Optional[str] = None
    ) -> "PipelineRunner":
        if self.result.site_search is None:
            from core.models import SiteSearchResult
            self.result = self.result.model_copy(
                update={"site_search": SiteSearchResult(query_text="manual")}
            )
        self.result.site_search = add_manual_site(
            self.result.site_search, lon, lat, name
        )
        self.next_action = PipelineState.READY
        return self

    # ── Stage 4: Map retrieval ───────────────────────────────────────────────

    def run_stage_4_map_retrieval(self) -> "PipelineRunner":
        logger.info("=== Stage 4: Map Retrieval ===")
        site = (self.result.site_search.selected
                if self.result.site_search else None)
        if site is None:
            raise RuntimeError("No site selected.")
        tile = fetch_satellite_image(
            center=site.center,
            zoom=self.config.map_zoom,
        )
        self.result = self.result.model_copy(update={"map_tile": tile})
        logger.info(
            f"Tile: {tile.width_px}×{tile.height_px}px  "
            f"{tile.meters_per_pixel:.2f} m/px"
        )
        return self

    # ── Stage 5: Alignment ───────────────────────────────────────────────────

    def run_stage_5_alignment(self) -> "PipelineRunner":
        logger.info("=== Stage 5: Alignment ===")
        self._require_image()

        # Manual GCPs from config take priority
        if self.config.manual_gcps and len(self.config.manual_gcps) >= 2:
            gcps = [
                ControlPoint(
                    image_pt=PixelPoint(x=g["image_x"], y=g["image_y"]),
                    geo_pt=GeoPoint(lon=g["lon"], lat=g["lat"]),
                    source="manual",
                )
                for g in self.config.manual_gcps
            ]
            transform = solve_transform(
                gcps,
                preferred_type=self.config.preferred_transform,
                alignment_method=AlignmentMethod.MANUAL_GCP,
            )
            self.result = self.result.model_copy(update={
                "control_points": gcps, "transform": transform,
            })
            return self

        if self.config.skip_auto_align or not self.result.map_tile:
            self.next_action = PipelineState.NEEDS_GCP_4
            self.result.warnings.append(
                "Auto-align skipped — please add 4 GCPs via the UI."
            )
            return self

        # Coarse edge-match alignment (NEW)
        try:
            from modules.coarse_align import (
                coarse_align, gcps_from_coarse_align, score_description,
            )
            off_x, off_y, score = coarse_align(
                self._image_bgr,
                self.result.map_tile,
                self.result.scale_result,
                north_deg=self.result.project.north_angle_deg or 0.0,
            )
            self._coarse_score = score
            level, msg = score_description(score)

            if score >= self.config.coarse_align_auto_score:
                # Good enough — generate 4 corner GCPs automatically
                gcps = gcps_from_coarse_align(
                    off_x, off_y,
                    self._image_bgr, self.result.map_tile,
                    self.result.scale_result,
                    north_deg=self.result.project.north_angle_deg or 0.0,
                    n_gcps=4,
                )
                transform = solve_transform(
                    gcps,
                    preferred_type=self.config.preferred_transform or TransformType.AFFINE,
                    alignment_method=AlignmentMethod.SCALE_NORTH,
                )
                self.result = self.result.model_copy(update={
                    "control_points": gcps, "transform": transform,
                })
                self.next_action = PipelineState.READY
                logger.info(f"Auto-align accepted: score={score:.3f} RMSE={transform.rmse_meters:.2f}m")

            elif score >= self.config.coarse_align_semi_score:
                # Partial — give coarse GCPs as starting point, ask for 2 more
                gcps = gcps_from_coarse_align(
                    off_x, off_y,
                    self._image_bgr, self.result.map_tile,
                    self.result.scale_result,
                    north_deg=self.result.project.north_angle_deg or 0.0,
                    n_gcps=2,
                )
                self.result = self.result.model_copy(update={"control_points": gcps})
                self.next_action = PipelineState.NEEDS_GCP_2
                self.result.warnings.append(msg)
                logger.info(f"Semi-auto align: score={score:.3f} — need 2 more GCPs")

            else:
                # Poor match — go straight to full manual GCP
                self.next_action = PipelineState.NEEDS_GCP_4
                self.result.warnings.append(msg)
                logger.info(f"Coarse align score too low ({score:.3f}) — manual GCPs needed")

        except Exception as e:
            logger.warning(f"Coarse align failed (non-fatal): {e}")
            self.next_action = PipelineState.NEEDS_GCP_4
            self.result.warnings.append(
                f"Auto-alignment failed ({e}) — please add GCPs manually."
            )

        return self

    def add_gcp(
        self,
        image_x: float, image_y: float,
        lon: float, lat: float,
        source: str = "manual",
    ) -> "PipelineRunner":
        """Add one GCP and re-solve transform. Safe to call incrementally."""
        new_gcp = ControlPoint(
            image_pt=PixelPoint(x=image_x, y=image_y),
            geo_pt=GeoPoint(lon=lon, lat=lat),
            source=source,
        )
        existing = list(self.result.control_points)
        all_gcps = existing + [new_gcp]
        active   = [g for g in all_gcps if g.enabled]

        if len(active) >= 2:
            method = (AlignmentMethod.HYBRID
                      if any(g.source == "coarse_align" for g in active)
                      else AlignmentMethod.MANUAL_GCP)
            transform = solve_transform(
                active,
                preferred_type=self.config.preferred_transform,
                alignment_method=method,
            )
            self.result = self.result.model_copy(update={
                "control_points": all_gcps,
                "transform":      transform,
            })
            # Promote state if enough GCPs now
            active_count = len(active)
            if self.next_action == PipelineState.NEEDS_GCP_2 and active_count >= 4:
                self.next_action = PipelineState.READY
            elif self.next_action == PipelineState.NEEDS_GCP_4 and active_count >= 4:
                self.next_action = PipelineState.READY
            logger.info(
                f"GCP added ({len(active)} total) — "
                f"RMSE={transform.rmse_meters:.2f}m  conf={transform.confidence.value}"
            )
        else:
            self.result = self.result.model_copy(update={"control_points": all_gcps})
            logger.info(f"GCP recorded ({len(all_gcps)} total, need ≥2 to solve)")
        return self

    def remove_gcp(self, cp_id: str) -> "PipelineRunner":
        gcps = list(self.result.control_points)
        for g in gcps:
            if g.cp_id == cp_id:
                g.enabled = False
        active = [g for g in gcps if g.enabled]
        if len(active) >= 2:
            transform = solve_transform(active,
                                        preferred_type=self.config.preferred_transform)
            self.result = self.result.model_copy(update={
                "control_points": gcps, "transform": transform,
            })
        else:
            self.result = self.result.model_copy(update={"control_points": gcps})
        return self

    # ── Stage 6: Borehole detection ──────────────────────────────────────────

    def run_stage_6_boreholes(self) -> "PipelineRunner":
        logger.info("=== Stage 6: Borehole Detection ===")
        self._require_image()

        bh_pixels = extract_boreholes(
            self._image_bgr,
            self.result.text_result,
            external_coords=self.config.external_borehole_coords or None,
        )

        # Vision verification for uncertain CV detections (NEW)
        if self.config.use_vision_bh_verify:
            uncertain = [
                b for b in bh_pixels
                if b.source == BoreholeSource.CV_SYMBOL and b.symbol_conf < 0.7
            ]
            if uncertain:
                try:
                    from api.vision_locator import verify_borehole_crops
                    flags = verify_borehole_crops(self._image_bgr, uncertain)
                    uncertain_ids = {b.bh_id for b in uncertain}
                    verified_ids  = {
                        b.bh_id for b, keep in zip(uncertain, flags) if keep
                    }
                    bh_pixels = [
                        b for b in bh_pixels
                        if b.bh_id not in uncertain_ids or b.bh_id in verified_ids
                    ]
                    logger.info(
                        f"BH Vision verify: {len(uncertain)} uncertain → "
                        f"{len(verified_ids)} confirmed"
                    )
                except Exception as e:
                    logger.warning(f"BH Vision verify failed (non-fatal): {e}")

        self.result = self.result.model_copy(update={"boreholes_pixel": bh_pixels})
        logger.info(f"Boreholes: {len(bh_pixels)}")
        return self

    # ── Stage 7: Transform ───────────────────────────────────────────────────

    def run_stage_7_transform(self) -> "PipelineRunner":
        logger.info("=== Stage 7: Transform ===")
        if not self.result.transform:
            raise RuntimeError("No transform. Complete alignment first.")

        bh_geos = []
        for bh in self.result.boreholes_pixel:
            geo = transform_point(bh.pixel_pt, self.result.transform)
            bh_geos.append(BoreholeGeo(
                bh_id=bh.bh_id,
                lon=geo.lon, lat=geo.lat,
                depth_m=bh.depth_m,
                pixel_pt=bh.pixel_pt,
                transform_type=self.result.transform.transform_type,
            ))
        self.result = self.result.model_copy(update={"boreholes_geo": bh_geos})
        logger.info(f"Transformed {len(bh_geos)} boreholes to WGS84.")
        return self

    # ── Stage 8: QA ──────────────────────────────────────────────────────────

    def run_stage_8_qa(self) -> "PipelineRunner":
        logger.info("=== Stage 8: QA ===")
        self.result = run_qa(self.result)
        self.result = self.result.model_copy(update={
            "processing_time_s": time.time() - self._t_start
        })
        logger.info(f"\n{generate_qa_report(self.result)}")
        if needs_human_review(self.result):
            logger.warning("Human review recommended before using coordinates.")
        return self

    # ── Export ───────────────────────────────────────────────────────────────

    def export(self, output_dir: Optional[str | Path] = None) -> dict[str, Path]:
        out = output_dir or self.config.output_dir
        return export_all(self.result, out,
                          base_name=self.result.project.project_id)

    # ── Full auto run ────────────────────────────────────────────────────────

    def run_all(self) -> PipelineResult:
        """Run all stages. Pauses if human input needed."""
        self.run_stage_1_ingest()
        self.run_stage_2_ocr()
        self.run_stage_3_site_search()

        if self.next_action == PipelineState.NEEDS_SITE_SELECTION:
            logger.warning(
                "Site not auto-selected. Call set_selected_site(N) "
                "or set_manual_site(lon, lat) then resume."
            )
            return self.result

        self.run_stage_4_map_retrieval()
        self.run_stage_5_alignment()

        if self.next_action in (PipelineState.NEEDS_GCP_2, PipelineState.NEEDS_GCP_4):
            n = 2 if self.next_action == PipelineState.NEEDS_GCP_2 else 4
            logger.warning(
                f"Add {n} GCPs via add_gcp() or the web UI, then call "
                f"run_stage_6_boreholes() to continue."
            )
            return self.result

        self.run_stage_6_boreholes()
        self.run_stage_7_transform()
        self.run_stage_8_qa()
        return self.result

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _require_image(self):
        if self._image_bgr is None:
            raise RuntimeError("Run run_stage_1_ingest() first.")

    def status(self) -> dict:
        r = self.result
        return {
            "project_id":         r.project.project_id,
            "next_action":        self.next_action,
            "coarse_align_score": round(self._coarse_score, 3),
            "vision_conf":        round(getattr(self, "_vision_hint", None) and
                                       self._vision_hint.confidence or 0.0, 2),
            "has_image":          self._image_bgr is not None,
            "has_ocr":            r.text_result is not None,
            "site_selected":      (r.site_search.selected_index is not None
                                   if r.site_search else False),
            "has_map_tile":       r.map_tile is not None,
            "has_transform":      r.transform is not None,
            "num_gcps":           len([g for g in r.control_points if g.enabled]),
            "rmse_m":             r.transform.rmse_meters if r.transform else None,
            "transform_conf":     r.transform.confidence.value if r.transform else None,
            "num_boreholes":      len(r.boreholes_geo),
            "overall_conf":       r.overall_confidence.value,
            "warnings":           r.warnings,
        }


# ── Convenience ───────────────────────────────────────────────────────────────

def run_pipeline(config: PipelineConfig) -> PipelineResult:
    return PipelineRunner(config).run_all()
