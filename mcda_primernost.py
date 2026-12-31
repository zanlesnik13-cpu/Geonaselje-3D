"""
mcda_primernost.py — Geodetic Multi-Criteria Suitability Engine (MCDA) in Slovenian D96/TM (EPSG:3794).

Vectorized NumPy/SciPy module that:
1. Normalizes all 7 spatial factors to physically grounded [0, 100] suitability sub-scores.
2. Builds configurable hard exclusion masks with per-constraint area breakdown [ha, %].
3. Runs Weighted Linear Combination (WLC) with automatic weight normalization (sum = 1.0)
   and classifies suitability into 5 geodetic classes with exact metric areas in EPSG:3794.
4. Detects and ranks Top-N contiguous candidate development sites via scipy.ndimage.label,
   returning exact D96/TM + WGS84 centroids, metrics, and simplified GeoJSON polygons.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import xarray as xr
from pyproj import Transformer
from rasterio.features import shapes as rasterio_shapes
from scipy.ndimage import binary_dilation as ndimage_binary_dilation, label as ndimage_label
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform, unary_union

from geodezija_crs import EPSG_D96TM, EPSG_WGS84
from prostorski_podatki import make_master_dataarray

# ---------------------------------------------------------------------------
# Criteria Metadata, Default Weights, Constraints & Planning Presets
# ---------------------------------------------------------------------------
CRITERIA_KEYS: tuple[str, ...] = (
    "slope",
    "solar",
    "roads",
    "services",
    "utilities",
    "landcover",
    "hazards",
)

CRITERIA_META: dict[str, dict[str, str]] = {
    "slope": {
        "label_sl": "Naklon terena",
        "short_sl": "Naklon",
        "desc_sl": "Optimalno 0°–5° (100), dobro 5°–12° (100→65), zahtevno 12°–20° (65→20), >20° (0).",
    },
    "solar": {
        "label_sl": "Osončenost in ekspozicija",
        "short_sl": "Osončenost",
        "desc_sl": "Indeks osončenosti za Slovenijo (~46° SŠ): prednost južnim, JV in JZ legam brez senčenja.",
    },
    "roads": {
        "label_sl": "Prometna dostopnost (ceste)",
        "short_sl": "Ceste",
        "desc_sl": "Optimalno 25–250 m od cest (100), <25 m (65 zaradi hrupa), padanje do 1200 m.",
    },
    "services": {
        "label_sl": "Dostopnost javnih storitev",
        "short_sl": "Javne storitve",
        "desc_sl": "Peš dostopnost do šol, vrtcev, trgovin in postajališč (0–400 m = 100, padanje do 2000 m).",
    },
    "utilities": {
        "label_sl": "Komunalna bližina (obstoječa pozidava)",
        "short_sl": "Komunalna bližina",
        "desc_sl": "Optimalno zaokroževanje naselja 20–250 m od obstoječe pozidave (100), padanje do 1000 m.",
    },
    "landcover": {
        "label_sl": "Raba tal in varstvo gozdov",
        "short_sl": "Raba tal / vegetacija",
        "desc_sl": "Odprte/travnate površine (95), kmetijske (75), grmičevje (65), gozd (20), voda/pozidano (0).",
    },
    "hazards": {
        "label_sl": "Varnost pred naravnimi nevarnostmi",
        "short_sl": "Varnost (poplave/plazovi)",
        "desc_sl": "Združena varnost pred poplavami (DRSV/model) in plazljivostjo (GeoZS/model).",
    },
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "slope": 20.0,
    "solar": 15.0,
    "roads": 15.0,
    "services": 15.0,
    "utilities": 10.0,
    "landcover": 10.0,
    "hazards": 15.0,
}

DEFAULT_CONSTRAINTS: dict[str, Any] = {
    "exclude_existing_buildings": True,
    "exclude_water": True,
    "exclude_flood_zones": True,
    "exclude_landslide_zones": True,
    "exclude_steep_slopes": True,
    "max_slope_deg": 20.0,
    "exclude_forest": False,
}

MCDA_PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "key": "balanced",
        "label_sl": "⚖️ Uravnotežen trajnostni razvoj",
        "short_sl": "⚖️ Uravnotežen razvoj",
        "weights": {
            "slope": 20.0,
            "solar": 15.0,
            "roads": 15.0,
            "services": 15.0,
            "utilities": 10.0,
            "landcover": 10.0,
            "hazards": 15.0,
        },
        "constraints": {
            "exclude_existing_buildings": True,
            "exclude_water": True,
            "exclude_flood_zones": True,
            "exclude_landslide_zones": True,
            "exclude_steep_slopes": True,
            "max_slope_deg": 20.0,
            "exclude_forest": False,
        },
    },
    "solar_safety": {
        "key": "solar_safety",
        "label_sl": "☀️ Sončna lega in varnost",
        "short_sl": "☀️ Sončna lega in varnost",
        "weights": {
            "slope": 22.0,
            "solar": 28.0,
            "roads": 8.0,
            "services": 8.0,
            "utilities": 6.0,
            "landcover": 6.0,
            "hazards": 22.0,
        },
        "constraints": {
            "exclude_existing_buildings": True,
            "exclude_water": True,
            "exclude_flood_zones": True,
            "exclude_landslide_zones": True,
            "exclude_steep_slopes": True,
            "max_slope_deg": 18.0,
            "exclude_forest": False,
        },
    },
    "compact_city": {
        "key": "compact_city",
        "label_sl": "🏫 Kompaktno mesto in storitve",
        "short_sl": "🏫 Kompaktno mesto",
        "weights": {
            "slope": 12.0,
            "solar": 10.0,
            "roads": 22.0,
            "services": 26.0,
            "utilities": 16.0,
            "landcover": 4.0,
            "hazards": 10.0,
        },
        "constraints": {
            "exclude_existing_buildings": True,
            "exclude_water": True,
            "exclude_flood_zones": True,
            "exclude_landslide_zones": True,
            "exclude_steep_slopes": True,
            "max_slope_deg": 20.0,
            "exclude_forest": False,
        },
    },
    "forest_protection": {
        "key": "forest_protection",
        "label_sl": "🌲 Varstvo gozda in narave",
        "short_sl": "🌲 Varstvo gozda",
        "weights": {
            "slope": 18.0,
            "solar": 15.0,
            "roads": 12.0,
            "services": 12.0,
            "utilities": 10.0,
            "landcover": 18.0,
            "hazards": 15.0,
        },
        "constraints": {
            "exclude_existing_buildings": True,
            "exclude_water": True,
            "exclude_flood_zones": True,
            "exclude_landslide_zones": True,
            "exclude_steep_slopes": True,
            "max_slope_deg": 20.0,
            "exclude_forest": True,
        },
    },
}

SUITABILITY_CLASSES: dict[int, dict[str, Any]] = {
    1: {
        "label_sl": "1 — Izključeno / Neprimerno (< 35)",
        "short_sl": "Izključeno / Neprimerno",
        "hex": "#94A3B8",
        "rgba": (148, 163, 184, 64),
    },
    2: {
        "label_sl": "2 — Slabo primerno (35–50)",
        "short_sl": "Slabo primerno",
        "hex": "#F97316",
        "rgba": (249, 115, 22, 180),
    },
    3: {
        "label_sl": "3 — Zmerno primerno (50–65)",
        "short_sl": "Zmerno primerno",
        "hex": "#FACC15",
        "rgba": (250, 204, 21, 195),
    },
    4: {
        "label_sl": "4 — Zelo primerno (65–80)",
        "short_sl": "Zelo primerno",
        "hex": "#34D399",
        "rgba": (52, 211, 153, 218),
    },
    5: {
        "label_sl": "5 — Najprimernejše (≥ 80)",
        "short_sl": "Najprimernejše",
        "hex": "#0F766E",
        "rgba": (15, 118, 110, 232),
    },
}

SUITABILITY_CLASS_RGBA_MAP: dict[int, tuple[int, int, int, int]] = {
    0: (0, 0, 0, 0),
    **{k: v["rgba"] for k, v in SUITABILITY_CLASSES.items()},
}

EXCLUSION_RGBA_MAP: dict[int, tuple[int, int, int, int]] = {
    0: (0, 0, 0, 0),
    1: (225, 29, 72, 185),  # Crimson #E11D48
}


# ---------------------------------------------------------------------------
# Internal Array Extraction Helpers
# ---------------------------------------------------------------------------
def _get_raster_array(spatial_bundle: dict[str, Any], key: str, fill_value: float = np.nan) -> np.ndarray:
    rasters = spatial_bundle.get("rasters") or {}
    mg = spatial_bundle["master_grid"]
    shape_hw = (int(mg["height"]), int(mg["width"]))
    da = rasters.get(key)
    if da is None:
        return np.full(shape_hw, fill_value, dtype=np.float32)
    arr = np.asarray(da.values if hasattr(da, "values") else da, dtype=np.float32)
    if arr.shape != shape_hw:
        return np.full(shape_hw, fill_value, dtype=np.float32)
    return arr


def _hazard_to_0_100(arr: np.ndarray) -> np.ndarray:
    """Support both [0, 1] and [0, 100] hazard rasters cleanly."""
    clean = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0)
    mx = float(np.max(clean)) if clean.size else 0.0
    if 0.0 < mx <= 1.05:
        clean = clean * 100.0
    return np.clip(clean, 0.0, 100.0)


def normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Auto-normalize arbitrary non-negative user weights so they sum strictly to 1.0."""
    raw = dict(DEFAULT_WEIGHTS)
    if weights:
        for k in CRITERIA_KEYS:
            if k in weights and weights[k] is not None:
                try:
                    raw[k] = max(0.0, float(weights[k]))
                except (TypeError, ValueError):
                    pass
    total = sum(raw[k] for k in CRITERIA_KEYS)
    if total <= 0.0:
        total = sum(DEFAULT_WEIGHTS.values())
        return {k: float(DEFAULT_WEIGHTS[k]) / total for k in CRITERIA_KEYS}
    return {k: float(raw[k]) / total for k in CRITERIA_KEYS}


# ---------------------------------------------------------------------------
# 1. Standardized Criterion Scoring (0–100 float32 rasters)
# ---------------------------------------------------------------------------
def normalize_criteria(spatial_bundle: dict[str, Any]) -> dict[str, xr.DataArray]:
    """Compute standardized [0, 100] float32 suitability sub-scores on the EPSG:3794 master grid."""
    mg = spatial_bundle["master_grid"]

    # 1. Slope (Naklon terena)
    slope = _get_raster_array(spatial_bundle, "slope_deg", fill_value=0.0)
    slope_valid = np.isfinite(slope)
    s_val = np.nan_to_num(slope, nan=0.0)
    slope_score = np.where(
        s_val <= 5.0,
        100.0,
        np.where(
            s_val <= 12.0,
            100.0 - ((s_val - 5.0) / 7.0) * 35.0,
            np.where(
                s_val <= 20.0,
                65.0 - ((s_val - 12.0) / 8.0) * 45.0,
                0.0,
            ),
        ),
    ).astype(np.float32)
    slope_score = np.where(slope_valid, np.clip(slope_score, 0.0, 100.0), 50.0).astype(np.float32)

    # 2. Solar insolation (Osončenost)
    solar = _get_raster_array(spatial_bundle, "solar_index", fill_value=60.0)
    solar_score = np.clip(np.nan_to_num(solar, nan=60.0), 0.0, 100.0).astype(np.float32)

    # 3. Roads accessibility (Prometna dostopnost)
    dist_roads = _get_raster_array(spatial_bundle, "dist_roads_m", fill_value=np.nan)
    if np.any(np.isfinite(dist_roads)):
        dr = np.nan_to_num(dist_roads, nan=1500.0)
        roads_score = np.where(
            dr < 25.0,
            65.0,
            np.where(
                dr <= 250.0,
                100.0,
                np.where(
                    dr <= 1200.0,
                    100.0 - ((dr - 250.0) / 950.0) * 90.0,
                    5.0,
                ),
            ),
        ).astype(np.float32)
        roads_score = np.clip(roads_score, 0.0, 100.0)
    else:
        roads_score = np.full(slope.shape, 50.0, dtype=np.float32)

    # 4. Public services accessibility (Javne storitve)
    dist_svc = _get_raster_array(spatial_bundle, "dist_services_m", fill_value=np.nan)
    if np.any(np.isfinite(dist_svc)):
        ds = np.nan_to_num(dist_svc, nan=2500.0)
        services_score = np.where(
            ds <= 400.0,
            100.0,
            np.where(
                ds <= 2000.0,
                100.0 - ((ds - 400.0) / 1600.0) * 85.0,
                10.0,
            ),
        ).astype(np.float32)
        services_score = np.clip(services_score, 0.0, 100.0)
    else:
        services_score = np.full(slope.shape, 50.0, dtype=np.float32)

    # 5. Utilities / Existing built-up proximity (Komunalna bližina)
    dist_bu = _get_raster_array(spatial_bundle, "dist_builtup_m", fill_value=np.nan)
    if np.any(np.isfinite(dist_bu)):
        db = np.nan_to_num(dist_bu, nan=1200.0)
        utilities_score = np.where(
            db < 20.0,
            80.0,
            np.where(
                db <= 250.0,
                100.0,
                np.where(
                    db <= 1000.0,
                    100.0 - ((db - 250.0) / 750.0) * 80.0,
                    10.0,
                ),
            ),
        ).astype(np.float32)
        utilities_score = np.clip(utilities_score, 0.0, 100.0)
    else:
        utilities_score = np.full(slope.shape, 50.0, dtype=np.float32)

    # 6. Land cover & vegetation (Raba tal / varstvo gozdov)
    wc = _get_raster_array(spatial_bundle, "worldcover", fill_value=np.nan)
    ndvi = _get_raster_array(spatial_bundle, "ndvi", fill_value=np.nan)
    landcover_score = np.full(slope.shape, 75.0, dtype=np.float32)

    wc_valid = np.isfinite(wc)
    if np.any(wc_valid):
        wc_int = np.where(wc_valid, np.rint(wc), -1).astype(np.int32)
        lc = np.full(slope.shape, 70.0, dtype=np.float32)
        lc = np.where(np.isin(wc_int, [30, 60, 100]), 95.0, lc)  # Grassland / sparse / bare
        lc = np.where(wc_int == 40, 75.0, lc)                    # Cropland / agricultural
        lc = np.where(wc_int == 20, 65.0, lc)                    # Shrubland
        lc = np.where(wc_int == 10, 20.0, lc)                    # Forest (ecological protection)
        lc = np.where(np.isin(wc_int, [50, 80, 90, 95]), 0.0, lc)  # Built-up / water / wetland
        landcover_score = np.where(wc_valid, lc, landcover_score).astype(np.float32)
    elif np.any(np.isfinite(ndvi)):
        nv = np.nan_to_num(ndvi, nan=0.35)
        landcover_score = np.where(
            nv < 0.05,
            10.0,
            np.where(nv < 0.30, 90.0, np.where(nv < 0.60, 75.0, 35.0)),
        ).astype(np.float32)

    # Also zero-out existing buildings/water masks explicitly in landcover score
    b_mask = _get_raster_array(spatial_bundle, "existing_buildings_mask", fill_value=0.0) > 0.5
    w_mask = _get_raster_array(spatial_bundle, "water_mask", fill_value=0.0) > 0.5
    landcover_score = np.where(b_mask | w_mask, 0.0, landcover_score).astype(np.float32)

    # 7. Natural Hazards Safety (Varnost pred poplavami in plazovi)
    flood_100 = _hazard_to_0_100(_get_raster_array(spatial_bundle, "flood_hazard_score", fill_value=0.0))
    landslide_100 = _hazard_to_0_100(_get_raster_array(spatial_bundle, "landslide_hazard_score", fill_value=0.0))
    hazards_score = np.clip(100.0 - np.maximum(flood_100, landslide_100), 0.0, 100.0).astype(np.float32)

    aoi_mask_raw = spatial_bundle.get("aoi_mask")
    aoi_mask = (
        np.asarray(aoi_mask_raw, dtype=bool)
        if aoi_mask_raw is not None and np.asarray(aoi_mask_raw).shape == slope.shape
        else None
    )

    def _clip_aoi(arr: np.ndarray) -> np.ndarray:
        if aoi_mask is None:
            return arr.astype(np.float32)
        return np.where(aoi_mask, arr, np.nan).astype(np.float32)

    return {
        "slope": make_master_dataarray(_clip_aoi(slope_score), mg, name="crit_slope", units="0-100"),
        "solar": make_master_dataarray(_clip_aoi(solar_score), mg, name="crit_solar", units="0-100"),
        "roads": make_master_dataarray(_clip_aoi(roads_score), mg, name="crit_roads", units="0-100"),
        "services": make_master_dataarray(_clip_aoi(services_score), mg, name="crit_services", units="0-100"),
        "utilities": make_master_dataarray(_clip_aoi(utilities_score), mg, name="crit_utilities", units="0-100"),
        "landcover": make_master_dataarray(_clip_aoi(landcover_score), mg, name="crit_landcover", units="0-100"),
        "hazards": make_master_dataarray(_clip_aoi(hazards_score), mg, name="crit_hazards", units="0-100"),
    }


# ---------------------------------------------------------------------------
# 2. Hard Exclusion Constraints Mask & Breakdown
# ---------------------------------------------------------------------------
def _buffer_existing_buildings_mask(
    raw_mask: np.ndarray,
    res_m: float,
    buffer_m: float = 12.0,
) -> np.ndarray:
    """Apply a conservative safety buffer (>= 1 pixel, ~10–15 m) around existing buildings/built-up land."""
    mask_bool = np.asarray(raw_mask, dtype=bool)
    if not np.any(mask_bool):
        return mask_bool
    radius_px = max(1, int(math.ceil(float(buffer_m) / max(1.0, float(res_m)))))
    if radius_px == 1:
        structure = np.ones((3, 3), dtype=bool)
    else:
        yy, xx = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
        structure = (xx * xx + yy * yy) <= (radius_px * radius_px)
    return ndimage_binary_dilation(mask_bool, structure=structure)


def build_exclusion_mask(
    spatial_bundle: dict[str, Any],
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build boolean hard-exclusion mask and exact per-constraint area breakdown [ha, %] in D96/TM."""
    cfg = dict(DEFAULT_CONSTRAINTS)
    if constraints:
        cfg.update(constraints)

    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    total_area_ha = max(1e-6, h * w * cell_area_ha)

    # Individual boolean layers (existing OSM buildings get a conservative ~15 m buffer; WorldCover built-up ~12 m)
    b_osm = _get_raster_array(spatial_bundle, "existing_buildings_mask", fill_value=0.0) > 0.5
    b_wc = _get_raster_array(spatial_bundle, "builtup_mask", fill_value=0.0) > 0.5
    mask_buildings = (
        _buffer_existing_buildings_mask(b_osm, res_m=res_m, buffer_m=15.0)
        | _buffer_existing_buildings_mask(b_wc, res_m=res_m, buffer_m=12.0)
    )

    w_wc = _get_raster_array(spatial_bundle, "water_mask", fill_value=0.0) > 0.5
    dist_w = _get_raster_array(spatial_bundle, "dist_water_m", fill_value=np.nan)
    w_buf = np.isfinite(dist_w) & (dist_w < 15.0)
    mask_water = w_wc | w_buf

    flood_100 = _hazard_to_0_100(_get_raster_array(spatial_bundle, "flood_hazard_score", fill_value=0.0))
    mask_flood = flood_100 >= 55.0

    landslide_100 = _hazard_to_0_100(_get_raster_array(spatial_bundle, "landslide_hazard_score", fill_value=0.0))
    mask_landslide = landslide_100 >= 55.0

    max_slope = float(cfg.get("max_slope_deg", 20.0))
    slope = _get_raster_array(spatial_bundle, "slope_deg", fill_value=0.0)
    mask_steep = np.isfinite(slope) & (slope > max_slope)

    mask_forest = _get_raster_array(spatial_bundle, "forest_mask", fill_value=0.0) > 0.5

    flood_is_off = bool(spatial_bundle.get("flood_is_official")) or (
        "uradni" in str(spatial_bundle.get("flood_provenance") or "").lower()
    )
    land_is_off = bool(spatial_bundle.get("landslide_is_official")) or (
        "uradni" in str(spatial_bundle.get("landslide_provenance") or "").lower()
    )

    specs = (
        ("exclude_existing_buildings", "Obstoječe stavbe in pozidava (+varnostni pas ~15 m)", bool(cfg.get("exclude_existing_buildings", True)), mask_buildings, "Kartografski / satelitski sloj (OSM / WorldCover)"),
        ("exclude_water", "Vodne površine (+15 m priobalni pas)", bool(cfg.get("exclude_water", True)), mask_water, "Kartografski / satelitski sloj (OSM / WorldCover)"),
        (
            "exclude_flood_zones",
            "Poplavna območja (visoka nevarnost)",
            bool(cfg.get("exclude_flood_zones", True)),
            mask_flood,
            "Uradni sloj (DRSV)" if flood_is_off else "Informativni približek (DEM)",
        ),
        (
            "exclude_landslide_zones",
            "Plazljiva območja (visoka nevarnost)",
            bool(cfg.get("exclude_landslide_zones", True)),
            mask_landslide,
            "Uradni sloj (GeoZS)" if land_is_off else "Informativni približek (DEM)",
        ),
        ("exclude_steep_slopes", f"Strma pobočja (naklon > {max_slope:.0f}°)", bool(cfg.get("exclude_steep_slopes", True)), mask_steep, "Izračun iz DMR"),
        ("exclude_forest", "Varstvo gozdov (izključitev gozda)", bool(cfg.get("exclude_forest", False)), mask_forest, "Satelitski sloj (WorldCover)"),
    )

    combined = np.zeros((h, w), dtype=bool)
    breakdown: list[dict[str, Any]] = []
    for key, label_sl, enabled, layer_mask, src_type_sl in specs:
        px_count = int(np.sum(layer_mask)) if enabled else 0
        area_ha = px_count * cell_area_ha
        pct = (area_ha / total_area_ha) * 100.0
        if enabled:
            combined |= layer_mask
        breakdown.append(
            {
                "key": key,
                "label_sl": label_sl,
                "source_type_sl": src_type_sl,
                "enabled": enabled,
                "pixels": px_count,
                "area_ha": round(area_ha, 2),
                "pct_aoi": round(pct, 2),
            }
        )

    total_excl_px = int(np.sum(combined))
    total_excl_ha = total_excl_px * cell_area_ha
    total_excl_pct = (total_excl_ha / total_area_ha) * 100.0

    return {
        "exclusion_mask": combined,
        "exclusion_da": make_master_dataarray(combined.astype(np.float32), mg, name="exclusion_mask", units="bool"),
        "constraints_used": cfg,
        "breakdown": breakdown,
        "total_excluded_pixels": total_excl_px,
        "total_excluded_ha": round(total_excl_ha, 2),
        "total_excluded_pct": round(total_excl_pct, 2),
    }


# ---------------------------------------------------------------------------
# 3. Automatic Top Candidate Site Finder (scipy.ndimage.label)
# ---------------------------------------------------------------------------
def find_top_candidate_sites(
    suitability_score: np.ndarray | xr.DataArray,
    exclusion_mask: np.ndarray,
    spatial_bundle: dict[str, Any],
    *,
    min_area_ha: float = 1.0,
    min_score: float = 70.0,
    top_n: int = 5,
    fallback_small_pockets: bool = True,
    fallback_min_area_ha: float = 0.04,
) -> list[dict[str, Any]]:
    """Detect and rank contiguous Top-N candidate development sites with D96/TM & WGS84 geometry.

    When no contiguous block reaches ``min_area_ha`` and ``fallback_small_pockets=True``, dynamically
    extracts the Top-N largest/highest-scoring admissible green pockets down to ``fallback_min_area_ha``
    (default 0.04 ha / 400 m², matching individual house plots) and marks them with
    ``is_small_pocket_fallback=True``.
    """
    mg = spatial_bundle["master_grid"]
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    score_arr = np.asarray(
        suitability_score.values if hasattr(suitability_score, "values") else suitability_score,
        dtype=np.float32,
    )
    excl = np.asarray(exclusion_mask, dtype=bool)
    valid = (~excl) & np.isfinite(score_arr)

    slope_arr = _get_raster_array(spatial_bundle, "slope_deg", fill_value=np.nan)
    solar_arr = _get_raster_array(spatial_bundle, "solar_index", fill_value=np.nan)
    roads_arr = _get_raster_array(spatial_bundle, "dist_roads_m", fill_value=np.nan)
    svc_arr = _get_raster_array(spatial_bundle, "dist_services_m", fill_value=np.nan)
    x_coords = np.asarray(mg["x_coords"], dtype=np.float64)
    y_coords = np.asarray(mg["y_coords"], dtype=np.float64)
    tf = mg["transform"]

    structure_8 = np.ones((3, 3), dtype=np.int32)
    min_pixels = max(1, int(math.ceil(float(min_area_ha) / cell_area_ha)))

    # Try requested min_score first; auto-relax to 60.0 (then 50.0) if fewer than 2 zones qualify
    thresholds = [float(min_score)]
    if float(min_score) > 60.0:
        thresholds.append(60.0)
    if float(min_score) > 50.0:
        thresholds.append(50.0)

    def _scan_zones(
        req_min_px: int,
        score_thresholds: list[float],
        is_fb: bool = False,
        valid_override: np.ndarray | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        eff_valid = valid if valid_override is None else valid_override
        found: list[dict[str, Any]] = []
        used_th = float(score_thresholds[0])
        for thresh in score_thresholds:
            cand_mask = eff_valid & (score_arr >= thresh)
            labeled, num_features = ndimage_label(cand_mask, structure=structure_8)
            zones: list[dict[str, Any]] = []
            if num_features > 0:
                counts = np.bincount(labeled.ravel())
                qualifying_ids = np.where(counts[1:] >= req_min_px)[0] + 1
                for zid in qualifying_ids:
                    zmask = labeled == zid
                    z_scores = score_arr[zmask]
                    area_ha = float(np.sum(zmask)) * cell_area_ha
                    mean_sc = float(np.mean(z_scores))
                    max_sc = float(np.max(z_scores))
                    quality = mean_sc * math.log1p(area_ha * (10.0 if is_fb else 1.0))
                    zones.append(
                        {
                            "zid": int(zid),
                            "zmask": zmask,
                            "area_ha": area_ha,
                            "mean_score": mean_sc,
                            "max_score": max_sc,
                            "quality": quality,
                            "is_small_pocket_fallback": is_fb,
                        }
                    )
            if len(zones) >= 1 or thresh == score_thresholds[-1]:
                found = zones
                used_th = thresh
                if len(zones) >= 1:
                    break
        return found, used_th

    best_zones, used_threshold = _scan_zones(min_pixels, thresholds, is_fb=False)

    if not best_zones and fallback_small_pockets and float(min_area_ha) > float(fallback_min_area_ha):
        fb_min_px = max(1, int(math.ceil(float(fallback_min_area_ha) / cell_area_ha)))
        fb_thresholds = list(thresholds)
        if 35.0 not in fb_thresholds:
            fb_thresholds.append(35.0)
        # Prefer genuinely open pockets away from existing houses/courtyards before falling back to tighter margins
        b_osm_fb = _get_raster_array(spatial_bundle, "existing_buildings_mask", fill_value=0.0) > 0.5
        b_wc_fb = _get_raster_array(spatial_bundle, "builtup_mask", fill_value=0.0) > 0.5
        bldg_courtyard_mask = _buffer_existing_buildings_mask(b_osm_fb | b_wc_fb, res_m=res_m, buffer_m=22.0)
        valid_open_fb = valid & (~bldg_courtyard_mask)
        best_zones, used_threshold = _scan_zones(fb_min_px, fb_thresholds, is_fb=True, valid_override=valid_open_fb)
        if not best_zones:
            best_zones, used_threshold = _scan_zones(fb_min_px, fb_thresholds, is_fb=True, valid_override=valid)

    if not best_zones:
        return []

    best_zones.sort(key=lambda z: z["quality"], reverse=True)
    selected = best_zones[: max(1, int(top_n))]

    to_wgs84 = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True)
    center_e = float(mg["center_e"])
    center_n = float(mg["center_n"])
    forest_arr = _get_raster_array(spatial_bundle, "forest_mask", fill_value=0.0)
    compass_dirs = ("S", "SV", "V", "JV", "J", "JZ", "Z", "SZ")

    def _format_location_hint(e_val: float, n_val: float) -> str:
        de = e_val - center_e
        dn = n_val - center_n
        dist_m = math.hypot(de, dn)
        if dist_m < 250.0:
            return "v središču"
        az_deg = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
        c_idx = int((az_deg + 22.5) // 45.0) % 8
        dist_km = dist_m / 1000.0
        dist_txt = f"{dist_km:.1f}".replace(".", ",")
        return f"{dist_txt} km {compass_dirs[c_idx]} od centra"

    def _safe_mean(arr: np.ndarray, mask: np.ndarray) -> float | None:
        vals = arr[mask]
        vals = vals[np.isfinite(vals)]
        return round(float(np.mean(vals)), 1) if vals.size > 0 else None

    results: list[dict[str, Any]] = []
    for idx, z in enumerate(selected, start=1):
        zmask = z["zmask"]
        rows, cols = np.where(zmask)
        ce = float(np.mean(x_coords[cols]))
        cn = float(np.mean(y_coords[rows]))
        clon, clat = to_wgs84.transform(ce, cn)
        loc_hint = _format_location_hint(ce, cn)
        f_vals = forest_arr[zmask]
        if f_vals.size > 0:
            raw_forest_pct = float(np.mean(np.nan_to_num(f_vals, nan=0.0) > 0.5) * 100.0)
            forest_share_pct = round(min(100.0, max(0.0, raw_forest_pct)), 1)
        else:
            forest_share_pct = 0.0

        min_e = float(np.min(x_coords[cols]) - res_m * 0.5)
        max_e = float(np.max(x_coords[cols]) + res_m * 0.5)
        min_n = float(np.min(y_coords[rows]) - res_m * 0.5)
        max_n = float(np.max(y_coords[rows]) + res_m * 0.5)
        w_lon, s_lat = to_wgs84.transform(min_e, min_n)
        e_lon, n_lat = to_wgs84.transform(max_e, max_n)

        # Extract simplified polygon footprint in WGS84 for Leaflet + Part 4 3D modeling
        poly_geojson: dict[str, Any] | None = None
        try:
            geoms_d96 = [
                shape(geom)
                for geom, val in rasterio_shapes(zmask.astype(np.uint8), mask=zmask, transform=tf)
                if int(val) == 1
            ]
            if geoms_d96:
                merged_d96 = unary_union(geoms_d96).simplify(max(res_m * 0.75, 5.0), preserve_topology=True)
                poly_wgs = shapely_transform(to_wgs84.transform, merged_d96)
                poly_geojson = mapping(poly_wgs)
        except Exception:
            poly_geojson = None

        is_fb = bool(z.get("is_small_pocket_fallback", False))
        results.append(
            {
                "rank": idx,
                "label": f"Manjši dopustni žep #{idx}" if is_fb else f"Kandidatno območje #{idx}",
                "location_hint": loc_hint,
                "forest_share_pct": forest_share_pct,
                "area_ha": round(z["area_ha"], 2),
                "mean_score": round(z["mean_score"], 1),
                "max_score": round(z["max_score"], 1),
                "mean_slope_deg": _safe_mean(slope_arr, zmask),
                "mean_solar_index": _safe_mean(solar_arr, zmask),
                "mean_dist_roads_m": _safe_mean(roads_arr, zmask),
                "mean_dist_services_m": _safe_mean(svc_arr, zmask),
                "centroid_d96": (round(ce, 1), round(cn, 1)),
                "centroid_wgs84": (round(float(clat), 5), round(float(clon), 5)),
                "bbox_d96": [round(min_e, 1), round(min_n, 1), round(max_e, 1), round(max_n, 1)],
                "bbox_wgs84": [round(float(w_lon), 5), round(float(s_lat), 5), round(float(e_lon), 5), round(float(n_lat), 5)],
                "polygon_wgs84": poly_geojson,
                "threshold_used": used_threshold,
                "is_small_pocket_fallback": is_fb,
                "requested_min_area_ha": round(float(min_area_ha), 2),
            }
        )

    return results


# ---------------------------------------------------------------------------
# 4. Full Weighted Linear Combination (WLC) Orchestrator
# ---------------------------------------------------------------------------
NO_CANDIDATE_MESSAGE_SL: str = (
    "Na izbranem območju glede na preverjene prostorske pogoje in zahteve ni bilo mogoče "
    "določiti ustrezne lokacije za načrtovano stanovanjsko naselje."
)

MODE1_LOCKED_CONSTRAINTS: tuple[str, ...] = (
    "exclude_existing_buildings",
    "exclude_water",
    "exclude_flood_zones",
    "exclude_landslide_zones",
)


def run_mcda_analysis(
    spatial_bundle: dict[str, Any],
    weights: dict[str, float] | None = None,
    constraints: dict[str, Any] | None = None,
    *,
    min_area_ha: float = 1.0,
    min_score: float = 70.0,
    top_n: int = 5,
    preset_key: str | None = None,
    mode: str = "compliant",
    building_typology: str = "A",
    permissibility_result: dict[str, Any] | None = None,
    opn_gdf: Any | None = None,
) -> dict[str, Any]:
    """Execute D96/TM Multi-Criteria Suitability Analysis in Mode 1 (compliant) or Mode 2 (evaluate_opn).

    - Mode 1 (``compliant``): Legal permissibility (``M_dopustnost``, ZELENA only for typology A/B/C)
      and locked legal prohibitions are strictly applied BEFORE WLC:
      ``S(x,y) = M_dopustnost(x,y) * M_omejitve(x,y) * sum(w_i * c_i)``.
      All RUMENA / RDEČA / SIVA / prohibited pixels become ``NaN`` and cannot enter candidate selection.
    - Mode 2 (``evaluate_opn``): OPN is strictly NOT an exclusion mask and NOT a criterion.
      Independent MCDA runs on natural, infrastructural, and technical criteria only.
    """
    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    aoi_mask_raw = spatial_bundle.get("aoi_mask")
    aoi_mask = np.asarray(aoi_mask_raw, dtype=bool) if aoi_mask_raw is not None else np.ones((h, w), dtype=bool)
    total_area_ha = max(1e-6, float(np.sum(aoi_mask)) * cell_area_ha)

    eff_mode = "evaluate_opn" if str(mode or "").strip().lower() == "evaluate_opn" else "compliant"
    typo = str(building_typology or "A").strip().upper()
    if typo not in ("A", "B", "C"):
        typo = "A"

    eff_constraints = dict(DEFAULT_CONSTRAINTS)
    if constraints:
        eff_constraints.update(constraints)
    if eff_mode == "compliant":
        # Legal prohibitions CANNOT be disabled in Mode 1
        for lk in MODE1_LOCKED_CONSTRAINTS:
            eff_constraints[lk] = True

    norm_w = normalize_weights(weights)
    criteria = normalize_criteria(spatial_bundle)
    excl_res = build_exclusion_mask(spatial_bundle, constraints=eff_constraints)
    tech_excl_mask = np.asarray(excl_res["exclusion_mask"], dtype=bool) & aoi_mask
    breakdown_rows: list[dict[str, Any]] = list(excl_res["breakdown"])

    # Mode 1: compute / apply strict M_dopustnost (1 ONLY on ZELENA pixels for typology A/B/C)
    perm_res_used: dict[str, Any] | None = None
    if eff_mode == "compliant":
        if permissibility_result is not None:
            perm_res_used = permissibility_result
        else:
            from opn_primerjava import evaluate_permissibility_map

            perm_res_used = evaluate_permissibility_map(
                spatial_bundle,
                opn_gdf=opn_gdf,
                building_typology=typo,
            )
        m_dopustnost = np.asarray(perm_res_used["m_dopustnost"], dtype=bool) & aoi_mask
        m_omejitve = (~tech_excl_mask) & aoi_mask
        combined_valid = m_dopustnost & m_omejitve
        excl_mask = aoi_mask & (~combined_valid)

        # Prepend legal permissibility exclusion reasons to breakdown for full transparency
        perm_cls = np.asarray(perm_res_used["permissibility_class"].values, dtype=np.uint8)
        legal_rows: list[dict[str, Any]] = []
        for cid_p, lbl_p, src_p in (
            (3, f"RDEČA — Pravna prepoved / nedopustna raba za Tip {typo}", "Uradni OPN / pravni režim"),
            (2, "RUMENA — Pogojno dopustno / potrebne dodatne preveritve (izključeno iz samodejne izbire)", "Uradni OPN / pravni režim"),
            (4, "SIVA — Manjkajoči pravni podatki (npr. manjkajoč uradni OPN)", "Manjkajoč uradni OPN / pravni sloj"),
        ):
            px_p = int(np.sum((perm_cls == cid_p) & aoi_mask))
            if px_p > 0:
                a_p = px_p * cell_area_ha
                legal_rows.append(
                    {
                        "key": f"perm_class_{cid_p}",
                        "label_sl": lbl_p,
                        "source_type_sl": src_p,
                        "enabled": True,
                        "locked": True,
                        "pixels": px_p,
                        "area_ha": round(a_p, 2),
                        "pct_aoi": round((a_p / total_area_ha) * 100.0, 1),
                    }
                )
        breakdown_rows = legal_rows + breakdown_rows
    else:
        # Mode 2: OPN is strictly NOT an exclusion mask or criterion
        m_dopustnost = aoi_mask.copy()
        excl_mask = tech_excl_mask

    # Weighted Linear Combination (vectorized float32)
    score = np.zeros((h, w), dtype=np.float32)
    for k in CRITERIA_KEYS:
        score += float(norm_w[k]) * np.asarray(criteria[k].values, dtype=np.float32)
    score = np.clip(score, 0.0, 100.0).astype(np.float32)

    # Strictly remove excluded / non-ZELENA cells (NaN, not just 0) so high solar/roads NEVER override bans
    score_masked = np.where((~aoi_mask) | excl_mask, np.nan, score).astype(np.float32)
    score_zeroed = np.where((~aoi_mask) | excl_mask, 0.0, score).astype(np.float32)

    # 5 Geodetic Suitability Classes (uint8 1..5 inside aoi_mask, 0 = transparent outside)
    cls = np.where(aoi_mask, 1, 0).astype(np.uint8)
    valid = aoi_mask & (~excl_mask) & np.isfinite(score_masked)
    cls = np.where(valid & (score_masked >= 35.0) & (score_masked < 50.0), 2, cls)
    cls = np.where(valid & (score_masked >= 50.0) & (score_masked < 65.0), 3, cls)
    cls = np.where(valid & (score_masked >= 65.0) & (score_masked < 80.0), 4, cls)
    cls = np.where(valid & (score_masked >= 80.0), 5, cls)
    cls = cls.astype(np.uint8)

    # Exact metric class areas in EPSG:3794 strictly inside aoi_mask
    class_areas: list[dict[str, Any]] = []
    for cid in (1, 2, 3, 4, 5):
        px = int(np.sum(cls == cid))
        a_ha = px * cell_area_ha
        a_km2 = a_ha / 100.0
        pct = (a_ha / max(1e-6, total_area_ha)) * 100.0
        spec = SUITABILITY_CLASSES[cid]
        class_areas.append(
            {
                "class_id": cid,
                "label_sl": spec["label_sl"],
                "short_sl": spec["short_sl"],
                "hex": spec["hex"],
                "pixels": px,
                "area_ha": round(a_ha, 2),
                "area_km2": round(a_km2, 4),
                "pct_aoi": round(pct, 2),
            }
        )

    valid_scores = score_masked[np.isfinite(score_masked)]
    mean_score = round(float(np.mean(valid_scores)), 1) if valid_scores.size else 0.0
    max_score = round(float(np.max(valid_scores)), 1) if valid_scores.size else 0.0

    candidates = find_top_candidate_sites(
        score_masked,
        excl_mask | (~aoi_mask),
        spatial_bundle,
        min_area_ha=min_area_ha,
        min_score=min_score,
        top_n=top_n,
    )

    excl_ha_total = round(float(np.sum(excl_mask)) * cell_area_ha, 2)
    excl_pct_total = round((excl_ha_total / total_area_ha) * 100.0, 1)
    excl_da = xr.DataArray(
        np.where(aoi_mask, excl_mask.astype(np.uint8), 0).astype(np.uint8),
        coords={"y": mg["y_coords"], "x": mg["x_coords"]},
        dims=("y", "x"),
        name="exclusion_mask",
    )
    excl_da = excl_da.rio.write_crs("EPSG:3794", inplace=False)
    excl_da = excl_da.rio.write_transform(mg["transform"], inplace=False)

    suit_score_da = make_master_dataarray(
        score_masked,
        mg,
        name="suitability_score",
        units="0-100",
        attrs={"crs": "EPSG:3794", "preset": preset_key or "custom", "mode": eff_mode, "typology": typo},
    )
    suit_class_da = xr.DataArray(
        cls,
        coords={"y": mg["y_coords"], "x": mg["x_coords"]},
        dims=("y", "x"),
        name="suitability_class",
    )
    suit_class_da = suit_class_da.rio.write_crs("EPSG:3794", inplace=False)
    suit_class_da = suit_class_da.rio.write_transform(mg["transform"], inplace=False)

    # Separate already built-up vs undeveloped land for honest Mode 2 reporting
    b_osm = _get_raster_array(spatial_bundle, "existing_buildings_mask", fill_value=0.0) > 0.5
    b_wc = _get_raster_array(spatial_bundle, "builtup_mask", fill_value=0.0) > 0.5
    builtup_ha = round(float(np.sum((b_osm | b_wc) & aoi_mask)) * cell_area_ha, 2)
    undeveloped_ha = round(max(0.0, total_area_ha - builtup_ha), 2)

    c5 = class_areas[4]
    c4 = class_areas[3]
    strict_cands = [c for c in candidates if not c.get("is_small_pocket_fallback")]
    used_small_pocket_fb = bool(candidates and not strict_cands)
    min_ha_str = f"{float(min_area_ha):.2g}".replace(".", ",")
    small_pocket_badge_sl: str | None = (
        f"Žepi pod {min_ha_str} ha — prikazanih Top {len(candidates)} najboljših manjših dopustnih lokacij."
        if used_small_pocket_fb
        else None
    )
    strict_min_area_warning_sl: str | None = (
        f"Noben posamezni strnjen sklop ne dosega zahtevane minimalne površine ({min_ha_str} ha); "
        f"spodaj so kot orientacija označeni Top {len(candidates)} največji/najbolje ocenjeni manjši dopustni žepi (≥ 0,04 ha)."
        if used_small_pocket_fb
        else None
    )
    no_cand_msg = NO_CANDIDATE_MESSAGE_SL if len(candidates) == 0 else None
    zelena_ha = float(((perm_res_used or {}).get("metrics") or {}).get("zelena_ha", 0.0))
    frag_diag_sl: str | None = None
    if eff_mode == "compliant" and len(strict_cands) == 0 and zelena_ha > 0.0:
        frag_diag_sl = (
            f"V občini je sicer {zelena_ha:.1f} ha potencialno dopustnih (zelenih) površin, "
            f"vendar noben posamezni strnjen sklop ne dosega minimalne zahtevane velikosti kandidata ({float(min_area_ha):.1f} ha). "
            "Zmanjšajte drsnik 'Min. površina kandidatnega območja [ha]' ali preverite razpršenost v tabeli spodaj."
        )

    return {
        "mode": eff_mode,
        "building_typology": typo,
        "permissibility_result": perm_res_used,
        "m_dopustnost": m_dopustnost,
        "no_candidate_message": no_cand_msg,
        "fragmentation_diagnostic_sl": frag_diag_sl,
        "used_small_pocket_fallback": used_small_pocket_fb,
        "small_pocket_badge_sl": small_pocket_badge_sl,
        "strict_min_area_warning_sl": strict_min_area_warning_sl,
        "strict_candidate_count": len(strict_cands),
        "min_area_ha": round(float(min_area_ha), 2),
        "suitability_score": suit_score_da,
        "suitability_score_zeroed": score_zeroed,
        "suitability_class": suit_class_da,
        "exclusion_mask": excl_mask,
        "exclusion_da": excl_da,
        "criteria": criteria,
        "weights_normalized": norm_w,
        "weights_pct": {k: round(norm_w[k] * 100.0, 1) for k in CRITERIA_KEYS},
        "constraints_used": eff_constraints,
        "exclusion_breakdown": breakdown_rows,
        "class_areas": class_areas,
        "candidate_sites": candidates,
        "summary": {
            "total_area_ha": round(total_area_ha, 2),
            "builtup_area_ha": builtup_ha,
            "undeveloped_area_ha": undeveloped_ha,
            "class5_ha": c5["area_ha"],
            "class5_pct": c5["pct_aoi"],
            "class4_ha": c4["area_ha"],
            "class4_pct": c4["pct_aoi"],
            "suitable_45_ha": round(c4["area_ha"] + c5["area_ha"], 2),
            "suitable_45_pct": round(c4["pct_aoi"] + c5["pct_aoi"], 2),
            "excluded_ha": excl_ha_total,
            "excluded_pct": excl_pct_total,
            "mean_score": mean_score,
            "max_score": max_score,
            "num_candidates": len(candidates),
            "min_area_ha": float(min_area_ha),
        },
        "preset_key": preset_key or "custom",
    }


# ---------------------------------------------------------------------------
# 5. MCDA Sensitivity Analysis (OAT ±% Weight Perturbations + 4 Scenarios)
# ---------------------------------------------------------------------------
def _perturb_weights_oat(
    base_norm_w: dict[str, float],
    target_key: str,
    delta_frac: float,
) -> dict[str, float]:
    """Perturb one criterion weight by relative ``delta_frac`` (e.g. +0.20 / -0.20) and re-normalize to 1.0."""
    w = dict(base_norm_w)
    new_val = max(0.0, min(0.95, float(w[target_key]) * (1.0 + float(delta_frac))))
    w[target_key] = new_val
    other_keys = [k for k in CRITERIA_KEYS if k != target_key]
    other_sum = sum(float(w[k]) for k in other_keys)
    rem = max(0.0, 1.0 - new_val)
    if other_sum > 1e-9:
        scale = rem / other_sum
        for k in other_keys:
            w[k] = float(w[k]) * scale
    else:
        for k in other_keys:
            w[k] = rem / max(1, len(other_keys))
    return w


def run_mcda_sensitivity_analysis(
    spatial_bundle: dict[str, Any],
    base_weights: dict[str, float] | None = None,
    constraints: dict[str, Any] | None = None,
    base_candidates: list[dict[str, Any]] | None = None,
    *,
    perturbation_pct: float = 20.0,
    criteria_override: dict[str, xr.DataArray] | None = None,
    exclusion_mask_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run vectorized One-At-A-Time (OAT) ±perturbation_pct weight sweeps + 4 planning scenarios (< 1 s).

    Evaluates rank stability of the base Top-5 candidate sites across 18 total scenarios
    (14 OAT runs + 4 built-in planning presets) and quantifies criterion influence on Class 5 area.
    """
    from rasterio.features import rasterize as _rio_rasterize

    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0

    aoi_mask_raw = spatial_bundle.get("aoi_mask")
    aoi_mask = np.asarray(aoi_mask_raw, dtype=bool) if aoi_mask_raw is not None else np.ones((h, w), dtype=bool)

    base_norm_w = normalize_weights(base_weights)
    criteria = criteria_override if criteria_override is not None else normalize_criteria(spatial_bundle)
    if exclusion_mask_override is not None:
        excl_mask = np.asarray(exclusion_mask_override, dtype=bool) & aoi_mask
    else:
        excl_res = build_exclusion_mask(spatial_bundle, constraints=constraints)
        excl_mask = np.asarray(excl_res["exclusion_mask"], dtype=bool) & aoi_mask

    valid_mask = aoi_mask & (~excl_mask)
    valid_flat_idx = np.flatnonzero(valid_mask.ravel())
    n_valid = int(valid_flat_idx.size)

    # Stack 7 criterion rasters on valid pixels ONLY: shape (7, n_valid) -> ultra-fast BLAS matmul!
    crit_mat = np.zeros((len(CRITERIA_KEYS), max(1, n_valid)), dtype=np.float32)
    if n_valid > 0:
        for ci, k in enumerate(CRITERIA_KEYS):
            arr = np.asarray(criteria[k].values, dtype=np.float32).ravel()
            crit_mat[ci, :] = np.nan_to_num(arr[valid_flat_idx], nan=0.0)

    # Compute base run reference
    base_w_vec = np.array([base_norm_w[k] for k in CRITERIA_KEYS], dtype=np.float32)
    base_scores_v = np.clip(base_w_vec @ crit_mat, 0.0, 100.0) if n_valid > 0 else np.zeros(1, dtype=np.float32)
    base_mean_score = float(np.mean(base_scores_v)) if n_valid > 0 else 0.0
    base_class5_ha = float(np.sum(base_scores_v >= 80.0)) * cell_area_ha if n_valid > 0 else 0.0

    # Prepare base candidates list (if not supplied, compute quickly from base scores)
    cands = list(base_candidates or [])[:5]
    if not cands and n_valid > 0:
        full_sc = np.full(h * w, np.nan, dtype=np.float32)
        full_sc[valid_flat_idx] = base_scores_v
        cands = find_top_candidate_sites(
            full_sc.reshape(h, w),
            ~valid_mask,
            spatial_bundle,
            min_area_ha=1.0,
            min_score=70.0,
            top_n=5,
        )

    # Pre-compute each candidate's mean criterion vector (7,) -> O(1) score per scenario!
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    tf = mg["transform"]
    x_coords = np.asarray(mg["x_coords"], dtype=np.float64)
    y_coords = np.asarray(mg["y_coords"], dtype=np.float64)
    cand_crit_means: list[np.ndarray] = []
    for c in cands:
        cmask = None
        if c.get("polygon_wgs84"):
            try:
                g_d96 = shapely_transform(to_d96, shape(c["polygon_wgs84"]))
                cmask = (
                    _rio_rasterize(
                        [(g_d96, 1)],
                        out_shape=(h, w),
                        transform=tf,
                        fill=0,
                        dtype=np.uint8,
                        all_touched=True,
                    )
                    > 0
                ) & valid_mask
            except Exception:
                cmask = None
        if cmask is None or not np.any(cmask):
            # Bbox fallback
            bb = c.get("bbox_d96")
            if bb and len(bb) == 4:
                cmask = (
                    ((y_coords[:, None] >= bb[1]) & (y_coords[:, None] <= bb[3]))
                    & ((x_coords[None, :] >= bb[0]) & (x_coords[None, :] <= bb[2]))
                    & valid_mask
                )
        vec = np.zeros(len(CRITERIA_KEYS), dtype=np.float32)
        if cmask is not None and np.any(cmask):
            for ci, k in enumerate(CRITERIA_KEYS):
                vals = np.asarray(criteria[k].values, dtype=np.float32)[cmask]
                fin = vals[np.isfinite(vals)]
                vec[ci] = float(np.mean(fin)) if fin.size > 0 else 50.0
        else:
            vec[:] = float(c.get("mean_score", 70.0))
        cand_crit_means.append(vec)

    cand_mat = np.vstack(cand_crit_means) if cand_crit_means else np.zeros((0, len(CRITERIA_KEYS)), dtype=np.float32)
    n_cands = len(cands)

    # Assemble all 18 scenarios: 14 OAT (±perturbation_pct%) + 4 built-in planning scenarios
    delta_f = max(0.05, min(0.50, float(perturbation_pct) / 100.0))
    pct_int = int(round(delta_f * 100.0))
    scenarios: list[dict[str, Any]] = []
    for k in CRITERIA_KEYS:
        lbl = CRITERIA_META[k]["short_sl"]
        scenarios.append(
            {
                "id": f"oat_{k}_plus",
                "label_sl": f"{lbl} +{pct_int}%",
                "type": "oat_plus",
                "criterion_key": k,
                "weights": _perturb_weights_oat(base_norm_w, k, +delta_f),
            }
        )
        scenarios.append(
            {
                "id": f"oat_{k}_minus",
                "label_sl": f"{lbl} -{pct_int}%",
                "type": "oat_minus",
                "criterion_key": k,
                "weights": _perturb_weights_oat(base_norm_w, k, -delta_f),
            }
        )
    for pkey, pspec in MCDA_PRESETS.items():
        scenarios.append(
            {
                "id": f"preset_{pkey}",
                "label_sl": f"Scenarij: {pspec['short_sl']}",
                "type": "preset",
                "criterion_key": None,
                "weights": normalize_weights(pspec["weights"]),
            }
        )

    # Vectorized evaluation across all 18 scenarios
    w_matrix = np.array([[sc["weights"][k] for k in CRITERIA_KEYS] for sc in scenarios], dtype=np.float32)  # (18, 7)
    all_scores_v = np.clip(w_matrix @ crit_mat, 0.0, 100.0) if n_valid > 0 else np.zeros((len(scenarios), 1), dtype=np.float32)
    cand_scores_mat = np.clip(w_matrix @ cand_mat.T, 0.0, 100.0) if n_cands > 0 else np.zeros((len(scenarios), 0), dtype=np.float32)

    scenario_runs: list[dict[str, Any]] = []
    ranks_per_cand: list[list[int]] = [[] for _ in range(n_cands)]
    scores_per_cand: list[list[float]] = [[] for _ in range(n_cands)]
    oat_lookup: dict[tuple[str, str], dict[str, float]] = {}

    for s_idx, sc in enumerate(scenarios):
        sc_vals = all_scores_v[s_idx]
        m_sc = float(np.mean(sc_vals)) if n_valid > 0 else 0.0
        c5_ha = float(np.sum(sc_vals >= 80.0)) * cell_area_ha if n_valid > 0 else 0.0

        # Rank base candidates (1 = highest score)
        run_ranks: list[int] = []
        if n_cands > 0:
            c_sc = cand_scores_mat[s_idx]
            order = np.argsort(-c_sc, kind="stable")
            rk_arr = np.empty(n_cands, dtype=int)
            for pos, orig_i in enumerate(order, start=1):
                rk_arr[int(orig_i)] = pos
            run_ranks = [int(r) for r in rk_arr]
            for ci in range(n_cands):
                ranks_per_cand[ci].append(run_ranks[ci])
                scores_per_cand[ci].append(round(float(c_sc[ci]), 1))

        scenario_runs.append(
            {
                "scenario_id": sc["id"],
                "label_sl": sc["label_sl"],
                "type": sc["type"],
                "mean_score": round(m_sc, 2),
                "class5_ha": round(c5_ha, 2),
                "ranks": run_ranks,
            }
        )
        if sc["criterion_key"] is not None:
            oat_lookup[(sc["criterion_key"], sc["type"])] = {"mean_score": m_sc, "class5_ha": c5_ha}

    # Candidate stability summary table
    candidate_stability: list[dict[str, Any]] = []
    for ci, c in enumerate(cands):
        rks = ranks_per_cand[ci]
        scs = scores_per_cand[ci]
        avg_rk = float(np.mean(rks)) if rks else float(ci + 1)
        min_rk = int(np.min(rks)) if rks else (ci + 1)
        max_rk = int(np.max(rks)) if rks else (ci + 1)
        pct_first = float(np.mean([r == 1 for r in rks]) * 100.0) if rks else 0.0
        sc_min = float(np.min(scs)) if scs else float(c.get("mean_score", 0.0))
        sc_max = float(np.max(scs)) if scs else float(c.get("mean_score", 0.0))
        rk_span = max_rk - min_rk
        if rk_span == 0:
            stab_lbl = "Visoka"
        elif rk_span == 1:
            stab_lbl = "Zmerna"
        else:
            stab_lbl = "Občutljiva"

        loc_h = c.get("location_hint") or ""
        cand_name = f"#{c['rank']} ({loc_h})" if loc_h else f"#{c['rank']}"
        candidate_stability.append(
            {
                "Kandidat": cand_name,
                "Osnovni rang": int(c["rank"]),
                "Povp. rang": round(avg_rk, 2),
                "Min–Maks rang": f"{min_rk}–{max_rk}",
                "Delež na 1. mestu [%]": round(pct_first, 1),
                "Razpon ocene (min–maks)": f"{sc_min:.1f}–{sc_max:.1f}",
                "Ocena stabilnosti": stab_lbl,
            }
        )

    top1_stability_pct = round(
        float(np.mean([r == 1 for r in ranks_per_cand[0]]) * 100.0) if (n_cands > 0 and ranks_per_cand[0]) else 0.0,
        1,
    )

    # Tornado sensitivity by criterion (OAT +20% vs -20%)
    sensitivity_by_criterion: list[dict[str, Any]] = []
    for k in CRITERIA_KEYS:
        p_info = oat_lookup.get((k, "oat_plus"), {"mean_score": base_mean_score, "class5_ha": base_class5_ha})
        m_info = oat_lookup.get((k, "oat_minus"), {"mean_score": base_mean_score, "class5_ha": base_class5_ha})
        d_score = abs(p_info["mean_score"] - m_info["mean_score"])
        d_ha = abs(p_info["class5_ha"] - m_info["class5_ha"])
        sensitivity_by_criterion.append(
            {
                "criterion_key": k,
                "label_sl": CRITERIA_META[k]["short_sl"],
                "score_plus": round(p_info["mean_score"], 2),
                "score_minus": round(m_info["mean_score"], 2),
                "delta_score": round(d_score, 2),
                "class5_ha_plus": round(p_info["class5_ha"], 2),
                "class5_ha_minus": round(m_info["class5_ha"], 2),
                "delta_class5_ha": round(d_ha, 2),
                "signed_delta_ha_plus": round(p_info["class5_ha"] - base_class5_ha, 2),
                "signed_delta_ha_minus": round(m_info["class5_ha"] - base_class5_ha, 2),
            }
        )
    sensitivity_by_criterion.sort(key=lambda r: (r["delta_class5_ha"], r["delta_score"]), reverse=True)
    most_influential = sensitivity_by_criterion[0] if sensitivity_by_criterion else None

    c5_all = [r["class5_ha"] for r in scenario_runs]
    c5_range = (round(min(c5_all), 1), round(max(c5_all), 1)) if c5_all else (0.0, 0.0)

    return {
        "n_scenarios": len(scenario_runs),
        "perturbation_pct": float(perturbation_pct),
        "base_mean_score": round(base_mean_score, 2),
        "base_class5_ha": round(base_class5_ha, 2),
        "top1_stability_pct": top1_stability_pct,
        "most_influential_criterion": most_influential,
        "class5_area_range_ha": c5_range,
        "candidate_stability": candidate_stability,
        "sensitivity_by_criterion": sensitivity_by_criterion,
        "scenario_runs": scenario_runs,
        "candidate_labels": [r["Kandidat"] for r in candidate_stability],
    }
