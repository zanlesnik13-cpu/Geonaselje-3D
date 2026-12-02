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
from scipy.ndimage import label as ndimage_label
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
        "rgba": (148, 163, 184, 175),
    },
    2: {
        "label_sl": "2 — Slabo primerno (35–50)",
        "short_sl": "Slabo primerno",
        "hex": "#F97316",
        "rgba": (249, 115, 22, 205),
    },
    3: {
        "label_sl": "3 — Zmerno primerno (50–65)",
        "short_sl": "Zmerno primerno",
        "hex": "#FACC15",
        "rgba": (250, 204, 21, 210),
    },
    4: {
        "label_sl": "4 — Zelo primerno (65–80)",
        "short_sl": "Zelo primerno",
        "hex": "#34D399",
        "rgba": (52, 211, 153, 220),
    },
    5: {
        "label_sl": "5 — Najprimernejše (≥ 80)",
        "short_sl": "Najprimernejše",
        "hex": "#0F766E",
        "rgba": (15, 118, 110, 235),
    },
}

SUITABILITY_CLASS_RGBA_MAP: dict[int, tuple[int, int, int, int]] = {
    k: v["rgba"] for k, v in SUITABILITY_CLASSES.items()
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

    return {
        "slope": make_master_dataarray(slope_score, mg, name="crit_slope", units="0-100"),
        "solar": make_master_dataarray(solar_score, mg, name="crit_solar", units="0-100"),
        "roads": make_master_dataarray(roads_score, mg, name="crit_roads", units="0-100"),
        "services": make_master_dataarray(services_score, mg, name="crit_services", units="0-100"),
        "utilities": make_master_dataarray(utilities_score, mg, name="crit_utilities", units="0-100"),
        "landcover": make_master_dataarray(landcover_score, mg, name="crit_landcover", units="0-100"),
        "hazards": make_master_dataarray(hazards_score, mg, name="crit_hazards", units="0-100"),
    }


# ---------------------------------------------------------------------------
# 2. Hard Exclusion Constraints Mask & Breakdown
# ---------------------------------------------------------------------------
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

    # Individual boolean layers
    b_osm = _get_raster_array(spatial_bundle, "existing_buildings_mask", fill_value=0.0) > 0.5
    b_wc = _get_raster_array(spatial_bundle, "builtup_mask", fill_value=0.0) > 0.5
    mask_buildings = b_osm | b_wc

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

    specs = (
        ("exclude_existing_buildings", "Obstoječe stavbe in pozidava", bool(cfg.get("exclude_existing_buildings", True)), mask_buildings),
        ("exclude_water", "Vodne površine (+15 m priobalni pas)", bool(cfg.get("exclude_water", True)), mask_water),
        ("exclude_flood_zones", "Poplavna območja (visoka nevarnost)", bool(cfg.get("exclude_flood_zones", True)), mask_flood),
        ("exclude_landslide_zones", "Plazljiva območja (visoka nevarnost)", bool(cfg.get("exclude_landslide_zones", True)), mask_landslide),
        ("exclude_steep_slopes", f"Strma pobočja (naklon > {max_slope:.0f}°)", bool(cfg.get("exclude_steep_slopes", True)), mask_steep),
        ("exclude_forest", "Varstvo gozdov (izključitev gozda)", bool(cfg.get("exclude_forest", False)), mask_forest),
    )

    combined = np.zeros((h, w), dtype=bool)
    breakdown: list[dict[str, Any]] = []
    for key, label_sl, enabled, layer_mask in specs:
        px_count = int(np.sum(layer_mask)) if enabled else 0
        area_ha = px_count * cell_area_ha
        pct = (area_ha / total_area_ha) * 100.0
        if enabled:
            combined |= layer_mask
        breakdown.append(
            {
                "key": key,
                "label_sl": label_sl,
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
) -> list[dict[str, Any]]:
    """Detect and rank contiguous Top-N candidate development sites with D96/TM & WGS84 geometry."""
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

    best_zones: list[dict[str, Any]] = []
    used_threshold = float(min_score)

    for thresh in thresholds:
        cand_mask = valid & (score_arr >= thresh)
        labeled, num_features = ndimage_label(cand_mask, structure=structure_8)
        zones: list[dict[str, Any]] = []
        if num_features > 0:
            counts = np.bincount(labeled.ravel())
            qualifying_ids = np.where(counts[1:] >= min_pixels)[0] + 1
            for zid in qualifying_ids:
                zmask = labeled == zid
                z_scores = score_arr[zmask]
                area_ha = float(np.sum(zmask)) * cell_area_ha
                mean_sc = float(np.mean(z_scores))
                max_sc = float(np.max(z_scores))
                quality = mean_sc * math.log1p(area_ha)
                zones.append(
                    {
                        "zid": int(zid),
                        "zmask": zmask,
                        "area_ha": area_ha,
                        "mean_score": mean_sc,
                        "max_score": max_sc,
                        "quality": quality,
                    }
                )
        if len(zones) >= 1 or thresh == thresholds[-1]:
            best_zones = zones
            used_threshold = thresh
            if len(zones) >= 1:
                break

    if not best_zones:
        return []

    best_zones.sort(key=lambda z: z["quality"], reverse=True)
    selected = best_zones[: max(1, int(top_n))]

    to_wgs84 = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True)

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

        results.append(
            {
                "rank": idx,
                "label": f"Kandidatno območje #{idx}",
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
            }
        )

    return results


# ---------------------------------------------------------------------------
# 4. Full Weighted Linear Combination (WLC) Orchestrator
# ---------------------------------------------------------------------------
def run_mcda_analysis(
    spatial_bundle: dict[str, Any],
    weights: dict[str, float] | None = None,
    constraints: dict[str, Any] | None = None,
    *,
    min_area_ha: float = 1.0,
    min_score: float = 70.0,
    top_n: int = 5,
    preset_key: str | None = None,
) -> dict[str, Any]:
    """Execute full D96/TM Multi-Criteria Suitability Analysis (WLC + Exclusions + Top-N Candidate Sites)."""
    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    total_area_ha = h * w * cell_area_ha

    norm_w = normalize_weights(weights)
    criteria = normalize_criteria(spatial_bundle)
    excl_res = build_exclusion_mask(spatial_bundle, constraints=constraints)
    excl_mask = excl_res["exclusion_mask"]

    # Weighted Linear Combination (vectorized float32)
    score = np.zeros((h, w), dtype=np.float32)
    for k in CRITERIA_KEYS:
        score += float(norm_w[k]) * np.asarray(criteria[k].values, dtype=np.float32)
    score = np.clip(score, 0.0, 100.0).astype(np.float32)

    # Strictly enforce hard exclusion mask -> NaN in continuous raster, Class 1 in classified raster
    score_masked = np.where(excl_mask, np.nan, score).astype(np.float32)
    score_zeroed = np.where(excl_mask, 0.0, score).astype(np.float32)

    # 5 Geodetic Suitability Classes (uint8 1..5)
    cls = np.ones((h, w), dtype=np.uint8)
    valid = (~excl_mask) & np.isfinite(score_masked)
    cls = np.where(valid & (score_masked >= 35.0) & (score_masked < 50.0), 2, cls)
    cls = np.where(valid & (score_masked >= 50.0) & (score_masked < 65.0), 3, cls)
    cls = np.where(valid & (score_masked >= 65.0) & (score_masked < 80.0), 4, cls)
    cls = np.where(valid & (score_masked >= 80.0), 5, cls)
    cls = cls.astype(np.uint8)

    # Exact metric class areas in EPSG:3794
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
        excl_mask,
        spatial_bundle,
        min_area_ha=min_area_ha,
        min_score=min_score,
        top_n=top_n,
    )

    suit_score_da = make_master_dataarray(
        score_masked,
        mg,
        name="suitability_score",
        units="0-100",
        attrs={"crs": "EPSG:3794", "preset": preset_key or "custom"},
    )
    suit_class_da = xr.DataArray(
        cls,
        coords={"y": mg["y_coords"], "x": mg["x_coords"]},
        dims=("y", "x"),
        name="suitability_class",
    )
    suit_class_da = suit_class_da.rio.write_crs("EPSG:3794", inplace=False)
    suit_class_da = suit_class_da.rio.write_transform(mg["transform"], inplace=False)

    c5 = class_areas[4]
    c4 = class_areas[3]

    return {
        "suitability_score": suit_score_da,
        "suitability_score_zeroed": score_zeroed,
        "suitability_class": suit_class_da,
        "exclusion_mask": excl_mask,
        "exclusion_da": excl_res["exclusion_da"],
        "criteria": criteria,
        "weights_normalized": norm_w,
        "weights_pct": {k: round(norm_w[k] * 100.0, 1) for k in CRITERIA_KEYS},
        "constraints_used": excl_res["constraints_used"],
        "exclusion_breakdown": excl_res["breakdown"],
        "class_areas": class_areas,
        "candidate_sites": candidates,
        "summary": {
            "total_area_ha": round(total_area_ha, 2),
            "class5_ha": c5["area_ha"],
            "class5_pct": c5["pct_aoi"],
            "class4_ha": c4["area_ha"],
            "class4_pct": c4["pct_aoi"],
            "suitable_45_ha": round(c4["area_ha"] + c5["area_ha"], 2),
            "suitable_45_pct": round(c4["pct_aoi"] + c5["pct_aoi"], 2),
            "excluded_ha": excl_res["total_excluded_ha"],
            "excluded_pct": excl_res["total_excluded_pct"],
            "mean_score": mean_score,
            "max_score": max_score,
            "num_candidates": len(candidates),
            "min_area_ha": float(min_area_ha),
        },
        "preset_key": preset_key or "custom",
    }
