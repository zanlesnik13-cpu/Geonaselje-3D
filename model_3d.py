"""
model_3d.py — Interactive 3D Terrain, Existing Buildings & 3-Concept Residential Settlement Engine.

Operates in Slovenian D96/TM (EPSG:3794) for exact metric layout, cut-and-fill earthworks,
and ~46°N solar self-shading geometry, projecting cleanly to WGS84 for key-free 3D web viewing:
1. ``generate_settlement_concepts``: Parametric layout of Concepts A (Detached Houses),
   B (Row Houses), and C (Multi-Family Villa Blocks) strictly inside the candidate polygon.
2. ``evaluate_settlement_concepts``: Quantitative comparison (FZ, FI, FZP %, cut/fill m³,
   winter/equinox/summer solar unshaded %, composite 0–100 score).
3. ``build_pydeck_3d_scene``: Key-free PyDeck 3D urban map with live sun shadows & OSM context.
4. ``build_plotly_3d_terrain_scene``: True 3D DEM relief surface + 3D extruded buildings (Mesh3d).
5. ``export_concept_geojson`` & ``build_full_technical_report_md``: Complete Parts 1–4 report export.
"""

from __future__ import annotations

import json
import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
from pyproj import Transformer
from shapely.affinity import rotate as shapely_rotate
from shapely.affinity import translate as shapely_translate
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import transform as shapely_transform, unary_union

from geodezija_crs import EPSG_D96TM, EPSG_WGS84

# ---------------------------------------------------------------------------
# Concept Definitions & Solar Ephemeris for Slovenia (~46°N)
# ---------------------------------------------------------------------------
CONCEPT_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "key": "A",
        "name_sl": "Zasnova A — Prostostoječe enodružinske hiše",
        "short_sl": "🏠 Zasnova A (Hiše)",
        "density_label": "Nizka gostota",
        "hex": "#0F766E",
        "rgb": [15, 118, 110, 230],
        "b_w": 10.0,
        "b_d": 12.0,
        "height_m": 7.5,
        "floors": 2,
        "units_per_bldg": 1,
        "btp_per_bldg": 190.0,
    },
    "B": {
        "key": "B",
        "name_sl": "Zasnova B — Vrstne hiše",
        "short_sl": "🏘️ Zasnova B (Vrstne)",
        "density_label": "Srednja gostota",
        "hex": "#2563EB",
        "rgb": [37, 99, 235, 230],
        "b_w": 6.5,
        "b_d": 11.5,
        "height_m": 8.0,
        "floors": 2,
        "units_per_bldg": 1,
        "btp_per_bldg": 140.0,
    },
    "C": {
        "key": "C",
        "name_sl": "Zasnova C — Manjši večstanovanjski objekti (Vila bloki)",
        "short_sl": "🏢 Zasnova C (Vila bloki)",
        "density_label": "Kompaktna urbana zasnova",
        "hex": "#D97706",
        "rgb": [217, 119, 6, 230],
        "b_w": 18.0,
        "b_d": 14.0,
        "height_m": 12.5,
        "floors": 4,
        "units_per_bldg": 9,
        "btp_per_bldg": 850.0,
    },
}

SEASON_SPECS: dict[str, dict[str, Any]] = {
    "winter": {"label_sl": "❄️ Zima (21. 12.)", "decl_deg": -23.44, "daylight_h": 8.5},
    "equinox": {"label_sl": "🌤️ Enakonočje (21. 3.)", "decl_deg": 0.0, "daylight_h": 12.0},
    "summer": {"label_sl": "☀️ Poletje (21. 6.)", "decl_deg": 23.44, "daylight_h": 15.5},
}

# Key-free MapLibre raster style for Esri World Imagery (no Mapbox token needed)
_ESRI_SATELLITE_STYLE: dict[str, Any] = {
    "version": 8,
    "sources": {
        "esri-sat": {
            "type": "raster",
            "tiles": [
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            ],
            "tileSize": 256,
            "attribution": "Esri World Imagery",
        }
    },
    "layers": [{"id": "esri-sat-layer", "type": "raster", "source": "esri-sat"}],
}

_CARTO_LIGHT_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"


# ---------------------------------------------------------------------------
# Solar Position & Raster Sampling Helpers
# ---------------------------------------------------------------------------
def compute_sun_position(season: str = "winter", hour: float = 12.0, lat_deg: float = 46.0) -> tuple[float, float]:
    """Return ``(altitude_deg, azimuth_deg_clockwise_from_N)`` at ~46°N for a given season and solar hour."""
    spec = SEASON_SPECS.get(season, SEASON_SPECS["winter"])
    decl = math.radians(float(spec["decl_deg"]))
    lat = math.radians(float(lat_deg))
    ha = math.radians((float(hour) - 12.0) * 15.0)

    sin_alt = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    sin_alt = max(-1.0, min(1.0, sin_alt))
    alt_rad = math.asin(sin_alt)
    alt_deg = math.degrees(alt_rad)

    cos_az = (math.sin(decl) - math.sin(lat) * sin_alt) / max(1e-6, math.cos(lat) * math.cos(alt_rad))
    cos_az = max(-1.0, min(1.0, cos_az))
    az_deg = math.degrees(math.acos(cos_az))
    if hour > 12.0:
        az_deg = 360.0 - az_deg
    return round(alt_deg, 2), round(az_deg, 2)


def _sample_raster_at_en(arr: np.ndarray, master_grid: dict[str, Any], e: float, n: float, fallback: float = 0.0) -> float:
    x0 = float(master_grid["bbox_3794"][0])
    y_max = float(master_grid["bbox_3794"][3])
    res = float(master_grid["resolution_m"])
    col = int(round((e - x0) / res - 0.5))
    row = int(round((y_max - n) / res - 0.5))
    h, w = arr.shape
    col = max(0, min(w - 1, col))
    row = max(0, min(h - 1, row))
    val = float(arr[row, col])
    return val if math.isfinite(val) else fallback


def _sample_building_terrain(
    poly_d96: Polygon,
    elev_arr: np.ndarray,
    slope_arr: np.ndarray,
    solar_arr: np.ndarray,
    master_grid: dict[str, Any],
) -> tuple[float, float, float, float]:
    """Sample DEM elevation, slope, solar index, and cut-and-fill volume [m³] under a building footprint."""
    coords = list(poly_d96.exterior.coords)[:-1]
    c = poly_d96.centroid
    sample_pts = [(float(c.x), float(c.y))] + [(float(x), float(y)) for x, y in coords]
    # Add edge midpoints for smoother pad volume integration
    for i in range(len(coords)):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % len(coords)]
        sample_pts.append(((x1 + x2) * 0.5, (y1 + y2) * 0.5))

    elevs = [_sample_raster_at_en(elev_arr, master_grid, ex, ny, 150.0) for ex, ny in sample_pts]
    slopes = [_sample_raster_at_en(slope_arr, master_grid, ex, ny, 3.0) for ex, ny in sample_pts]
    solars = [_sample_raster_at_en(solar_arr, master_grid, ex, ny, 75.0) for ex, ny in sample_pts]

    mean_elev = float(np.mean(elevs))
    mean_slope = float(np.mean(slopes))
    mean_solar = float(np.mean(solars))
    mean_abs_dz = float(np.mean([abs(z - mean_elev) for z in elevs]))
    # Balanced cut-and-fill volume for leveling the building pad to mean_elev
    cut_fill_m3 = 0.5 * mean_abs_dz * float(poly_d96.area)
    return round(mean_elev, 2), round(mean_slope, 2), round(mean_solar, 1), round(cut_fill_m3, 1)


def _extract_site_polygon_d96(site_info: dict[str, Any] | None, master_grid: dict[str, Any]) -> Polygon:
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    if site_info and site_info.get("polygon_wgs84"):
        try:
            geom_wgs = shape(site_info["polygon_wgs84"])
            geom_d96 = shapely_transform(to_d96, geom_wgs)
            if not geom_d96.is_valid:
                geom_d96 = geom_d96.buffer(0)
            if geom_d96.geom_type == "MultiPolygon":
                geom_d96 = max(geom_d96.geoms, key=lambda g: g.area)
            if geom_d96.area >= 2500.0:
                return geom_d96
        except Exception:
            pass

    if site_info and site_info.get("centroid_d96"):
        ce, cn = float(site_info["centroid_d96"][0]), float(site_info["centroid_d96"][1])
    else:
        ce, cn = float(master_grid["center_e"]), float(master_grid["center_n"])
    return box(ce - 75.0, cn - 75.0, ce + 75.0, cn + 75.0)


def _poly_to_wgs84_ring(poly_d96: Polygon, to_wgs: Any) -> list[list[float]]:
    pw = shapely_transform(to_wgs, poly_d96)
    return [[round(float(x), 6), round(float(y), 6)] for x, y in pw.exterior.coords]


# ---------------------------------------------------------------------------
# 1. Parametric Settlement Layout Generator (Concepts A, B, C in EPSG:3794)
# ---------------------------------------------------------------------------
def _place_concept_buildings(
    site_poly: Polygon,
    concept_key: str,
    rot_deg: float,
    *,
    setback_m: float = 4.0,
) -> tuple[list[Polygon], list[Polygon], float]:
    """Place non-overlapping building footprints and internal access roads strictly inside ``site_poly``."""
    spec = CONCEPT_SPECS[concept_key]
    bw = float(spec["b_w"])
    bd = float(spec["b_d"])
    origin = site_poly.centroid

    # Rotate site into local solar/contour frame where X = along-row, Y = North-South row spacing
    site_local = shapely_rotate(site_poly, -rot_deg, origin=origin, use_radians=False)
    buildable_local = site_local.buffer(-setback_m)
    if buildable_local.is_empty or buildable_local.area < 400.0:
        buildable_local = site_local.buffer(-1.0)
    if buildable_local.is_empty:
        buildable_local = site_local

    minx, miny, maxx, maxy = buildable_local.bounds
    buildings_local: list[Polygon] = []
    roads_local: list[Polygon] = []
    road_length_m = 0.0

    if concept_key == "A":
        # Detached houses: 10x12 m, 20 m along-row pitch, 28 m row-to-row pitch + 6 m road
        step_x, step_y = 20.0, 28.0
        y = miny + bd * 0.5
        row_idx = 0
        while y + bd * 0.5 <= maxy + 1e-6:
            row_placed = False
            x = minx + bw * 0.5
            while x + bw * 0.5 <= maxx + 1e-6:
                cand = box(x - bw * 0.5, y - bd * 0.5, x + bw * 0.5, y + bd * 0.5)
                if buildable_local.contains(cand) and not any(cand.intersects(b) for b in buildings_local):
                    buildings_local.append(cand)
                    row_placed = True
                x += step_x
            if row_placed and (y + bd * 0.5 + 8.0 <= maxy):
                rc = box(minx, y + bd * 0.5 + 2.0, maxx, y + bd * 0.5 + 8.0).intersection(site_local.buffer(-2.0))
                if not rc.is_empty and rc.area > 30.0:
                    if rc.geom_type == "Polygon":
                        roads_local.append(rc)
                    elif rc.geom_type == "MultiPolygon":
                        roads_local.extend(list(rc.geoms))
                    road_length_m += rc.area / 6.0
            y += step_y
            row_idx += 1

    elif concept_key == "B":
        # Row houses: strips of 4 attached 6.5x11.5 m units with 8 m gap between strips, 29 m row spacing
        step_y = 29.0
        y = miny + bd * 0.5
        while y + bd * 0.5 <= maxy + 1e-6:
            row_placed = False
            x = minx
            while x + bw <= maxx + 1e-6:
                # Try placing a strip of up to 4 units
                strip_units = 0
                for u in range(4):
                    ux = x + u * bw
                    cand = box(ux, y - bd * 0.5, ux + bw, y + bd * 0.5)
                    if buildable_local.contains(cand) and not any(cand.intersects(b.buffer(-0.05)) for b in buildings_local):
                        buildings_local.append(cand)
                        strip_units += 1
                        row_placed = True
                x += (max(1, strip_units) * bw) + 8.0
            if row_placed and (y + bd * 0.5 + 8.0 <= maxy):
                rc = box(minx, y + bd * 0.5 + 2.0, maxx, y + bd * 0.5 + 8.0).intersection(site_local.buffer(-2.0))
                if not rc.is_empty and rc.area > 30.0:
                    if rc.geom_type == "Polygon":
                        roads_local.append(rc)
                    elif rc.geom_type == "MultiPolygon":
                        roads_local.extend(list(rc.geoms))
                    road_length_m += rc.area / 6.0
            y += step_y

    else:
        # Concept C: Compact 3-4 story villa blocks (18x14 m), generous spacing >= 1.8*H (~23 m) -> step_x=34, step_y=36
        step_x, step_y = 34.0, 36.0
        y = miny + bd * 0.5
        while y + bd * 0.5 <= maxy + 1e-6:
            row_placed = False
            x = minx + bw * 0.5
            while x + bw * 0.5 <= maxx + 1e-6:
                cand = box(x - bw * 0.5, y - bd * 0.5, x + bw * 0.5, y + bd * 0.5)
                if buildable_local.contains(cand) and not any(cand.intersects(b) for b in buildings_local):
                    buildings_local.append(cand)
                    row_placed = True
                x += step_x
            if row_placed and (y + bd * 0.5 + 8.5 <= maxy):
                rc = box(minx, y + bd * 0.5 + 2.5, maxx, y + bd * 0.5 + 8.5).intersection(site_local.buffer(-2.0))
                if not rc.is_empty and rc.area > 30.0:
                    if rc.geom_type == "Polygon":
                        roads_local.append(rc)
                    elif rc.geom_type == "MultiPolygon":
                        roads_local.extend(list(rc.geoms))
                    road_length_m += rc.area / 6.0
            y += step_y

    # Graceful fallback for compact sites: ensure at least 1 building centered in the site
    if not buildings_local:
        cx, cy = origin.x, origin.y
        cand = box(cx - bw * 0.5, cy - bd * 0.5, cx + bw * 0.5, cy + bd * 0.5)
        buildings_local.append(cand)

    # Rotate back to EPSG:3794
    buildings_d96 = [shapely_rotate(b, rot_deg, origin=origin, use_radians=False) for b in buildings_local]
    roads_d96 = [shapely_rotate(r, rot_deg, origin=origin, use_radians=False) for r in roads_local if r.geom_type == "Polygon"]
    return buildings_d96, roads_d96, round(road_length_m, 1)


def generate_settlement_concepts(
    site_info: dict[str, Any] | None,
    spatial_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Generate Concepts A, B, and C strictly inside the candidate site polygon in EPSG:3794 + WGS84."""
    mg = spatial_bundle["master_grid"]
    rasters = spatial_bundle.get("rasters") or {}
    elev_arr = np.asarray(rasters["elevation_m"].values, dtype=np.float32)
    slope_arr = np.asarray(rasters["slope_deg"].values, dtype=np.float32)
    solar_arr = np.asarray(rasters["solar_index"].values, dtype=np.float32)
    aspect_arr = (
        np.asarray(rasters["aspect_deg"].values, dtype=np.float32)
        if "aspect_deg" in rasters
        else np.full_like(elev_arr, 180.0)
    )

    site_poly = _extract_site_polygon_d96(site_info, mg)
    site_area_m2 = float(site_poly.area)
    c = site_poly.centroid

    # Align rows along optimal solar/contour orientation
    site_slope = _sample_raster_at_en(slope_arr, mg, c.x, c.y, 2.0)
    site_aspect = _sample_raster_at_en(aspect_arr, mg, c.x, c.y, 180.0)
    if site_slope > 4.0:
        # Rotate gently to follow terrain contours while staying within ±35° of South
        raw_rot = ((site_aspect - 180.0 + 180.0) % 360.0) - 180.0
        rot_deg = max(-35.0, min(35.0, raw_rot * 0.6))
    else:
        rot_deg = 0.0

    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    site_ring_wgs = _poly_to_wgs84_ring(site_poly, to_wgs)
    clon, clat = to_wgs(c.x, c.y)

    # Filter nearby existing OSM buildings within ~350 m of site centroid
    existing_ctx: list[dict[str, Any]] = []
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    for b in (spatial_bundle.get("vectors") or {}).get("buildings", []):
        ring = b.get("polygon_wgs84")
        if not ring or len(ring) < 3:
            continue
        bx, by = to_d96(ring[0][0], ring[0][1])
        if math.hypot(bx - c.x, by - c.y) <= 380.0:
            existing_ctx.append(
                {
                    "polygon": [[float(pt[0]), float(pt[1])] for pt in ring],
                    "height_m": float(b.get("height_m", 8.0)),
                    "label": f"Obstoječa stavba ({b.get('building_type', 'OSM')})",
                }
            )

    concepts: dict[str, dict[str, Any]] = {}
    for ckey in ("A", "B", "C"):
        spec = CONCEPT_SPECS[ckey]
        bldgs_d96, roads_d96, road_len_m = _place_concept_buildings(site_poly, ckey, rot_deg)

        proposed_buildings: list[dict[str, Any]] = []
        for idx, bp in enumerate(bldgs_d96, start=1):
            base_z, slp, sol, cf_m3 = _sample_building_terrain(bp, elev_arr, slope_arr, solar_arr, mg)
            proposed_buildings.append(
                {
                    "id": f"{ckey}_{idx}",
                    "poly_d96": bp,
                    "polygon_wgs84": _poly_to_wgs84_ring(bp, to_wgs),
                    "height_m": float(spec["height_m"]),
                    "floors": int(spec["floors"]),
                    "units": int(spec["units_per_bldg"]),
                    "btp_m2": float(spec["btp_per_bldg"]),
                    "footprint_m2": round(float(bp.area), 1),
                    "base_elev_m": base_z,
                    "slope_deg": slp,
                    "solar_index": sol,
                    "cut_fill_m3": cf_m3,
                    "solar_unshaded_pct": 100.0,  # populated by evaluate_settlement_concepts
                }
            )

        road_area_m2 = float(sum(r.area for r in roads_d96))
        proposed_roads = [
            {"poly_d96": r, "polygon_wgs84": _poly_to_wgs84_ring(r, to_wgs), "area_m2": round(float(r.area), 1)}
            for r in roads_d96
        ]

        # Contiguous green space = site minus buildings and roads
        occupied = unary_union(bldgs_d96 + roads_d96) if (bldgs_d96 or roads_d96) else None
        green_geom = site_poly.difference(occupied) if occupied is not None else site_poly
        green_polys_d96: list[Polygon] = []
        if not green_geom.is_empty:
            if green_geom.geom_type == "Polygon":
                green_polys_d96 = [green_geom]
            elif green_geom.geom_type == "MultiPolygon":
                green_polys_d96 = [g for g in green_geom.geoms if g.area > 20.0]

        green_area_m2 = float(sum(g.area for g in green_polys_d96))
        proposed_green = [
            {"poly_d96": g, "polygon_wgs84": _poly_to_wgs84_ring(g, to_wgs), "area_m2": round(float(g.area), 1)}
            for g in green_polys_d96
        ]

        concepts[ckey] = {
            "key": ckey,
            "spec": spec,
            "proposed_buildings": proposed_buildings,
            "proposed_roads": proposed_roads,
            "proposed_green_spaces": proposed_green,
            "road_length_m": road_len_m,
            "road_area_m2": round(road_area_m2, 1),
            "green_area_m2": round(green_area_m2, 1),
            "site_area_m2": round(site_area_m2, 1),
            "orientation_deg": round(rot_deg, 1),
        }

    return {
        "concepts": concepts,
        "site_poly_d96": site_poly,
        "site_ring_wgs84": site_ring_wgs,
        "site_area_m2": round(site_area_m2, 1),
        "site_area_ha": round(site_area_m2 / 10000.0, 2),
        "centroid_d96": (round(float(c.x), 1), round(float(c.y), 1)),
        "centroid_wgs84": (round(float(clat), 5), round(float(clon), 5)),
        "existing_buildings": existing_ctx,
        "site_label": (site_info or {}).get("label", "Izbrano kandidatno območje"),
    }


# ---------------------------------------------------------------------------
# 2. Quantitative Concept Evaluation (Solar Self-Shading, Cut/Fill, FZ/FI/FZP)
# ---------------------------------------------------------------------------
def _project_shadow_polygon(poly_d96: Polygon, height_m: float, alt_deg: float, az_deg: float) -> Polygon | None:
    if alt_deg <= 2.0:
        return None
    length_m = min(60.0, float(height_m) / math.tan(math.radians(alt_deg)))
    # Shadow falls opposite to the sun azimuth
    opp_rad = math.radians((az_deg + 180.0) % 360.0)
    dx = length_m * math.sin(opp_rad)
    dy = length_m * math.cos(opp_rad)
    shifted = shapely_translate(poly_d96, xoff=dx, yoff=dy)
    return unary_union([poly_d96, shifted]).convex_hull.difference(poly_d96)


def evaluate_settlement_concepts(
    gen_bundle: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    season: str = "winter",
    hour: float = 12.0,
) -> dict[str, Any]:
    """Evaluate Concepts A, B, and C across solar self-shading, terrain earthworks, and land-use efficiency."""
    lat_deg = float(spatial_bundle["master_grid"]["center_lat"])
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    site_area_m2 = max(1.0, float(gen_bundle["site_area_m2"]))
    site_area_ha = site_area_m2 / 10000.0
    daylight_h = float(SEASON_SPECS.get(season, SEASON_SPECS["winter"])["daylight_h"])

    # Sun positions for morning (09:00), noon (12:00), afternoon (15:00) + selected display hour
    sample_hours = (9.0, 12.0, 15.0)
    sun_samples = [compute_sun_position(season, hr, lat_deg) for hr in sample_hours]
    disp_alt, disp_az = compute_sun_position(season, hour, lat_deg)

    evaluations: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for ckey in ("A", "B", "C"):
        concept = gen_bundle["concepts"][ckey]
        bldgs = concept["proposed_buildings"]
        n_b = len(bldgs)
        n_units = sum(int(b["units"]) for b in bldgs)
        total_fp = sum(float(b["footprint_m2"]) for b in bldgs)
        total_btp = sum(float(b["btp_m2"]) for b in bldgs)
        fz = total_fp / site_area_m2
        fi = total_btp / site_area_m2
        fzp_pct = (float(concept["green_area_m2"]) / site_area_m2) * 100.0
        road_area_pct = (float(concept["road_area_m2"]) / site_area_m2) * 100.0
        density_u_ha = n_units / max(0.01, site_area_ha)

        slopes = [float(b["slope_deg"]) for b in bldgs]
        mean_slope = float(np.mean(slopes)) if slopes else 0.0
        max_slope = float(np.max(slopes)) if slopes else 0.0
        total_cf = float(sum(float(b["cut_fill_m3"]) for b in bldgs))
        cf_per_unit = total_cf / max(1, n_units)
        mean_terrain_solar = float(np.mean([float(b["solar_index"]) for b in bldgs])) if bldgs else 70.0

        # Solar self-shading evaluation across 09:00, 12:00, 15:00
        per_bldg_unshaded: list[float] = []
        all_polys = [b["poly_d96"] for b in bldgs]
        all_heights = [float(b["height_m"]) for b in bldgs]

        shadow_sets = []
        for alt_d, az_d in sun_samples:
            sh_list = [_project_shadow_polygon(p, h, alt_d, az_d) for p, h in zip(all_polys, all_heights)]
            shadow_sets.append(sh_list)

        for i, bp in enumerate(all_polys):
            unshaded_hits = 0.0
            for sh_list in shadow_sets:
                shaded = False
                for j, sh in enumerate(sh_list):
                    if j == i or sh is None or sh.is_empty:
                        continue
                    # Attached row-house units share blank E/W party walls; only non-touching buildings shade S facades
                    if all_polys[j].touches(bp):
                        continue
                    if sh.intersects(bp) and sh.intersection(bp).area > 1.5:
                        shaded = True
                        break
                if not shaded:
                    unshaded_hits += 1.0
            pct_unsh = (unshaded_hits / len(shadow_sets)) * 100.0
            bldgs[i]["solar_unshaded_pct"] = round(pct_unsh, 1)
            per_bldg_unshaded.append(pct_unsh)

        unshaded_pct = float(np.mean(per_bldg_unshaded)) if per_bldg_unshaded else 100.0
        direct_sun_h = round(daylight_h * (unshaded_pct / 100.0) * (0.7 + 0.3 * (mean_terrain_solar / 100.0)), 1)

        # Display shadow polygons at requested (season, hour)
        disp_shadows_wgs: list[dict[str, Any]] = []
        for p, h in zip(all_polys, all_heights):
            sh = _project_shadow_polygon(p, h, disp_alt, disp_az)
            if sh is not None and not sh.is_empty and sh.geom_type == "Polygon":
                disp_shadows_wgs.append({"polygon": _poly_to_wgs84_ring(sh, to_wgs)})

        # Normalized sub-scores (0–100) for composite comparison
        solar_score = float(np.clip(0.65 * unshaded_pct + 0.35 * mean_terrain_solar, 0.0, 100.0))
        # Lower cut/fill per unit and lower slope -> higher relief adaptation score
        relief_score = float(np.clip(100.0 - mean_slope * 3.5 - min(40.0, cf_per_unit * 0.45), 15.0, 100.0))
        # Land-use efficiency balances FZP green space, housing density, and compact roads
        green_score = float(np.clip((fzp_pct / 75.0) * 100.0, 20.0, 100.0))
        density_score = float(np.clip(35.0 + min(65.0, density_u_ha * 1.4), 35.0, 100.0))
        landuse_score = float(np.clip(0.55 * green_score + 0.45 * density_score - road_area_pct * 0.3, 15.0, 100.0))

        composite_score = round(0.35 * solar_score + 0.30 * relief_score + 0.35 * landuse_score, 1)

        ev = {
            "key": ckey,
            "name_sl": concept["spec"]["name_sl"],
            "short_sl": concept["spec"]["short_sl"],
            "n_buildings": n_b,
            "n_units": n_units,
            "total_btp_m2": round(total_btp, 0),
            "density_units_per_ha": round(density_u_ha, 1),
            "fz": round(fz, 3),
            "fi": round(fi, 2),
            "fzp_pct": round(fzp_pct, 1),
            "road_length_m": concept["road_length_m"],
            "road_area_pct": round(road_area_pct, 1),
            "mean_building_slope_deg": round(mean_slope, 1),
            "max_building_slope_deg": round(max_slope, 1),
            "total_cut_fill_m3": round(total_cf, 0),
            "cut_fill_per_unit_m3": round(cf_per_unit, 1),
            "unshaded_pct": round(unshaded_pct, 1),
            "direct_sun_hours": direct_sun_h,
            "mean_terrain_solar": round(mean_terrain_solar, 1),
            "solar_score": round(solar_score, 1),
            "relief_score": round(relief_score, 1),
            "landuse_score": round(landuse_score, 1),
            "green_score": round(green_score, 1),
            "composite_score": composite_score,
            "shadows_wgs84": disp_shadows_wgs,
            "sun_alt_deg": disp_alt,
            "sun_az_deg": disp_az,
        }
        evaluations[ckey] = ev
        rows.append(
            {
                "Zasnova": concept["spec"]["short_sl"],
                "Stavbe": n_b,
                "Stanovanja": n_units,
                "BTP [m²]": int(round(total_btp)),
                "Gostota [stan./ha]": ev["density_units_per_ha"],
                "FZ": ev["fz"],
                "FI": ev["fi"],
                "FZP [%]": ev["fzp_pct"],
                "Ceste [m]": ev["road_length_m"],
                "Povp. naklon [°]": ev["mean_building_slope_deg"],
                "Izkop/Nasip [m³]": int(round(total_cf)),
                "Osončenost [%]": ev["unshaded_pct"],
                "Skupna ocena": composite_score,
            }
        )

    best_key = max(evaluations.keys(), key=lambda k: evaluations[k]["composite_score"])
    best_ev = evaluations[best_key]
    reason_sl = (
        f"Na podlagi uravnotežene ocene osončenosti ({best_ev['unshaded_pct']:.0f} % nezasenčenih fasad), "
        f"prilagojenosti reliefu ({best_ev['cut_fill_per_unit_m3']:.1f} m³ zemeljskih del/stanovanje) "
        f"in deleža zelenih površin ({best_ev['fzp_pct']:.1f} % FZP) dosega najvišjo skupno oceno "
        f"**{best_ev['name_sl']}** ({best_ev['composite_score']:.1f} / 100)."
    )

    return {
        "evaluations": evaluations,
        "comparison_df": pd.DataFrame(rows),
        "recommended_key": best_key,
        "recommended_reason_sl": reason_sl,
        "season": season,
        "hour": float(hour),
        "sun_alt_deg": disp_alt,
        "sun_az_deg": disp_az,
    }


# ---------------------------------------------------------------------------
# 3. Renderer 1: Key-Free PyDeck 3D Urban Map (Satellite / Light + Shadows)
# ---------------------------------------------------------------------------
def build_pydeck_3d_scene(
    gen_bundle: dict[str, Any],
    eval_bundle: dict[str, Any],
    concept_key: str = "A",
    *,
    basemap_mode: str = "satellite",
) -> pdk.Deck:
    """Build a key-free PyDeck 3D urban scene with extruded buildings, live sun shadows, roads, parks, and OSM context."""
    concept = gen_bundle["concepts"][concept_key]
    ev = eval_bundle["evaluations"][concept_key]
    clat, clon = gen_bundle["centroid_wgs84"]
    color_rgb = concept["spec"]["rgb"]

    layers: list[pdk.Layer] = []

    if basemap_mode == "satellite":
        layers.append(
            pdk.Layer(
                "TileLayer",
                data="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                min_zoom=0,
                max_zoom=19,
                tile_size=256,
            )
        )

    # 1. Site boundary
    layers.append(
        pdk.Layer(
            "PolygonLayer",
            data=[{"polygon": gen_bundle["site_ring_wgs84"], "tooltip": f"Območje zasnove ({gen_bundle['site_area_ha']:.2f} ha)"}],
            get_polygon="polygon",
            get_fill_color=[15, 118, 110, 22],
            get_line_color=[15, 118, 110, 220],
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=False,
        )
    )

    # 2. Green parks
    if concept["proposed_green_spaces"]:
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=[{"polygon": g["polygon_wgs84"]} for g in concept["proposed_green_spaces"]],
                get_polygon="polygon",
                get_fill_color=[34, 197, 94, 70],
                stroked=False,
                filled=True,
                pickable=False,
            )
        )

    # 3. Proposed internal roads
    if concept["proposed_roads"]:
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=[{"polygon": r["polygon_wgs84"]} for r in concept["proposed_roads"]],
                get_polygon="polygon",
                get_fill_color=[71, 85, 105, 195],
                stroked=False,
                filled=True,
                pickable=False,
            )
        )

    # 4. Live sun shadow footprints
    if ev.get("shadows_wgs84"):
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=ev["shadows_wgs84"],
                get_polygon="polygon",
                get_fill_color=[15, 23, 42, 95],
                stroked=False,
                filled=True,
                pickable=False,
            )
        )

    # 5. Surrounding existing OSM buildings (context)
    if gen_bundle.get("existing_buildings"):
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=gen_bundle["existing_buildings"],
                get_polygon="polygon",
                get_elevation="height_m",
                extruded=True,
                wireframe=False,
                get_fill_color=[203, 213, 225, 200],
                get_line_color=[100, 116, 139, 180],
                pickable=False,
            )
        )

    # 6. Proposed 3D buildings (extruded, interactive hover tooltip)
    bldg_records = [
        {
            "polygon": b["polygon_wgs84"],
            "height_m": b["height_m"],
            "id": b["id"],
            "floors": b["floors"],
            "units": b["units"],
            "slope_deg": b["slope_deg"],
            "solar_unshaded_pct": b["solar_unshaded_pct"],
            "cut_fill_m3": b["cut_fill_m3"],
        }
        for b in concept["proposed_buildings"]
    ]
    layers.append(
        pdk.Layer(
            "PolygonLayer",
            data=bldg_records,
            get_polygon="polygon",
            get_elevation="height_m",
            extruded=True,
            wireframe=True,
            get_fill_color=color_rgb,
            get_line_color=[255, 255, 255, 200],
            pickable=True,
            auto_highlight=True,
        )
    )

    view_state = pdk.ViewState(
        latitude=float(clat),
        longitude=float(clon),
        zoom=16.2,
        pitch=52,
        bearing=-25,
    )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_provider="carto",
        map_style="light",
        tooltip={
            "html": (
                "<b>Objekt {id}</b><br/>"
                "Etažnost: {floors} et. · Višina: {height_m} m<br/>"
                "Stanovanja: {units} · Naklon: {slope_deg}°<br/>"
                "Nezasenčenost: {solar_unshaded_pct} % · Izkop/nasip: {cut_fill_m3} m³"
            ),
            "style": {"backgroundColor": "#0F172A", "color": "#FFFFFF", "fontSize": "12px", "borderRadius": "6px"},
        },
    )


# ---------------------------------------------------------------------------
# 4. Renderer 2: Plotly True 3D Relief Surface + 3D Extruded Buildings (Mesh3d)
# ---------------------------------------------------------------------------
def _build_extruded_boxes_mesh(
    buildings: list[dict[str, Any]],
    ce: float,
    cn: float,
    color_hex: str,
    name: str,
) -> go.Mesh3d | None:
    """Batch all extruded rectangular/polygonal buildings into a single fast Plotly Mesh3d trace."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    ii: list[int] = []
    jj: list[int] = []
    kk: list[int] = []

    for b in buildings:
        coords = list(b["poly_d96"].exterior.coords)[:-1]
        if len(coords) < 3:
            continue
        z0 = float(b["base_elev_m"]) - 1.0  # slight foundation embed into sloped DEM
        z1 = float(b["base_elev_m"]) + float(b["height_m"])
        n = len(coords)
        base_idx = len(xs)

        for x, y in coords:
            xs.append(float(x) - ce)
            ys.append(float(y) - cn)
            zs.append(z0)
        for x, y in coords:
            xs.append(float(x) - ce)
            ys.append(float(y) - cn)
            zs.append(z1)

        # Side walls
        for m in range(n):
            nxt = (m + 1) % n
            b0, b1 = base_idx + m, base_idx + nxt
            t0, t1 = base_idx + n + m, base_idx + n + nxt
            ii.extend([b0, b0])
            jj.extend([b1, t1])
            kk.extend([t1, t0])

        # Roof cap (fan triangulation for convex footprints)
        for m in range(1, n - 1):
            ii.append(base_idx + n)
            jj.append(base_idx + n + m)
            kk.append(base_idx + n + m + 1)

    if not xs:
        return None

    return go.Mesh3d(
        x=xs,
        y=ys,
        z=zs,
        i=ii,
        j=jj,
        k=kk,
        color=color_hex,
        opacity=0.95,
        flatshading=True,
        name=name,
        lighting=dict(ambient=0.55, diffuse=0.8, specular=0.2, roughness=0.7),
    )


def build_plotly_3d_terrain_scene(
    gen_bundle: dict[str, Any],
    spatial_bundle: dict[str, Any],
    concept_key: str = "A",
    *,
    mcda_result: dict[str, Any] | None = None,
    color_by: str = "elevation",
    z_exag: float = 1.5,
) -> go.Figure:
    """Build a true 3D Plotly DEM terrain surface (~500 m × 500 m) with 3D extruded buildings directly on real elevations."""
    mg = spatial_bundle["master_grid"]
    ce, cn = gen_bundle["centroid_d96"]
    x_coords = np.asarray(mg["x_coords"], dtype=np.float64)
    y_coords = np.asarray(mg["y_coords"], dtype=np.float64)
    elev_full = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)

    half_span = 260.0
    col_idx = np.where((x_coords >= ce - half_span) & (x_coords <= ce + half_span))[0]
    row_idx = np.where((y_coords >= cn - half_span) & (y_coords <= cn + half_span))[0]
    if col_idx.size < 4:
        col_idx = np.arange(elev_full.shape[1])
    if row_idx.size < 4:
        row_idx = np.arange(elev_full.shape[0])

    # Downsample cleanly to <= 75x75 for silky 60 fps orbiting
    step_r = max(1, int(math.ceil(row_idx.size / 75.0)))
    step_c = max(1, int(math.ceil(col_idx.size / 75.0)))
    r_sub = row_idx[::step_r]
    c_sub = col_idx[::step_c]

    X = x_coords[c_sub] - ce
    Y = y_coords[r_sub] - cn
    Z = elev_full[np.ix_(r_sub, c_sub)]
    z_med = float(np.nanmedian(Z)) if np.any(np.isfinite(Z)) else 100.0
    Z = np.where(np.isfinite(Z), Z, z_med)

    if color_by == "suitability" and mcda_result is not None:
        sc_full = np.asarray(mcda_result["suitability_score_zeroed"], dtype=np.float32)
        surf_color = sc_full[np.ix_(r_sub, c_sub)]
        colorscale = "YlGnBu"
        cbar_title = "MCDA (0–100)"
    else:
        surf_color = Z
        colorscale = "Earth"
        cbar_title = "Višina [m]"

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            surfacecolor=surf_color,
            colorscale=colorscale,
            opacity=0.92,
            showscale=True,
            colorbar=dict(title=cbar_title, len=0.55, thickness=14),
            name="Teren (DMR D96/TM)",
        )
    )

    concept = gen_bundle["concepts"][concept_key]
    mesh = _build_extruded_boxes_mesh(
        concept["proposed_buildings"],
        ce,
        cn,
        concept["spec"]["hex"],
        concept["spec"]["short_sl"],
    )
    if mesh is not None:
        fig.add_trace(mesh)

    # Drape site boundary outline onto DEM
    site_coords = list(gen_bundle["site_poly_d96"].exterior.coords)
    bx = [float(p[0]) - ce for p in site_coords]
    by = [float(p[1]) - cn for p in site_coords]
    bz = [_sample_raster_at_en(elev_full, mg, float(p[0]), float(p[1]), z_med) + 0.8 for p in site_coords]
    fig.add_trace(
        go.Scatter3d(
            x=bx,
            y=by,
            z=bz,
            mode="lines",
            line=dict(color="#0F766E", width=4),
            name="Meja kandidatnega območja",
        )
    )

    xy_span = max(float(X[-1] - X[0]), float(abs(Y[0] - Y[-1])), 100.0)
    z_span = max(float(np.max(Z) - np.min(Z)) + 18.0, 25.0)
    z_ratio = max(0.15, min(1.2, (z_span / xy_span) * float(z_exag)))

    fig.update_layout(
        height=540,
        margin=dict(l=0, r=0, t=28, b=0),
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", y=1.01, x=0.01),
        scene=dict(
            xaxis=dict(title="ΔE (D96/TM) [m]", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            yaxis=dict(title="ΔN (D96/TM) [m]", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            zaxis=dict(title="Nadmorska višina [m]", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=z_ratio),
            camera=dict(eye=dict(x=1.35, y=-1.45, z=0.85)),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. GeoJSON Export & Full Parts 1–4 Technical Report Synthesis
# ---------------------------------------------------------------------------
def export_concept_geojson(gen_bundle: dict[str, Any], concept_key: str = "A") -> bytes:
    """Export proposed buildings, roads, green spaces, and site boundary as WGS84 GeoJSON bytes."""
    concept = gen_bundle["concepts"][concept_key]
    features: list[dict[str, Any]] = [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [gen_bundle["site_ring_wgs84"]]},
            "properties": {"layer": "site_boundary", "area_ha": gen_bundle["site_area_ha"]},
        }
    ]
    for b in concept["proposed_buildings"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [b["polygon_wgs84"]]},
                "properties": {
                    "layer": "proposed_building",
                    "concept": concept_key,
                    "id": b["id"],
                    "height_m": b["height_m"],
                    "floors": b["floors"],
                    "units": b["units"],
                    "btp_m2": b["btp_m2"],
                    "base_elev_m": b["base_elev_m"],
                    "slope_deg": b["slope_deg"],
                    "cut_fill_m3": b["cut_fill_m3"],
                    "solar_unshaded_pct": b["solar_unshaded_pct"],
                },
            }
        )
    for r in concept["proposed_roads"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [r["polygon_wgs84"]]},
                "properties": {"layer": "proposed_road", "area_m2": r["area_m2"]},
            }
        )
    for g in concept["proposed_green_spaces"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [g["polygon_wgs84"]]},
                "properties": {"layer": "proposed_green", "area_m2": g["area_m2"]},
            }
        )
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2).encode("utf-8")


def build_full_technical_report_md(
    spatial_bundle: dict[str, Any],
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_gen: dict[str, Any] | None = None,
    model_3d_eval: dict[str, Any] | None = None,
) -> str:
    """Synthesize Parts 1–4 into a clean, report-ready Slovenian Markdown document."""
    mg = spatial_bundle["master_grid"]
    st = spatial_bundle.get("stats") or {}
    lines = [
        f"# GeoNaselje 3D — Celovito tehnično poročilo ({mg['municipality_label']})",
        f"*Datum izdelave: {date.today().isoformat()} · Koordinatni sistem: D96/TM (EPSG:3794) · Mreža: {mg['resolution_m']:.0f} m*",
        "",
        "## 1. Območje analize in prostorski podatki",
        f"- **Občina / lokacija:** {mg['municipality_label']} ({mg['mode_label_sl']})",
        f"- **Površina območja:** {st.get('area_ha', 0):.1f} ha",
        f"- **Model reliefa (DMR):** {spatial_bundle.get('dem_source')}",
        f"- **Povprečni naklon:** {st.get('slope_mean_deg', 0):.1f}° · **Povprečna osončenost:** {st.get('solar_mean', 0):.1f}/100",
        f"- **Poplavna nevarnost:** {spatial_bundle.get('flood_provenance')} · **Plazljivost:** {spatial_bundle.get('landslide_provenance')}",
        "",
    ]

    if mcda_result:
        s = mcda_result["summary"]
        lines.extend(
            [
                "## 2. Večkriterijska analiza primernosti (MCDA)",
                f"- **Najprimernejše (Razred 5, ≥80):** {s['class5_ha']:.1f} ha ({s['class5_pct']:.1f} %)",
                f"- **Zelo primerno (Razred 4, 65–80):** {s['class4_ha']:.1f} ha ({s['class4_pct']:.1f} %)",
                f"- **Izključeno (trde omejitve):** {s['excluded_ha']:.1f} ha ({s['excluded_pct']:.1f} %)",
                f"- **Povprečna ocena primernosti:** {s['mean_score']:.1f} / 100",
                "",
            ]
        )
        if mcda_result.get("candidate_sites"):
            lines.append("### Top kandidatna območja")
            for c in mcda_result["candidate_sites"][:5]:
                lines.append(
                    f"- **{c['label']}:** {c['area_ha']:.2f} ha, ocena {c['mean_score']:.1f}/100, "
                    f"naklon {c.get('mean_slope_deg')}°, osončenost {c.get('mean_solar_index')}/100"
                )
            lines.append("")

    if opn_result:
        m = opn_result["metrics"]
        lines.extend(
            [
                "## 3. Primerjava z občinskim prostorskim načrtom (OPN)",
                f"- **Vir OPN:** {opn_result['opn_source_label']}",
                f"- **Skladno (OPN + Model):** {m['concordant_ha']:.1f} ha (potrjenost OPN: {m['opn_validated_pct']:.1f} %)",
                f"- **Neizkoriščen potencial:** {m['potential_ha']:.1f} ha",
                f"- **Konflikt / odstopanje:** {m['conflict_ha']:.1f} ha",
                f"- **Indeks prekrivanja (IoU):** {m['jaccard_iou_pct']:.1f} %",
                "",
            ]
        )

    if model_3d_gen and model_3d_eval:
        lines.extend(
            [
                f"## 4. 3D zasnova stanovanjskega naselja ({model_3d_gen['site_label']}, {model_3d_gen['site_area_ha']:.2f} ha)",
                f"- **Sezona senčenja:** {SEASON_SPECS.get(model_3d_eval['season'], {}).get('label_sl', model_3d_eval['season'])}",
                "",
                "| Zasnova | Stanovanja | BTP [m²] | FZ | FI | FZP [%] | Izkop/Nasip [m³] | Osončenost [%] | Skupna ocena |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ck in ("A", "B", "C"):
            ev = model_3d_eval["evaluations"][ck]
            lines.append(
                f"| {ev['name_sl']} | {ev['n_units']} | {ev['total_btp_m2']:.0f} | {ev['fz']:.3f} | "
                f"{ev['fi']:.2f} | {ev['fzp_pct']:.1f} | {ev['total_cut_fill_m3']:.0f} | "
                f"{ev['unshaded_pct']:.1f} | **{ev['composite_score']:.1f}** |"
            )
        lines.extend(["", f"**Priporočilo:** {model_3d_eval['recommended_reason_sl']}", ""])

    return "\n".join(lines)
