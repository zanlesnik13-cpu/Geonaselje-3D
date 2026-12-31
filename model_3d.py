"""
model_3d.py — Interactive 3D Terrain, Existing Buildings & Parametric 3-Concept Settlement Engine.

Operates strictly in Slovenian D96/TM (EPSG:3794) for exact metric layout, parametric urban
controls (target units, floors, setbacks, spacing, parking, min green FZP), hourly astronomical
solar insolation (neighbor shadows + DEM horizon shading), separate cut/fill earthwork balance,
and 2D geodetic terrain cross-sections, projecting cleanly to WGS84 for key-free 3D web viewing:
1. ``SettlementDesignParams`` & ``generate_settlement_concepts``: Parametric layout of Concepts
   A (Detached Houses), B (Row Houses), and C (Multi-Family Villa Blocks) strictly inside an
   MCDA candidate site, user-drawn polygon, or imported cadastral parcel.
2. ``compute_cut_fill_balance``: Separate cut (m³), fill (m³), and net material balance (cut - fill)
   on a 2 m interpolated DEM sub-grid under every building working bench.
3. ``compute_hourly_solar_insolation``: True hourly astronomical solar path (06:00–19:00) with
   STRtree-indexed neighbor shadows (proposed + existing OSM buildings) and DEM horizon checks.
4. ``evaluate_settlement_concepts``: Quantitative comparison across A, B, and C.
5. ``build_pydeck_3d_scene`` & ``build_plotly_3d_terrain_scene``: Key-free 3D viewers.
6. ``build_terrain_cross_section_figure`` & ``build_hourly_solar_curve_figure``: Thesis-ready 2D charts.
7. ``export_concept_geojson`` & ``build_full_technical_report_md``: Complete Parts 1–4 report export.
"""

from __future__ import annotations

import io
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import folium
from folium.plugins import Fullscreen
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import pydeck as pdk
import requests
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from shapely.affinity import rotate as shapely_rotate
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box, mapping, shape
from shapely.geometry.polygon import orient as shapely_orient
from shapely.ops import transform as shapely_transform, unary_union
from shapely.prepared import prep as shapely_prep
from shapely.strtree import STRtree

from geodezija_crs import EPSG_D96TM, EPSG_WGS84
from map_overlay import GURS_KN_LAYERS, GURS_WMS_ENDPOINT

try:
    import streamlit as st
    _st_cache_data = st.cache_data
except Exception:
    def _st_cache_data(*_args: Any, **_kwargs: Any):  # type: ignore[misc]
        def _dec(fn: Any) -> Any:
            return fn
        return _dec

# ---------------------------------------------------------------------------
# Concept Definitions, LoD / Roof Specs, Parametric Controls & Solar Ephemeris
# ---------------------------------------------------------------------------
LOD_LEVEL_SPECS: dict[str, dict[str, str]] = {
    "LoD 0": {"label_sl": "LoD 0 (Tlorisi)", "desc_sl": "2D tlorisne projekcije na terenu"},
    "LoD 1": {"label_sl": "LoD 1 (Kvadri)", "desc_sl": "Ekstrudirani prizmatični volumni z ravno streho"},
    "LoD 2": {"label_sl": "LoD 2 (Strehe)", "desc_sl": "Arhitekturne strešne oblike (dvokapnica, štirikapnica, atika)"},
}

ROOF_TYPE_LABELS_SL: dict[str, str] = {
    "gable": "Dvokapnica",
    "hip": "Štirikapnica",
    "shed": "Enokapnica",
    "flat_parapet": "Ravna streha z atiko",
}

TOPOLOGY_RULE_META: dict[str, dict[str, str]] = {
    "overlap": {"label_sl": "Prekrivanje stavb", "short_sl": "Prekrivanje"},
    "spacing_setback": {"label_sl": "Minimalni odmiki", "short_sl": "Odmiki"},
    "road_access": {"label_sl": "Dostop do ceste", "short_sl": "Dostop do ceste"},
    "terrain_fit": {"label_sl": "Pravilna lega na terenu", "short_sl": "Lega na terenu"},
    "within_boundary": {"label_sl": "Znotraj območja gradnje", "short_sl": "Znotraj območja"},
}

CONCEPT_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "key": "A",
        "name_sl": "Zasnova A — Prostostoječe enodružinske hiše",
        "short_sl": "🏠 Zasnova A (Hiše)",
        "typology_sl": "Prostostoječa hiša",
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
        "typology_sl": "Vrstna hiša",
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
        "typology_sl": "Večstanovanjski objekt (vila blok)",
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

FLOORS_OVERRIDE_SPECS: dict[str, dict[str, Any]] = {
    "auto": {"label_sl": "Avtomatsko po zasnovi", "floors": None, "height_m": None},
    "P": {"label_sl": "P (1 etaža, 4,0 m)", "floors": 1, "height_m": 4.0},
    "P+1": {"label_sl": "P+1 (2 etaži, 7,5 m)", "floors": 2, "height_m": 7.5},
    "P+2": {"label_sl": "P+2 (3 etaže, 10,5 m)", "floors": 3, "height_m": 10.5},
    "P+3": {"label_sl": "P+3 (4 etaže, 13,5 m)", "floors": 4, "height_m": 13.5},
}

PAD_STRATEGY_SPECS: dict[str, dict[str, str]] = {
    "balanced": {"label_sl": "Uravnotežen plato (srednja kota)"},
    "cut_to_min": {"label_sl": "Vkop na spodnjo koto"},
    "fill_to_max": {"label_sl": "Nasip na zgornjo koto"},
}

SEASON_SPECS: dict[str, dict[str, Any]] = {
    "winter": {"label_sl": "❄️ Zima (21. 12.)", "decl_deg": -23.44, "daylight_h": 8.5},
    "equinox": {"label_sl": "🌤️ Enakonočje (21. 3.)", "decl_deg": 0.0, "daylight_h": 12.0},
    "summer": {"label_sl": "☀️ Poletje (21. 6.)", "decl_deg": 23.44, "daylight_h": 15.5},
}

HYPOTHETICAL_MODE2_WARNING_SL: str = (
    "Raziskovalni scenarij. Prikazana pozidava je hipotetična in ne predstavlja potrditve "
    "dopustnosti gradnje po veljavnih prostorskih aktih."
)

COMPLIANCE_DISCLAIMER_SL: str = (
    "Opozorilo: Prikazana tabela skladnosti predstavlja izključno informativno prostorsko preveritev na podlagi "
    "razpoložljivih slojev in evidentiranih PIP; NE nadomešča uradne lokacijske informacije, projektnih pogojev, "
    "obveznih mnenj/soglasij nosilcev urejanja prostora ali gradbenega dovoljenja."
)

COMPLIANCE_STATUS_SPECS: dict[str, dict[str, str]] = {
    "Izpolnjeno": {"hex": "#16A34A", "bg": "#ECFDF5", "fg": "#065F46", "icon": "🟢"},
    "Neizpolnjeno": {"hex": "#DC2626", "bg": "#FEF2F2", "fg": "#991B1B", "icon": "🔴"},
    "Pogojno": {"hex": "#CA8A04", "bg": "#FEFCE8", "fg": "#854D0E", "icon": "🟡"},
    "Ni bilo mogoče preveriti": {"hex": "#64748B", "bg": "#F1F5F9", "fg": "#334155", "icon": "⚪"},
}


def _floors_key_from_int(n_floors: int) -> str:
    n = max(1, min(4, int(n_floors)))
    return {1: "P", 2: "P+1", 3: "P+2", 4: "P+3"}[n]


@dataclass
class SettlementDesignParams:
    """Realistic Slovenian urban-planning parameters and hard sanity caps for 3D settlement design."""

    target_units: int = 40
    max_site_area_ha: float = 2.5
    floors_override: str = "auto"
    min_building_spacing_m: float = 8.0
    min_boundary_setback_m: float = 4.0
    parking_per_unit: float = 1.5
    underground_parking_for_blocks: bool = True
    min_green_pct: float = 35.0
    pad_strategy: str = "balanced"
    is_custom_polygon: bool = False
    app_mode: str = "compliant"
    pip_rule: dict[str, Any] | None = None
    enforce_pip_limits: bool = True

    def sanitized(self) -> "SettlementDesignParams":
        """Return a clamped, validated copy of the parameters."""
        fl = str(self.floors_override or "auto")
        if fl not in FLOORS_OVERRIDE_SPECS:
            fl = "auto"
        ps = str(self.pad_strategy or "balanced")
        if ps not in PAD_STRATEGY_SPECS:
            ps = "balanced"
        am = "evaluate_opn" if str(self.app_mode) == "evaluate_opn" else "compliant"
        return SettlementDesignParams(
            target_units=max(1, min(250, int(round(float(self.target_units))))),
            max_site_area_ha=max(0.5, min(6.0, float(self.max_site_area_ha))),
            floors_override=fl,
            min_building_spacing_m=max(4.0, min(16.0, float(self.min_building_spacing_m))),
            min_boundary_setback_m=max(3.0, min(10.0, float(self.min_boundary_setback_m))),
            parking_per_unit=max(1.0, min(2.5, float(self.parking_per_unit))),
            underground_parking_for_blocks=bool(self.underground_parking_for_blocks),
            min_green_pct=max(20.0, min(65.0, float(self.min_green_pct))),
            pad_strategy=ps,
            is_custom_polygon=bool(self.is_custom_polygon),
            app_mode=am,
            pip_rule=dict(self.pip_rule) if isinstance(self.pip_rule, dict) else None,
            enforce_pip_limits=bool(self.enforce_pip_limits),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def coerce_design_params(params: SettlementDesignParams | dict[str, Any] | None) -> SettlementDesignParams:
    """Accept a ``SettlementDesignParams``, a dict, or ``None`` and return a sanitized dataclass."""
    if isinstance(params, SettlementDesignParams):
        return params.sanitized()
    if isinstance(params, dict):
        valid_fields = {f for f in SettlementDesignParams.__dataclass_fields__}
        filtered = {k: v for k, v in params.items() if k in valid_fields and v is not None}
        return SettlementDesignParams(**filtered).sanitized()
    return SettlementDesignParams().sanitized()


def check_pip_parameter_conflicts(
    params: SettlementDesignParams | dict[str, Any] | None,
    pip_rule: dict[str, Any] | None,
    *,
    app_mode: str = "compliant",
    concept_key: str | None = None,
) -> dict[str, Any]:
    """Compare requested user design parameters against active EUP/OPN PIP rules.

    Users may set STRICTER requirements (fewer floors, larger setbacks/spacing, more green space,
    more parking), but in Mode 1 CANNOT exceed permitted maximums or drop below required minimums.
    Returns structured conflict records and an ``adapted_params`` object clamped to PIP limits.
    """
    p = coerce_design_params(params)
    rule = pip_rule if isinstance(pip_rule, dict) else (p.pip_rule if isinstance(p.pip_rule, dict) else None)
    pip = (rule.get("pip") or {}) if isinstance(rule, dict) else {}
    verified = bool(rule.get("verified")) if isinstance(rule, dict) else False
    has_pip = bool(pip)

    allowed_t = [str(t).upper() for t in (rule.get("allowed_typologies") or [])] if isinstance(rule, dict) else ["A", "B", "C"]
    if isinstance(rule, dict) and rule.get("allowed_typologies_union"):
        union_t = [str(t).upper() for t in rule.get("allowed_typologies_union") or []]
        if union_t and not allowed_t:
            allowed_t = union_t

    adapted = p.sanitized()
    adapted.app_mode = "evaluate_opn" if app_mode == "evaluate_opn" else "compliant"
    adapted.pip_rule = dict(rule) if isinstance(rule, dict) else None

    conflicts: list[dict[str, Any]] = []
    if not has_pip:
        return {
            "has_conflicts": False,
            "conflicts": [],
            "adapted_params": adapted,
            "allowed_typologies": allowed_t,
            "pip_verified": verified,
            "has_pip": False,
        }

    sev = "hard" if verified else "pip_default"

    # 1. Max floors
    max_fl = pip.get("max_floors")
    if max_fl is not None:
        max_fl_i = int(max_fl)
        ov = FLOORS_OVERRIDE_SPECS.get(p.floors_override, FLOORS_OVERRIDE_SPECS["auto"])
        req_fl = ov.get("floors")
        if req_fl is None and concept_key in CONCEPT_SPECS:
            req_fl = int(CONCEPT_SPECS[concept_key]["floors"])
        if req_fl is not None and int(req_fl) > max_fl_i:
            sugg_key = _floors_key_from_int(max_fl_i)
            adapted.floors_override = sugg_key
            conflicts.append(
                {
                    "field": "floors_override",
                    "label_sl": "Etažnost objektov",
                    "requested_str": f"{int(req_fl)} etaže ({_format_floors_sl(int(req_fl))})",
                    "permitted_str": f"največ {max_fl_i} etaže ({_format_floors_sl(max_fl_i)})",
                    "suggested_value": sugg_key,
                    "severity": sev,
                    "message_sl": (
                        f"Zahtevana etažnost ({int(req_fl)} etaže) presega omejitev PIP "
                        f"(največ {max_fl_i} etaže / {_format_floors_sl(max_fl_i)})."
                    ),
                }
            )

    # 2. Min boundary setback
    min_sb = pip.get("min_setback_m")
    if min_sb is not None and float(p.min_boundary_setback_m) < float(min_sb) - 1e-6:
        sugg_sb = min(10.0, float(min_sb))
        adapted.min_boundary_setback_m = sugg_sb
        conflicts.append(
            {
                "field": "min_boundary_setback_m",
                "label_sl": "Min. odmik od meje",
                "requested_str": f"{p.min_boundary_setback_m:.1f} m",
                "permitted_str": f"najmanj {float(min_sb):.1f} m",
                "suggested_value": sugg_sb,
                "severity": sev,
                "message_sl": (
                    f"Izbrani odmik od meje ({p.min_boundary_setback_m:.1f} m) je manjši od predpisanega PIP "
                    f"(najmanj {float(min_sb):.1f} m)."
                ),
            }
        )

    # 3. Min inter-building spacing
    min_sp = pip.get("min_spacing_m")
    if min_sp is not None and float(p.min_building_spacing_m) < float(min_sp) - 1e-6:
        sugg_sp = min(16.0, float(min_sp))
        adapted.min_building_spacing_m = sugg_sp
        conflicts.append(
            {
                "field": "min_building_spacing_m",
                "label_sl": "Min. odmik med stavbami",
                "requested_str": f"{p.min_building_spacing_m:.1f} m",
                "permitted_str": f"najmanj {float(min_sp):.1f} m",
                "suggested_value": sugg_sp,
                "severity": sev,
                "message_sl": (
                    f"Izbrani odmik med stavbami ({p.min_building_spacing_m:.1f} m) je manjši od predpisanega PIP "
                    f"(najmanj {float(min_sp):.1f} m)."
                ),
            }
        )

    # 4. Min green space share (FZP %)
    min_gr = pip.get("min_green_pct")
    if min_gr is not None and float(p.min_green_pct) < float(min_gr) - 1e-6:
        sugg_gr = min(65.0, float(min_gr))
        adapted.min_green_pct = sugg_gr
        conflicts.append(
            {
                "field": "min_green_pct",
                "label_sl": "Min. zelene površine (FZP)",
                "requested_str": f"{p.min_green_pct:.0f} %",
                "permitted_str": f"najmanj {float(min_gr):.0f} %",
                "suggested_value": int(round(sugg_gr)),
                "severity": sev,
                "message_sl": (
                    f"Zahtevani minimalni delež zelenih površin ({p.min_green_pct:.0f} %) je nižji od PIP "
                    f"(najmanj {float(min_gr):.0f} %)."
                ),
            }
        )

    # 5. Required parking ratio (PM / unit)
    min_pk = pip.get("parking_per_unit")
    if min_pk is not None and float(p.parking_per_unit) < float(min_pk) - 1e-6:
        sugg_pk = min(2.5, float(min_pk))
        adapted.parking_per_unit = sugg_pk
        conflicts.append(
            {
                "field": "parking_per_unit",
                "label_sl": "Normativ parkirišč (PM/stan.)",
                "requested_str": f"{p.parking_per_unit:.1f} PM/stan.",
                "permitted_str": f"najmanj {float(min_pk):.1f} PM/stan.",
                "suggested_value": round(sugg_pk, 1),
                "severity": sev,
                "message_sl": (
                    f"Izbrani normativ parkirišč ({p.parking_per_unit:.1f} PM/stan.) je nižji od PIP "
                    f"(najmanj {float(min_pk):.1f} PM/stan.)."
                ),
            }
        )

    return {
        "has_conflicts": len(conflicts) > 0,
        "conflicts": conflicts,
        "adapted_params": adapted.sanitized(),
        "allowed_typologies": allowed_t,
        "pip_verified": verified,
        "has_pip": True,
    }


def build_site_info_from_polygon(
    poly_geom: dict[str, Any] | Polygon,
    *,
    label: str = "Ročno narisano območje",
    is_d96: bool = False,
    rank: int = 0,
) -> dict[str, Any] | None:
    """Convert a WGS84 GeoJSON dict or Shapely polygon (WGS84 or EPSG:3794) into a validated ``site_info`` dict."""
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    try:
        geom = shape(poly_geom) if isinstance(poly_geom, dict) else poly_geom
        if geom is None or geom.is_empty:
            return None
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.geom_type == "GeometryCollection":
            polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
            if not polys:
                return None
            geom = unary_union(polys)
        if is_d96:
            poly_d96 = geom
            poly_wgs = shapely_transform(to_wgs, poly_d96)
        else:
            poly_wgs = geom
            poly_d96 = shapely_transform(to_d96, poly_wgs)

        if not poly_d96.is_valid:
            poly_d96 = poly_d96.buffer(0)
        if poly_d96.geom_type == "MultiPolygon":
            poly_d96 = max(poly_d96.geoms, key=lambda g: g.area)
            poly_wgs = shapely_transform(to_wgs, poly_d96)
        if poly_d96.geom_type != "Polygon" or float(poly_d96.area) < 400.0:
            return None

        c_d96 = poly_d96.centroid
        clon, clat = to_wgs(c_d96.x, c_d96.y)
        area_m2 = float(poly_d96.area)
        area_ha = area_m2 / 10000.0
        return {
            "rank": int(rank),
            "label": str(label),
            "area_m2": round(area_m2, 1),
            "area_ha": round(area_ha, 2),
            "centroid_d96": (round(float(c_d96.x), 1), round(float(c_d96.y), 1)),
            "centroid_wgs84": (round(float(clat), 6), round(float(clon), 6)),
            "bbox_d96": tuple(round(float(v), 1) for v in poly_d96.bounds),
            "bbox_wgs84": tuple(round(float(v), 6) for v in poly_wgs.bounds),
            "polygon_wgs84": mapping(poly_wgs),
            "polygon_d96": poly_d96,
            "is_custom_polygon": True,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Solar Position & DEM Bilinear Interpolation Helpers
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


def _build_dem_interpolator(
    elev_arr: np.ndarray,
    master_grid: dict[str, Any],
) -> tuple[RegularGridInterpolator, float]:
    """Build a fast bilinear RegularGridInterpolator over ``EPSG:3794`` (y ascending, x ascending)."""
    x_coords = np.asarray(master_grid["x_coords"], dtype=np.float64)
    y_coords = np.asarray(master_grid["y_coords"], dtype=np.float64)
    z = np.asarray(elev_arr, dtype=np.float64)
    finite = np.isfinite(z)
    fallback_z = float(np.nanmedian(z)) if np.any(finite) else 200.0
    if not np.all(finite):
        z = np.where(finite, z, fallback_z)

    # RegularGridInterpolator expects strictly ascending grid axes
    if y_coords.size > 1 and y_coords[0] > y_coords[-1]:
        y_asc = y_coords[::-1]
        z_asc = z[::-1, :]
    else:
        y_asc = y_coords
        z_asc = z

    if x_coords.size > 1 and x_coords[0] > x_coords[-1]:
        x_asc = x_coords[::-1]
        z_asc = z_asc[:, ::-1]
    else:
        x_asc = x_coords

    interp = RegularGridInterpolator(
        (y_asc, x_asc),
        z_asc,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    return interp, fallback_z


def _sample_dem_points(
    interp: RegularGridInterpolator,
    xs: np.ndarray,
    ys: np.ndarray,
    fallback_z: float,
) -> np.ndarray:
    pts = np.column_stack([np.asarray(ys, dtype=np.float64), np.asarray(xs, dtype=np.float64)])
    vals = np.asarray(interp(pts), dtype=np.float64)
    return np.where(np.isfinite(vals), vals, fallback_z)


def _extract_site_polygon_d96(site_info: dict[str, Any] | None, master_grid: dict[str, Any]) -> Polygon:
    if site_info and isinstance(site_info.get("polygon_d96"), Polygon) and not site_info["polygon_d96"].is_empty:
        geom = site_info["polygon_d96"]
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        if geom.area >= 400.0:
            return geom

    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    if site_info and site_info.get("polygon_wgs84"):
        try:
            geom_wgs = shape(site_info["polygon_wgs84"])
            geom_d96 = shapely_transform(to_d96, geom_wgs)
            if not geom_d96.is_valid:
                geom_d96 = geom_d96.buffer(0)
            if geom_d96.geom_type == "MultiPolygon":
                geom_d96 = max(geom_d96.geoms, key=lambda g: g.area)
            if geom_d96.area >= 400.0:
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


def extract_neighborhood_core(
    site_poly: Polygon,
    suitability_score: np.ndarray | None,
    master_grid: dict[str, Any],
    *,
    target_area_ha: float = 2.5,
) -> tuple[Polygon, bool]:
    """Extract the highest-scoring compact neighborhood core (~target_area_ha) from a large candidate polygon.

    If ``site_poly`` is already <= ``1.15 * target_area_ha``, returns ``(site_poly, False)`` unchanged.
    """
    target_ha = max(0.5, min(6.0, float(target_area_ha)))
    target_m2 = target_ha * 10000.0
    if float(site_poly.area) <= target_m2 * 1.15:
        return site_poly, False

    peak_e, peak_n = float(site_poly.representative_point().x), float(site_poly.representative_point().y)
    if suitability_score is not None:
        try:
            sc_arr = np.asarray(suitability_score, dtype=np.float32)
            x_coords = np.asarray(master_grid["x_coords"], dtype=np.float64)
            y_coords = np.asarray(master_grid["y_coords"], dtype=np.float64)
            minx, miny, maxx, maxy = site_poly.bounds
            cols = np.where((x_coords >= minx) & (x_coords <= maxx))[0]
            rows = np.where((y_coords >= miny) & (y_coords <= maxy))[0]
            if rows.size > 0 and cols.size > 0:
                sub = sc_arr[np.ix_(rows, cols)]
                finite_mask = np.isfinite(sub)
                if np.any(finite_mask):
                    flat_vals = np.where(finite_mask, sub, -1.0).ravel()
                    top_k = min(25, flat_vals.size)
                    top_idx = np.argpartition(flat_vals, -top_k)[-top_k:]
                    top_idx = top_idx[np.argsort(flat_vals[top_idx])[::-1]]
                    n_cols = cols.size
                    prep_site = shapely_prep(site_poly)
                    for fi in top_idx:
                        if flat_vals[fi] < 0.0:
                            break
                        rr = rows[int(fi // n_cols)]
                        cc = cols[int(fi % n_cols)]
                        cx_p, cy_p = float(x_coords[cc]), float(y_coords[rr])
                        if prep_site.contains(Point(cx_p, cy_p)):
                            peak_e, peak_n = cx_p, cy_p
                            break
        except Exception:
            pass

    side = math.sqrt(target_m2)
    half = 0.5 * side
    for scale in (1.0, 1.25, 1.55):
        h_s = half * scale
        cand_box = box(peak_e - h_s, peak_n - h_s, peak_e + h_s, peak_n + h_s)
        clipped = site_poly.intersection(cand_box)
        if clipped.geom_type == "MultiPolygon":
            clipped = max(clipped.geoms, key=lambda g: g.area)
        if clipped.geom_type == "Polygon" and not clipped.is_empty and clipped.area >= 0.55 * target_m2:
            return clipped, True

    rp = site_poly.representative_point()
    cand_box = box(rp.x - half * 1.2, rp.y - half * 1.2, rp.x + half * 1.2, rp.y + half * 1.2)
    clipped = site_poly.intersection(cand_box)
    if clipped.geom_type == "MultiPolygon":
        clipped = max(clipped.geoms, key=lambda g: g.area)
    if clipped.geom_type == "Polygon" and not clipped.is_empty and clipped.area >= 2000.0:
        return clipped, True
    return site_poly, False


# ---------------------------------------------------------------------------
# 1. Separate Cut (m³), Fill (m³) & Net Material Balance Integration
# ---------------------------------------------------------------------------
def compute_cut_fill_balance(
    buildings: list[dict[str, Any]],
    roads: list[dict[str, Any]] | None,
    spatial_bundle: dict[str, Any],
    pad_strategy: str = "balanced",
) -> dict[str, Any]:
    """Compute separate cut (m³), fill (m³), and net earthwork balance (cut - fill) on a 2 m interpolated DEM sub-grid.

    Updates each building dict in-place with ``z_pad_m``, ``base_elev_m``, ``cut_m3``, ``fill_m3``,
    ``net_balance_m3``, and ``cut_fill_m3`` (total earthwork = cut + fill).
    """
    mg = spatial_bundle["master_grid"]
    elev_arr = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)
    interp, fallback_z = _build_dem_interpolator(elev_arr, mg)
    strategy = pad_strategy if pad_strategy in PAD_STRATEGY_SPECS else "balanced"

    total_cut = 0.0
    total_fill = 0.0
    step_m = 2.0

    for b in buildings:
        poly_d96: Polygon = b["poly_d96"]
        bench = poly_d96.buffer(1.0)
        minx, miny, maxx, maxy = bench.bounds
        xs = np.arange(minx + 0.5 * step_m, maxx, step_m, dtype=np.float64)
        ys = np.arange(miny + 0.5 * step_m, maxy, step_m, dtype=np.float64)
        if xs.size == 0:
            xs = np.array([float(bench.centroid.x)], dtype=np.float64)
        if ys.size == 0:
            ys = np.array([float(bench.centroid.y)], dtype=np.float64)

        xx, yy = np.meshgrid(xs, ys)
        gx = xx.ravel()
        gy = yy.ravel()

        prep_bench = shapely_prep(bench)
        inside_idx = [idx for idx in range(gx.size) if prep_bench.contains(Point(float(gx[idx]), float(gy[idx])))]
        if inside_idx:
            sx = gx[inside_idx]
            sy = gy[inside_idx]
        else:
            coords = list(bench.exterior.coords)[:-1]
            c = bench.centroid
            sx = np.array([c.x] + [p[0] for p in coords], dtype=np.float64)
            sy = np.array([c.y] + [p[1] for p in coords], dtype=np.float64)

        dem_vals = _sample_dem_points(interp, sx, sy, fallback_z)
        cell_area = float(bench.area) / max(1, dem_vals.size)

        if strategy == "cut_to_min":
            z_pad = float(np.min(dem_vals))
        elif strategy == "fill_to_max":
            z_pad = float(np.max(dem_vals))
        else:
            z_pad = float(np.mean(dem_vals))

        dz = dem_vals - z_pad
        cut_m3 = float(np.sum(np.maximum(0.0, dz)) * cell_area)
        fill_m3 = float(np.sum(np.maximum(0.0, -dz)) * cell_area)
        net_m3 = cut_m3 - fill_m3
        tot_m3 = cut_m3 + fill_m3

        b["z_pad_m"] = round(z_pad, 2)
        b["base_elev_m"] = round(z_pad, 2)
        b["cut_m3"] = round(cut_m3, 1)
        b["fill_m3"] = round(fill_m3, 1)
        b["net_balance_m3"] = round(net_m3, 1)
        b["cut_fill_m3"] = round(tot_m3, 1)

        total_cut += cut_m3
        total_fill += fill_m3

    net_balance = total_cut - total_fill
    total_earthwork = total_cut + total_fill
    return {
        "cut_m3": round(total_cut, 1),
        "fill_m3": round(total_fill, 1),
        "net_balance_m3": round(net_balance, 1),
        "total_earthwork_m3": round(total_earthwork, 1),
        "pad_strategy": strategy,
        "pad_strategy_label": PAD_STRATEGY_SPECS[strategy]["label_sl"],
        "n_buildings": len(buildings),
        "n_roads": len(roads or []),
    }


# ---------------------------------------------------------------------------
# 2. Parametric Settlement Layout Generator (Concepts A, B, C in EPSG:3794)
# ---------------------------------------------------------------------------
def _effective_building_spec(concept_key: str, params: SettlementDesignParams) -> dict[str, Any]:
    """Apply optional ``floors_override`` AND Mode 1 PIP limits (max_floors, max_height_m) cleanly."""
    base = dict(CONCEPT_SPECS[concept_key])
    ov = FLOORS_OVERRIDE_SPECS.get(params.floors_override, FLOORS_OVERRIDE_SPECS["auto"])
    orig_floors = max(1.0, float(base["floors"]))
    orig_btp = float(base["btp_per_bldg"])
    orig_units = int(base["units_per_bldg"])

    if ov["floors"] is not None:
        new_floors = int(ov["floors"])
        new_h = float(ov["height_m"])
        ratio = float(new_floors) / orig_floors
        base["floors"] = new_floors
        base["height_m"] = new_h
        base["btp_per_bldg"] = round(orig_btp * ratio, 1)
        if concept_key == "C":
            base["units_per_bldg"] = max(2, int(round(float(orig_units) * ratio)))

    # Mode 1 PIP enforcement: NEVER exceed permitted max_floors or max_height_m
    pip = ((params.pip_rule or {}).get("pip") or {}) if (params.app_mode == "compliant" and params.enforce_pip_limits) else {}
    base["pip_clamped_floors"] = False
    base["pip_clamped_height"] = False
    if pip:
        max_fl = pip.get("max_floors")
        if max_fl is not None and int(base["floors"]) > int(max_fl):
            clamped_fl = max(1, int(max_fl))
            fl_key = _floors_key_from_int(clamped_fl)
            ratio = float(clamped_fl) / orig_floors
            base["floors"] = clamped_fl
            base["height_m"] = float(FLOORS_OVERRIDE_SPECS[fl_key]["height_m"])
            base["btp_per_bldg"] = round(orig_btp * ratio, 1)
            if concept_key == "C":
                base["units_per_bldg"] = max(2, int(round(float(orig_units) * ratio)))
            base["pip_clamped_floors"] = True

        max_h = pip.get("max_height_m")
        if max_h is not None:
            # Reserve realistic roof ridge rise so total ridge height stays <= max_height_m
            roof_forms = pip.get("roof_forms") or []
            est_ridge = 0.8 if (concept_key == "C" and "flat_parapet" in roof_forms) else 2.0
            max_eave = max(3.2, float(max_h) - est_ridge)
            if float(base["height_m"]) > max_eave:
                base["height_m"] = round(max_eave, 2)
                base["pip_clamped_height"] = True
            base["pip_max_ridge_m"] = float(max_h)
    return base


def _place_concept_buildings(
    site_poly: Polygon,
    concept_key: str,
    rot_deg: float,
    params: SettlementDesignParams,
    *,
    hard_cap_override: int | None = None,
) -> dict[str, Any]:
    """Place strictly non-overlapping buildings, internal access roads, and surface parking bays inside ``site_poly``."""
    spec = _effective_building_spec(concept_key, params)
    bw = float(spec["b_w"])
    bd = float(spec["b_d"])
    height_m = float(spec["height_m"])
    units_per_bldg = int(spec["units_per_bldg"])
    btp_per_bldg = float(spec["btp_per_bldg"])
    origin = site_poly.centroid
    site_area_m2 = max(1.0, float(site_poly.area))

    # Mode 1 PIP limits: user may be STRICTER than PIP, never looser than PIP
    pip = ((params.pip_rule or {}).get("pip") or {}) if (params.app_mode == "compliant" and params.enforce_pip_limits) else {}
    target_units = int(params.target_units)
    spacing_m = max(float(params.min_building_spacing_m), float(pip["min_spacing_m"])) if pip.get("min_spacing_m") is not None else float(params.min_building_spacing_m)
    setback_m = max(float(params.min_boundary_setback_m), float(pip["min_setback_m"])) if pip.get("min_setback_m") is not None else float(params.min_boundary_setback_m)
    min_green_pct = max(float(params.min_green_pct), float(pip["min_green_pct"])) if pip.get("min_green_pct") is not None else float(params.min_green_pct)
    parking_per_unit = max(float(params.parking_per_unit), float(pip["parking_per_unit"])) if pip.get("parking_per_unit") is not None else float(params.parking_per_unit)
    max_fz = float(pip["max_fz"]) if pip.get("max_fz") is not None else None
    max_fi = float(pip["max_fi"]) if pip.get("max_fi") is not None else None
    min_parcel_m2 = float(pip["min_parcel_m2"]) if pip.get("min_parcel_m2") is not None else None
    surface_park_factor = 0.25 if (concept_key == "C" and params.underground_parking_for_blocks) else 1.0

    # Compute building count cap cleanly from target_units (never thousands!)
    needed_bldgs = max(1, int(math.ceil(float(target_units) / max(1, units_per_bldg))))
    cap = needed_bldgs if hard_cap_override is None else min(needed_bldgs, max(1, int(hard_cap_override)))

    # Rotate site into local solar/contour frame where X = along-row, Y = North-South row spacing
    site_local = shapely_rotate(site_poly, -rot_deg, origin=origin, use_radians=False)
    buildable_local = site_local.buffer(-setback_m)
    strict_pip_setback = bool(params.app_mode == "compliant" and params.enforce_pip_limits and pip.get("min_setback_m") is not None)
    if not strict_pip_setback:
        if buildable_local.is_empty or buildable_local.area < bw * bd:
            buildable_local = site_local.buffer(-max(1.5, setback_m * 0.5))
        if buildable_local.is_empty or buildable_local.area < bw * bd:
            buildable_local = site_local.buffer(-0.5)
        if buildable_local.is_empty:
            buildable_local = site_local

    prep_buildable = shapely_prep(buildable_local) if not buildable_local.is_empty else None
    road_clip_poly = site_local.buffer(-min(2.0, setback_m * 0.5))
    if road_clip_poly.is_empty:
        road_clip_poly = site_local

    minx, miny, maxx, maxy = buildable_local.bounds if not buildable_local.is_empty else (0.0, 0.0, -1.0, -1.0)
    buildings_local: list[Polygon] = []
    roads_local: list[Polygon] = []
    parking_local: list[Polygon] = []
    road_length_m = 0.0
    road_area_est = 0.0
    achieved_units = 0
    stopped_by_green = False
    stopped_by_pip_density = False
    stopped_by_target = False

    def _can_add_building(cand_area: float, extra_road_area: float = 0.0) -> bool:
        """Check FZP green-space AND PIP FZ / FI / min_parcel_m2 constraints before accepting next building."""
        nonlocal stopped_by_pip_density
        proj_n = len(buildings_local) + 1
        proj_units = achieved_units + units_per_bldg
        proj_bldg_area = sum(p.area for p in buildings_local) + cand_area
        proj_btp = proj_n * btp_per_bldg

        # Enforce PIP max FZ, max FI, and min building parcel size strictly in Mode 1
        if max_fz is not None and (proj_bldg_area / site_area_m2) > max_fz + 1e-6:
            stopped_by_pip_density = True
            return False
        if max_fi is not None and (proj_btp / site_area_m2) > max_fi + 1e-6:
            stopped_by_pip_density = True
            return False
        if min_parcel_m2 is not None:
            if concept_key in ("A", "B") and (site_area_m2 / float(proj_n)) < min_parcel_m2 - 1e-6:
                stopped_by_pip_density = True
                return False
            if concept_key == "C" and site_area_m2 < min_parcel_m2 - 1e-6:
                stopped_by_pip_density = True
                return False

        if not buildings_local:
            return True
        proj_road_area = road_area_est + extra_road_area
        proj_park_spaces = math.ceil(proj_units * parking_per_unit)
        proj_surf_park = proj_park_spaces * 25.0 * surface_park_factor
        proj_green_pct = (1.0 - (proj_bldg_area + proj_road_area + proj_surf_park) / site_area_m2) * 100.0
        return proj_green_pct >= min_green_pct - 1e-6

    def _overlaps_existing(cand: Polygon, allowed_touch: bool = False) -> bool:
        for prev in buildings_local:
            if allowed_touch:
                if cand.intersects(prev) and not cand.touches(prev):
                    return True
            else:
                if cand.distance(prev) < spacing_m - 0.15:
                    return True
        for rd in roads_local:
            if cand.intersects(rd):
                return True
        return False

    road_w = 6.0
    if concept_key == "A":
        if target_units == 1 and cap == 1 and prep_buildable is not None and not buildable_local.is_empty:
            # Single-house request: place exactly 1 well-centered detached house inside buildable envelope
            bc_pt = buildable_local.representative_point()
            cand_center = box(bc_pt.x - bw * 0.5, bc_pt.y - bd * 0.5, bc_pt.x + bw * 0.5, bc_pt.y + bd * 0.5)
            if prep_buildable.contains(cand_center) and _can_add_building(cand_center.area):
                buildings_local.append(cand_center)
                achieved_units += units_per_bldg
                stopped_by_target = True

        step_x = bw + spacing_m
        row_gap = max(spacing_m + road_w, 14.0)
        step_y = bd + row_gap
        y = miny + bd * 0.5
        while not stopped_by_target and y + bd * 0.5 <= maxy + 1e-6:
            if achieved_units >= target_units or len(buildings_local) >= cap:
                stopped_by_target = achieved_units >= target_units
                break
            row_placed = False
            x = minx + bw * 0.5
            while x + bw * 0.5 <= maxx + 1e-6:
                if achieved_units >= target_units or len(buildings_local) >= cap:
                    stopped_by_target = achieved_units >= target_units
                    break
                cand = box(x - bw * 0.5, y - bd * 0.5, x + bw * 0.5, y + bd * 0.5)
                if prep_buildable.contains(cand) and not _overlaps_existing(cand, allowed_touch=False):
                    if not _can_add_building(cand.area):
                        stopped_by_green = True
                        break
                    buildings_local.append(cand)
                    achieved_units += units_per_bldg
                    row_placed = True
                x += step_x
            if row_placed and target_units > 1 and not stopped_by_green and (y + bd * 0.5 + road_w + 2.0 <= maxy):
                rc = box(minx, y + bd * 0.5 + 2.0, maxx, y + bd * 0.5 + 2.0 + road_w).intersection(road_clip_poly)
                if not rc.is_empty and rc.area > 30.0:
                    added_r = [rc] if rc.geom_type == "Polygon" else list(rc.geoms)
                    for rg in added_r:
                        if rg.geom_type == "Polygon" and rg.area > 30.0:
                            roads_local.append(rg)
                            road_area_est += float(rg.area)
                            road_length_m += float(rg.area) / road_w
            if stopped_by_green or stopped_by_target:
                break
            y += step_y

    elif concept_key == "B":
        # Row houses: strips of up to 4 attached units along X; gap between strips >= min_building_spacing_m
        strip_gap = max(6.0, spacing_m)
        row_gap = max(spacing_m + road_w, 15.0)
        step_y = bd + row_gap
        y = miny + bd * 0.5
        while y + bd * 0.5 <= maxy + 1e-6:
            if achieved_units >= target_units or len(buildings_local) >= cap:
                stopped_by_target = achieved_units >= target_units
                break
            row_placed = False
            x = minx
            while x + bw <= maxx + 1e-6:
                if achieved_units >= target_units or len(buildings_local) >= cap:
                    stopped_by_target = achieved_units >= target_units
                    break
                strip_units = 0
                for u in range(4):
                    if achieved_units >= target_units or len(buildings_local) >= cap:
                        stopped_by_target = achieved_units >= target_units
                        break
                    ux = x + u * bw
                    cand = box(ux, y - bd * 0.5, ux + bw, y + bd * 0.5)
                    # Within a strip, adjacent units share party wall; check distance only against prior strips/rows
                    if prep_buildable.contains(cand):
                        prior_non_strip = buildings_local[:-strip_units] if strip_units > 0 else buildings_local
                        too_close = any(cand.distance(p) < spacing_m - 0.15 for p in prior_non_strip)
                        hits_road = any(cand.intersects(rd) for rd in roads_local)
                        if not too_close and not hits_road:
                            if not _can_add_building(cand.area):
                                stopped_by_green = True
                                break
                            buildings_local.append(cand)
                            achieved_units += units_per_bldg
                            strip_units += 1
                            row_placed = True
                if stopped_by_green or stopped_by_target:
                    break
                x += (max(1, strip_units) * bw) + strip_gap
            if row_placed and not stopped_by_green and (y + bd * 0.5 + road_w + 2.0 <= maxy):
                rc = box(minx, y + bd * 0.5 + 2.0, maxx, y + bd * 0.5 + 2.0 + road_w).intersection(road_clip_poly)
                if not rc.is_empty and rc.area > 30.0:
                    added_r = [rc] if rc.geom_type == "Polygon" else list(rc.geoms)
                    for rg in added_r:
                        if rg.geom_type == "Polygon" and rg.area > 30.0:
                            roads_local.append(rg)
                            road_area_est += float(rg.area)
                            road_length_m += float(rg.area) / road_w
            if stopped_by_green or stopped_by_target:
                break
            y += step_y

    else:
        # Concept C: Compact multi-family villa blocks with generous spacing >= max(min_spacing, 1.3 * H)
        eff_sp_x = max(spacing_m, 1.25 * height_m)
        eff_sp_y = max(spacing_m + road_w + 1.0, 1.65 * height_m)
        step_x = bw + eff_sp_x
        step_y = bd + eff_sp_y
        y = miny + bd * 0.5
        while y + bd * 0.5 <= maxy + 1e-6:
            if achieved_units >= target_units or len(buildings_local) >= cap:
                stopped_by_target = achieved_units >= target_units
                break
            row_placed = False
            x = minx + bw * 0.5
            while x + bw * 0.5 <= maxx + 1e-6:
                if achieved_units >= target_units or len(buildings_local) >= cap:
                    stopped_by_target = achieved_units >= target_units
                    break
                cand = box(x - bw * 0.5, y - bd * 0.5, x + bw * 0.5, y + bd * 0.5)
                if prep_buildable.contains(cand) and not _overlaps_existing(cand, allowed_touch=False):
                    if not _can_add_building(cand.area):
                        stopped_by_green = True
                        break
                    buildings_local.append(cand)
                    achieved_units += units_per_bldg
                    row_placed = True
                x += step_x
            if row_placed and not stopped_by_green and (y + bd * 0.5 + road_w + 2.5 <= maxy):
                rc = box(minx, y + bd * 0.5 + 2.5, maxx, y + bd * 0.5 + 2.5 + road_w).intersection(road_clip_poly)
                if not rc.is_empty and rc.area > 30.0:
                    added_r = [rc] if rc.geom_type == "Polygon" else list(rc.geoms)
                    for rg in added_r:
                        if rg.geom_type == "Polygon" and rg.area > 30.0:
                            roads_local.append(rg)
                            road_area_est += float(rg.area)
                            road_length_m += float(rg.area) / road_w
            if stopped_by_green or stopped_by_target:
                break
            y += step_y

    # Graceful fallback for compact custom parcels: place 1 centered building strictly inside legal buildable area
    if not buildings_local:
        if strict_pip_setback:
            if not buildable_local.is_empty:
                bc_pt = buildable_local.representative_point()
                cand = box(bc_pt.x - bw * 0.5, bc_pt.y - bd * 0.5, bc_pt.x + bw * 0.5, bc_pt.y + bd * 0.5)
                if buildable_local.contains(cand) and _can_add_building(cand.area):
                    buildings_local.append(cand)
                    achieved_units = units_per_bldg
        else:
            cx, cy = origin.x, origin.y
            cand = box(cx - bw * 0.5, cy - bd * 0.5, cx + bw * 0.5, cy + bd * 0.5)
            if not site_local.contains(cand):
                cand = cand.intersection(site_local)
                if cand.geom_type == "MultiPolygon":
                    cand = max(cand.geoms, key=lambda g: g.area)
            if cand.geom_type == "Polygon" and cand.area >= 35.0:
                buildings_local.append(cand)
                achieved_units = units_per_bldg

    # Ensure at least one short access road if buildings exist and none was placed between rows
    if buildings_local and not roads_local:
        b_ymin = min(b.bounds[1] for b in buildings_local)
        b_xmin = min(b.bounds[0] for b in buildings_local)
        b_xmax = max(b.bounds[2] for b in buildings_local)
        rc = box(b_xmin, b_ymin - road_w - 1.5, b_xmax, b_ymin - 1.5).intersection(road_clip_poly)
        if rc.is_empty or rc.area < 25.0:
            b_ymax = max(b.bounds[3] for b in buildings_local)
            rc = box(b_xmin, b_ymax + 1.5, b_xmax, b_ymax + 1.5 + road_w).intersection(road_clip_poly)
        if not rc.is_empty and rc.area >= 25.0:
            if rc.geom_type == "Polygon":
                roads_local.append(rc)
            elif rc.geom_type == "MultiPolygon":
                roads_local.extend([g for g in rc.geoms if g.area >= 25.0])
            road_length_m += sum(g.area for g in roads_local) / road_w

    # Generate realistic surface parking bay polygons alongside internal access roads
    total_parking_spaces = int(math.ceil(achieved_units * parking_per_unit))
    parking_area_m2 = float(total_parking_spaces) * 25.0
    target_surface_parking_m2 = parking_area_m2 * surface_park_factor
    placed_parking_m2 = 0.0

    occupied_br = unary_union(buildings_local + roads_local) if (buildings_local or roads_local) else None
    bay_depth = 5.0
    if target_surface_parking_m2 > 20.0 and roads_local:
        for rd in roads_local:
            if placed_parking_m2 >= target_surface_parking_m2:
                break
            rx0, ry0, rx1, ry1 = rd.bounds
            remaining_m2 = target_surface_parking_m2 - placed_parking_m2
            needed_len = min(max(10.0, rx1 - rx0), remaining_m2 / bay_depth)
            for strip_box in (
                box(rx0, ry1, rx0 + needed_len, ry1 + bay_depth),
                box(rx0, ry0 - bay_depth, rx0 + needed_len, ry0),
            ):
                if placed_parking_m2 >= target_surface_parking_m2:
                    break
                bay = strip_box.intersection(road_clip_poly)
                if occupied_br is not None and not bay.is_empty:
                    bay = bay.difference(occupied_br.buffer(0.4))
                if bay.is_empty:
                    continue
                b_geoms = [bay] if bay.geom_type == "Polygon" else (list(bay.geoms) if bay.geom_type == "MultiPolygon" else [])
                for bg in b_geoms:
                    if bg.geom_type == "Polygon" and bg.area >= 20.0:
                        parking_local.append(bg)
                        placed_parking_m2 += float(bg.area)
                        occupied_br = unary_union([occupied_br, bg]) if occupied_br is not None else bg

    target_met = achieved_units >= target_units
    if target_met:
        limiting_factor = "Cilj dosežen"
    elif not buildings_local:
        limiting_factor = "Premajhna ali neugodna oblika dopustnega območja glede na obvezne odmike in PIP"
    elif stopped_by_pip_density:
        limiting_factor = "Omejeno s prostorskimi izvedbenimi pogoji (PIP: FZ / FI / min. parcela)"
    elif stopped_by_green:
        limiting_factor = "Omejeno z minimalnim deležem zelenih površin (FZP)"
    else:
        limiting_factor = "Omejeno z obliko in odmiki območja"

    # Rotate back to EPSG:3794
    buildings_d96 = [shapely_rotate(b, rot_deg, origin=origin, use_radians=False) for b in buildings_local]
    roads_d96 = [shapely_rotate(r, rot_deg, origin=origin, use_radians=False) for r in roads_local if r.geom_type == "Polygon"]
    parking_d96 = [shapely_rotate(p, rot_deg, origin=origin, use_radians=False) for p in parking_local if p.geom_type == "Polygon"]

    return {
        "spec": spec,
        "buildings_d96": buildings_d96,
        "roads_d96": roads_d96,
        "parking_d96": parking_d96,
        "road_length_m": round(road_length_m, 1),
        "target_units": target_units,
        "achieved_units": achieved_units,
        "target_met": target_met,
        "limiting_factor": limiting_factor,
        "total_parking_spaces": total_parking_spaces,
        "parking_area_m2": round(parking_area_m2, 1),
        "surface_parking_area_m2": round(max(placed_parking_m2, target_surface_parking_m2 if not parking_d96 else placed_parking_m2), 1),
        "placed_parking_area_m2": round(placed_parking_m2, 1),
        "underground_parking_spaces": (
            int(round(total_parking_spaces * 0.75)) if (concept_key == "C" and params.underground_parking_for_blocks) else 0
        ),
    }


def _format_floors_sl(floors: int) -> str:
    n = max(1, int(floors))
    return "P" if n == 1 else f"P+{n - 1}"


def build_lod2_building_geometry(building: dict[str, Any]) -> dict[str, Any]:
    """Compute exact LoD 2 3D surface geometry (GroundSurface, WallSurface, RoofSurface) in EPSG:3794 and volumes.

    Updates ``building`` in-place with ``roof_type``, ``roof_type_sl``, ``eave_height_m``,
    ``ridge_height_m``, ``volume_lod1_m3``, ``volume_lod2_m3``, and ``lod2_surfaces``.
    """
    poly: Polygon = building["poly_d96"]
    poly_ccw = shapely_orient(poly, sign=1.0)
    raw_coords = [(float(x), float(y)) for x, y in list(poly_ccw.exterior.coords)[:-1]]

    # Ensure clean 4-corner oriented bounding rectangle if clipped polygon has != 4 corners
    if len(raw_coords) != 4:
        mrr = shapely_orient(poly_ccw.minimum_rotated_rectangle, sign=1.0)
        mrr_coords = [(float(x), float(y)) for x, y in list(mrr.exterior.coords)[:-1]]
        corners = mrr_coords[:4] if len(mrr_coords) >= 4 else raw_coords
    else:
        corners = raw_coords

    z0 = float(building.get("z_pad_m", building.get("base_elev_m", 0.0)))
    eave_h = float(building.get("eave_height_m", building.get("height_m", 7.5)))
    z1 = z0 + eave_h
    fp_area = max(1.0, float(poly.area))
    vol_lod1 = fp_area * eave_h

    ckey = str(building.get("concept_key", "A"))
    roof_type = str(building.get("roof_type") or ("gable" if ckey in ("A", "B") else "flat_parapet"))
    if roof_type not in ROOF_TYPE_LABELS_SL:
        roof_type = "gable"

    # Default ridge rise by concept & roof type (respecting PIP max_height_m & roof_pitch_deg when set)
    if roof_type == "flat_parapet":
        ridge_rise = 0.8
        pitch_deg = 0.0
    elif roof_type == "shed":
        ridge_rise = 1.8 if ckey == "B" else 1.5
        pitch_deg = 12.0
    elif roof_type == "hip":
        ridge_rise = 2.4
        pitch_deg = 28.0
    else:  # gable
        ridge_rise = 2.4 if ckey == "A" else 2.0
        pitch_deg = 32.0 if ckey == "A" else 26.0

    pip_pitch = building.get("pip_roof_pitch_deg")
    if isinstance(pip_pitch, (list, tuple)) and len(pip_pitch) == 2 and roof_type != "flat_parapet":
        p_lo, p_hi = float(pip_pitch[0]), float(pip_pitch[1])
        pitch_deg = max(p_lo, min(p_hi, pitch_deg))
        # Estimate half-span for pitch-consistent ridge rise
        half_span = max(2.5, min(6.0, math.sqrt(fp_area) * 0.45))
        ridge_rise = round(max(0.6, min(3.8, half_span * math.tan(math.radians(pitch_deg)))), 2)

    pip_max_ridge = building.get("pip_max_ridge_m")
    if pip_max_ridge is not None and eave_h + ridge_rise > float(pip_max_ridge):
        ridge_rise = round(max(0.4, float(pip_max_ridge) - eave_h), 2)
    building["roof_pitch_deg"] = round(float(pitch_deg), 1)

    ground_faces: list[list[tuple[float, float, float]]] = []
    wall_faces: list[list[tuple[float, float, float]]] = []
    roof_faces: list[list[tuple[float, float, float]]] = []

    if len(corners) == 4:
        p0, p1, p2, p3 = corners
        e01 = (p1[0] - p0[0], p1[1] - p0[1])
        e12 = (p2[0] - p1[0], p2[1] - p1[1])
        len01 = math.hypot(*e01)
        len12 = math.hypot(*e12)

        # Align p0->p1 along row axis for Concept B, or along the longer edge for A/C
        if ckey == "B":
            rot_rad = math.radians(float(building.get("row_angle_deg", 0.0)))
            rx, ry = math.cos(rot_rad), math.sin(rot_rad)
            dot01 = abs((e01[0] * rx + e01[1] * ry) / max(1e-6, len01))
            dot12 = abs((e12[0] * rx + e12[1] * ry) / max(1e-6, len12))
            if dot12 > dot01:
                p0, p1, p2, p3 = p1, p2, p3, p0
                len01, len12 = len12, len01
        else:
            if len12 > len01:
                p0, p1, p2, p3 = p1, p2, p3, p0
                len01, len12 = len12, len01

        # Ensure p0->p1 is the southern (lower-N) eave so shed slopes face South
        mid01_y = 0.5 * (p0[1] + p1[1])
        mid23_y = 0.5 * (p2[1] + p3[1])
        if mid01_y > mid23_y:
            p0, p1, p2, p3 = p2, p3, p0, p1

        l_ridge = max(0.5, math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        l_span = max(0.5, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

        def _pt3(pt2: tuple[float, float], z: float) -> tuple[float, float, float]:
            return (round(pt2[0], 3), round(pt2[1], 3), round(z, 3))

        # GroundSurface (clockwise from above -> outward normal -Z)
        ground_faces.append([_pt3(p0, z0), _pt3(p3, z0), _pt3(p2, z0), _pt3(p1, z0)])

        # Base 4 walls up to eave height z1 (or parapet height for flat_parapet)
        wall_top_z = (z1 + ridge_rise) if roof_type == "flat_parapet" else z1
        ring4 = [p0, p1, p2, p3]
        for k in range(4):
            a = ring4[k]
            b = ring4[(k + 1) % 4]
            wall_faces.append([_pt3(a, z0), _pt3(b, z0), _pt3(b, wall_top_z), _pt3(a, wall_top_z)])

        z_ridge = z1 + ridge_rise
        if roof_type == "gable":
            rw = (0.5 * (p0[0] + p3[0]), 0.5 * (p0[1] + p3[1]))
            re = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            # 2 gable triangles as WallSurface
            wall_faces.append([_pt3(p3, z1), _pt3(p0, z1), _pt3(rw, z_ridge)])
            wall_faces.append([_pt3(p1, z1), _pt3(p2, z1), _pt3(re, z_ridge)])
            # 2 pitched roof slopes
            roof_faces.append([_pt3(p0, z1), _pt3(p1, z1), _pt3(re, z_ridge), _pt3(rw, z_ridge)])
            roof_faces.append([_pt3(p2, z1), _pt3(p3, z1), _pt3(rw, z_ridge), _pt3(re, z_ridge)])
            roof_vol = 0.5 * fp_area * ridge_rise

        elif roof_type == "hip":
            ux = (p1[0] - p0[0]) / l_ridge
            uy = (p1[1] - p0[1]) / l_ridge
            inset = min(0.28 * l_ridge, 0.45 * l_span)
            rw0 = (0.5 * (p0[0] + p3[0]), 0.5 * (p0[1] + p3[1]))
            re0 = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            rw = (rw0[0] + ux * inset, rw0[1] + uy * inset)
            re = (re0[0] - ux * inset, re0[1] - uy * inset)
            # 2 trapezoidal slopes + 2 triangular hips
            roof_faces.append([_pt3(p0, z1), _pt3(p1, z1), _pt3(re, z_ridge), _pt3(rw, z_ridge)])
            roof_faces.append([_pt3(p2, z1), _pt3(p3, z1), _pt3(rw, z_ridge), _pt3(re, z_ridge)])
            roof_faces.append([_pt3(p1, z1), _pt3(p2, z1), _pt3(re, z_ridge)])
            roof_faces.append([_pt3(p3, z1), _pt3(p0, z1), _pt3(rw, z_ridge)])
            l_top = max(0.0, l_ridge - 2.0 * inset)
            roof_vol = (l_span * ridge_rise / 6.0) * (2.0 * l_ridge + l_top)

        elif roof_type == "shed":
            # Back wall extension + 2 side triangles
            wall_faces.append([_pt3(p2, z1), _pt3(p3, z1), _pt3(p3, z_ridge), _pt3(p2, z_ridge)])
            wall_faces.append([_pt3(p1, z1), _pt3(p2, z1), _pt3(p2, z_ridge)])
            wall_faces.append([_pt3(p3, z1), _pt3(p0, z1), _pt3(p3, z_ridge)])
            roof_faces.append([_pt3(p0, z1), _pt3(p1, z1), _pt3(p2, z_ridge), _pt3(p3, z_ridge)])
            roof_vol = 0.5 * fp_area * ridge_rise

        else:  # flat_parapet
            cx = 0.25 * (p0[0] + p1[0] + p2[0] + p3[0])
            cy = 0.25 * (p0[1] + p1[1] + p2[1] + p3[1])
            scale_in = max(0.75, 1.0 - 1.0 / max(4.0, min(l_ridge, l_span)))
            inner = [(cx + (px - cx) * scale_in, cy + (py - cy) * scale_in) for px, py in ring4]
            # Recessed roof deck at z1
            roof_faces.append([_pt3(inner[0], z1), _pt3(inner[1], z1), _pt3(inner[2], z1), _pt3(inner[3], z1)])
            # 4 parapet rim top caps at z_ridge
            for k in range(4):
                kn = (k + 1) % 4
                roof_faces.append([_pt3(ring4[k], z_ridge), _pt3(ring4[kn], z_ridge), _pt3(inner[kn], z_ridge), _pt3(inner[k], z_ridge)])
            rim_area = fp_area * (1.0 - scale_in * scale_in)
            roof_vol = rim_area * ridge_rise
    else:
        # Generic polygon fallback
        z_ridge = z1 + ridge_rise
        ground_faces.append([(round(x, 3), round(y, 3), round(z0, 3)) for x, y in reversed(raw_coords)])
        for k in range(len(raw_coords)):
            a = raw_coords[k]
            b = raw_coords[(k + 1) % len(raw_coords)]
            wall_faces.append([(round(a[0], 3), round(a[1], 3), round(z0, 3)), (round(b[0], 3), round(b[1], 3), round(z0, 3)), (round(b[0], 3), round(b[1], 3), round(z1, 3)), (round(a[0], 3), round(a[1], 3), round(z1, 3))])
        roof_faces.append([(round(x, 3), round(y, 3), round(z1, 3)) for x, y in raw_coords])
        roof_vol = 0.0

    ridge_h = round(eave_h + ridge_rise, 2)
    vol_lod2 = vol_lod1 + roof_vol
    surfaces = {
        "GroundSurface": ground_faces,
        "WallSurface": wall_faces,
        "RoofSurface": roof_faces,
    }

    building["roof_type"] = roof_type
    building["roof_type_sl"] = ROOF_TYPE_LABELS_SL[roof_type]
    building["eave_height_m"] = round(eave_h, 2)
    building["ridge_height_m"] = ridge_h
    building["height_m"] = round(eave_h, 2)
    building["volume_lod1_m3"] = round(vol_lod1, 1)
    building["volume_lod2_m3"] = round(vol_lod2, 1)
    building["volume_m3"] = round(vol_lod2, 1)
    building["lod2_surfaces"] = surfaces
    return surfaces


def generate_settlement_concepts(
    site_info: dict[str, Any] | None,
    spatial_bundle: dict[str, Any],
    params: SettlementDesignParams | dict[str, Any] | None = None,
    *,
    mcda_result: dict[str, Any] | None = None,
    target_area_ha: float | None = None,
    max_buildings: int | None = None,
    only_concepts: tuple[str, ...] | None = None,
    app_mode: str | None = None,
    pip_rule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate Concepts A, B, and C (or subset) strictly inside the candidate site / drawn polygon in EPSG:3794 + WGS84.

    In Mode 1 (``compliant``), enforces active EUP/OPN PIP rules (allowed typologies, floors, height,
    FZ, FI, FZP, setbacks, spacing, parking, roof forms/pitch) and marks legally disallowed typologies
    as ``Nedopustna`` instead of force-generating buildings.
    In Mode 2 (``evaluate_opn``), allows hypothetical 3D scenarios with an explicit warning banner.
    """
    p = coerce_design_params(params)
    if target_area_ha is not None:
        p.max_site_area_ha = max(0.5, min(6.0, float(target_area_ha)))
    if site_info and site_info.get("is_custom_polygon"):
        p.is_custom_polygon = True
    if app_mode is not None:
        p.app_mode = "evaluate_opn" if str(app_mode) == "evaluate_opn" else "compliant"
    if pip_rule is not None:
        p.pip_rule = dict(pip_rule)

    eff_mode = p.app_mode
    eff_pip_rule = p.pip_rule if isinstance(p.pip_rule, dict) else None
    pip_dict = (eff_pip_rule.get("pip") or {}) if isinstance(eff_pip_rule, dict) else {}
    is_hypothetical_mode2 = eff_mode == "evaluate_opn"

    # Determine allowed typologies for Mode 1 enforcement
    allowed_typologies_m1: set[str] | None = None
    if eff_mode == "compliant" and isinstance(eff_pip_rule, dict):
        if eff_pip_rule.get("allowed_typologies") is not None:
            allowed_typologies_m1 = {str(t).upper() for t in (eff_pip_rule.get("allowed_typologies") or [])}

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

    full_site_poly = _extract_site_polygon_d96(site_info, mg)
    full_site_area_ha = round(float(full_site_poly.area) / 10000.0, 2)
    suit_arr = (
        np.asarray(mcda_result["suitability_score"].values, dtype=np.float32)
        if (mcda_result is not None and "suitability_score" in mcda_result)
        else None
    )

    if p.is_custom_polygon:
        site_poly, is_core_extracted = full_site_poly, False
    else:
        site_poly, is_core_extracted = extract_neighborhood_core(
            full_site_poly,
            suit_arr,
            mg,
            target_area_ha=p.max_site_area_ha,
        )

    site_area_m2 = float(site_poly.area)
    c = site_poly.centroid

    # Align rows along optimal solar/contour orientation
    site_slope = _sample_raster_at_en(slope_arr, mg, c.x, c.y, 2.0)
    site_aspect = _sample_raster_at_en(aspect_arr, mg, c.x, c.y, 180.0)
    if site_slope > 4.0:
        raw_rot = ((site_aspect - 180.0 + 180.0) % 360.0) - 180.0
        rot_deg = max(-35.0, min(35.0, raw_rot * 0.6))
    else:
        rot_deg = 0.0

    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    site_ring_wgs = _poly_to_wgs84_ring(site_poly, to_wgs)
    clon, clat = to_wgs(c.x, c.y)

    # Filter nearby existing OSM buildings within <= 250 m of site centroid, capped at 200 nearest
    existing_candidates: list[tuple[float, dict[str, Any]]] = []
    for b in (spatial_bundle.get("vectors") or {}).get("buildings", []):
        ring = b.get("polygon_wgs84")
        if not ring or len(ring) < 3:
            continue
        bx, by = to_d96(ring[0][0], ring[0][1])
        dist = math.hypot(bx - c.x, by - c.y)
        if dist <= 250.0:
            try:
                ex_poly_d96 = Polygon([to_d96(pt[0], pt[1]) for pt in ring])
                if not ex_poly_d96.is_valid:
                    ex_poly_d96 = ex_poly_d96.buffer(0)
            except Exception:
                ex_poly_d96 = None
            existing_candidates.append(
                (
                    dist,
                    {
                        "polygon": [[float(pt[0]), float(pt[1])] for pt in ring],
                        "poly_d96": ex_poly_d96,
                        "height_m": float(b.get("height_m", 8.0)),
                        "label": f"Obstoječa stavba ({b.get('building_type', 'OSM')})",
                    },
                )
            )
    existing_candidates.sort(key=lambda item: item[0])
    existing_ctx = [item[1] for item in existing_candidates[:200]]

    concepts: dict[str, dict[str, Any]] = {}
    permissible_concepts: list[str] = []
    inadmissible_concepts: list[str] = []
    target_keys = tuple(k for k in (only_concepts or ("A", "B", "C")) if k in CONCEPT_SPECS) or ("A", "B", "C")
    pip_roof_forms = [str(rf) for rf in (pip_dict.get("roof_forms") or []) if rf in ROOF_TYPE_LABELS_SL]
    pip_roof_pitch = pip_dict.get("roof_pitch_deg")

    for ckey in target_keys:
        if allowed_typologies_m1 is not None and ckey not in allowed_typologies_m1:
            inadmissible_concepts.append(ckey)
            pnrp_lbl = str((eff_pip_rule or {}).get("pnrp_code") or "OPN")
            eup_lbl = str((eff_pip_rule or {}).get("eup_code") or "")
            al_str = ", ".join(sorted(allowed_typologies_m1)) if allowed_typologies_m1 else "nobena stanovanjska tipologija"
            inadm_reason = (
                f"Zasnova {ckey} ({CONCEPT_SPECS[ckey]['short_sl']}) na območju PNRP **{pnrp_lbl}**"
                f"{f' (EUP {eup_lbl})' if eup_lbl else ''} po aktivnih prostorskih pogojih (PIP) **ni dopustna** "
                f"(dopustne tipologije: {al_str})."
            )
            concepts[ckey] = {
                "key": ckey,
                "spec": _effective_building_spec(ckey, p),
                "is_permissible": False,
                "status_sl": "Nedopustna",
                "inadmissible_reason_sl": inadm_reason,
                "proposed_buildings": [],
                "proposed_roads": [],
                "proposed_parking": [],
                "proposed_green_spaces": [
                    {"poly_d96": site_poly, "polygon_wgs84": site_ring_wgs, "area_m2": round(site_area_m2, 1)}
                ],
                "road_length_m": 0.0,
                "road_area_m2": 0.0,
                "parking_area_m2": 0.0,
                "surface_parking_area_m2": 0.0,
                "total_parking_spaces": 0,
                "underground_parking_spaces": 0,
                "green_area_m2": round(site_area_m2, 1),
                "site_area_m2": round(site_area_m2, 1),
                "orientation_deg": round(rot_deg, 1),
                "target_units": int(p.target_units),
                "achieved_units": 0,
                "target_met": False,
                "limiting_factor": "Nedopustna tipologija po OPN / PIP",
                "earthwork_balance": {"cut_m3": 0.0, "fill_m3": 0.0, "net_balance_m3": 0.0},
                "site_poly_d96": site_poly,
            }
            continue

        permissible_concepts.append(ckey)
        placed = _place_concept_buildings(
            site_poly,
            ckey,
            rot_deg,
            p,
            hard_cap_override=max_buildings,
        )
        spec = placed["spec"]
        bldgs_d96 = placed["buildings_d96"]
        roads_d96 = placed["roads_d96"]
        parking_d96 = placed["parking_d96"]

        eff_park_ratio = (
            max(float(p.parking_per_unit), float(pip_dict["parking_per_unit"]))
            if (eff_mode == "compliant" and p.enforce_pip_limits and pip_dict.get("parking_per_unit") is not None)
            else float(p.parking_per_unit)
        )

        proposed_buildings: list[dict[str, Any]] = []
        for idx, bp in enumerate(bldgs_d96, start=1):
            bc = bp.centroid
            blon, blat = to_wgs(bc.x, bc.y)
            slp = round(_sample_raster_at_en(slope_arr, mg, bc.x, bc.y, 2.5), 2)
            sol = round(_sample_raster_at_en(solar_arr, mg, bc.x, bc.y, 75.0), 1)
            units_b = int(spec["units_per_bldg"])
            park_b = int(math.ceil(units_b * eff_park_ratio))

            if ckey == "A":
                roof_t = "gable" if (idx % 2 == 1) else "hip"
            elif ckey == "B":
                roof_t = "gable"
            else:
                roof_t = "flat_parapet"

            # Enforce PIP allowed roof form in Mode 1 when specified
            if eff_mode == "compliant" and p.enforce_pip_limits and pip_roof_forms and roof_t not in pip_roof_forms:
                roof_t = pip_roof_forms[0]

            proposed_buildings.append(
                {
                    "id": f"GN-{ckey}-{idx:02d}",
                    "concept_key": ckey,
                    "typology_sl": str(spec.get("typology_sl", spec["name_sl"])),
                    "row_angle_deg": round(rot_deg, 1),
                    "roof_type": roof_t,
                    "roof_type_sl": ROOF_TYPE_LABELS_SL[roof_t],
                    "pip_roof_pitch_deg": pip_roof_pitch if (eff_mode == "compliant" and p.enforce_pip_limits) else None,
                    "pip_max_ridge_m": spec.get("pip_max_ridge_m"),
                    "poly_d96": bp,
                    "polygon_wgs84": _poly_to_wgs84_ring(bp, to_wgs),
                    "centroid_d96": (round(float(bc.x), 2), round(float(bc.y), 2)),
                    "centroid_wgs84": (round(float(blat), 6), round(float(blon), 6)),
                    "height_m": float(spec["height_m"]),
                    "eave_height_m": float(spec["height_m"]),
                    "ridge_height_m": float(spec["height_m"]),
                    "floors": int(spec["floors"]),
                    "floors_sl": _format_floors_sl(int(spec["floors"])),
                    "units": units_b,
                    "parking_spaces": park_b,
                    "btp_m2": float(spec["btp_per_bldg"]),
                    "footprint_m2": round(float(bp.area), 1),
                    "volume_lod1_m3": round(float(bp.area) * float(spec["height_m"]), 1),
                    "volume_lod2_m3": round(float(bp.area) * float(spec["height_m"]), 1),
                    "volume_m3": round(float(bp.area) * float(spec["height_m"]), 1),
                    "base_elev_m": 0.0,
                    "z_pad_m": 0.0,
                    "slope_deg": slp,
                    "solar_index": sol,
                    "cut_m3": 0.0,
                    "fill_m3": 0.0,
                    "net_balance_m3": 0.0,
                    "cut_fill_m3": 0.0,
                    "solar_unshaded_pct": 100.0,
                    "daily_sun_hours": 0.0,
                    "lod2_surfaces": None,
                }
            )

        proposed_roads = [
            {"poly_d96": r, "polygon_wgs84": _poly_to_wgs84_ring(r, to_wgs), "area_m2": round(float(r.area), 1)}
            for r in roads_d96
        ]
        proposed_parking = [
            {"poly_d96": pk, "polygon_wgs84": _poly_to_wgs84_ring(pk, to_wgs), "area_m2": round(float(pk.area), 1)}
            for pk in parking_d96
        ]

        # Separate cut/fill earthwork integration on 2 m interpolated DEM sub-grid
        ew_balance = compute_cut_fill_balance(
            proposed_buildings,
            proposed_roads,
            spatial_bundle,
            pad_strategy=p.pad_strategy,
        )

        # Build exact LoD 2 3D geometry (GroundSurface, WallSurface, RoofSurface) using exact z_pad_m
        for b_item in proposed_buildings:
            build_lod2_building_geometry(b_item)

        road_area_m2 = float(sum(r.area for r in roads_d96))
        parking_surf_m2 = float(sum(pk.area for pk in parking_d96))

        # Contiguous green space = site minus buildings, roads, and surface parking bays
        occ_list = bldgs_d96 + roads_d96 + parking_d96
        occupied = unary_union(occ_list) if occ_list else None
        green_geom = site_poly.difference(occupied) if occupied is not None else site_poly
        green_polys_d96: list[Polygon] = []
        if not green_geom.is_empty:
            if green_geom.geom_type == "Polygon":
                green_polys_d96 = [green_geom]
            elif green_geom.geom_type == "MultiPolygon":
                green_polys_d96 = [g for g in green_geom.geoms if g.area > 15.0]

        green_area_m2 = float(sum(g.area for g in green_polys_d96))
        proposed_green = [
            {"poly_d96": g, "polygon_wgs84": _poly_to_wgs84_ring(g, to_wgs), "area_m2": round(float(g.area), 1)}
            for g in green_polys_d96
        ]

        concepts[ckey] = {
            "key": ckey,
            "spec": spec,
            "is_permissible": True,
            "status_sl": "Dopustna" if not is_hypothetical_mode2 else "Hipotetična (Način 2)",
            "inadmissible_reason_sl": "",
            "proposed_buildings": proposed_buildings,
            "proposed_roads": proposed_roads,
            "proposed_parking": proposed_parking,
            "proposed_green_spaces": proposed_green,
            "road_length_m": placed["road_length_m"],
            "road_area_m2": round(road_area_m2, 1),
            "parking_area_m2": placed["parking_area_m2"],
            "surface_parking_area_m2": round(parking_surf_m2, 1),
            "total_parking_spaces": placed["total_parking_spaces"],
            "underground_parking_spaces": placed["underground_parking_spaces"],
            "green_area_m2": round(green_area_m2, 1),
            "site_area_m2": round(site_area_m2, 1),
            "orientation_deg": round(rot_deg, 1),
            "target_units": placed["target_units"],
            "achieved_units": placed["achieved_units"],
            "target_met": placed["target_met"],
            "limiting_factor": placed["limiting_factor"],
            "earthwork_balance": ew_balance,
            "site_poly_d96": site_poly,
        }

    return {
        "concepts": concepts,
        "permissible_concepts": permissible_concepts,
        "inadmissible_concepts": inadmissible_concepts,
        "app_mode": eff_mode,
        "pip_rule": eff_pip_rule,
        "is_hypothetical_mode2": is_hypothetical_mode2,
        "mode2_warning_sl": HYPOTHETICAL_MODE2_WARNING_SL if is_hypothetical_mode2 else "",
        "design_params": p.to_dict(),
        "site_poly_d96": site_poly,
        "site_ring_wgs84": site_ring_wgs,
        "site_area_m2": round(site_area_m2, 1),
        "site_area_ha": round(site_area_m2 / 10000.0, 2),
        "full_site_area_ha": full_site_area_ha,
        "is_core_extracted": is_core_extracted,
        "is_custom_polygon": bool(p.is_custom_polygon),
        "target_area_ha": round(float(p.max_site_area_ha), 2),
        "centroid_d96": (round(float(c.x), 1), round(float(c.y), 1)),
        "centroid_wgs84": (round(float(clat), 5), round(float(clon), 5)),
        "existing_buildings": existing_ctx,
        "site_label": (site_info or {}).get("label", "Izbrano kandidatno območje"),
    }


# ---------------------------------------------------------------------------
# 3. Hourly Astronomical Solar Insolation (Neighbor Shadows + DEM Horizon)
# ---------------------------------------------------------------------------
def _project_shadow_polygon(
    poly_d96: Polygon,
    height_m: float,
    alt_deg: float,
    az_deg: float,
    *,
    max_len_m: float = 120.0,
) -> Polygon | None:
    if alt_deg <= 2.0 or poly_d96 is None or poly_d96.is_empty:
        return None
    length_m = min(float(max_len_m), float(height_m) / math.tan(math.radians(alt_deg)))
    opp_rad = math.radians((az_deg + 180.0) % 360.0)
    dx = length_m * math.sin(opp_rad)
    dy = length_m * math.cos(opp_rad)
    base_pts = list(poly_d96.exterior.coords)[:-1]
    shifted_pts = [(x + dx, y + dy) for x, y in base_pts]
    hull = MultiPoint(base_pts + shifted_pts).convex_hull
    return hull.difference(poly_d96)


def _compute_terrain_horizon_factors(
    bldg_centers_e: np.ndarray,
    bldg_mid_z: np.ndarray,
    alt_deg: float,
    az_deg: float,
    elev_arr: np.ndarray,
    master_grid: dict[str, Any],
) -> np.ndarray:
    """Vectorized DEM horizon check along sun azimuth ``az_deg`` for all buildings simultaneously."""
    n_b = bldg_centers_e.shape[0]
    if n_b == 0:
        return np.ones(0, dtype=np.float32)

    x0, y0, x1, y1 = [float(v) for v in master_grid["bbox_3794"]]
    res = float(master_grid["resolution_m"])
    h_grid, w_grid = elev_arr.shape
    dists = np.array([40.0, 80.0, 140.0, 220.0, 320.0, 450.0, 650.0, 900.0, 1200.0, 1600.0], dtype=np.float64)

    az_rad = math.radians(az_deg)
    ux = math.sin(az_rad)
    uy = math.cos(az_rad)

    # Shape: (n_b, n_dists)
    rx = bldg_centers_e[:, 0:1] + ux * dists[None, :]
    ry = bldg_centers_e[:, 1:2] + uy * dists[None, :]

    in_bounds = (rx >= x0) & (rx <= x1) & (ry >= y0) & (ry <= y1)
    cols = np.clip(np.round((rx - x0) / res - 0.5).astype(np.int32), 0, w_grid - 1)
    rows = np.clip(np.round((y1 - ry) / res - 0.5).astype(np.int32), 0, h_grid - 1)
    z_ray = elev_arr[rows, cols].astype(np.float64)
    valid = in_bounds & np.isfinite(z_ray)

    dz = np.where(valid, z_ray - bldg_mid_z[:, None], -9999.0)
    angles_deg = np.degrees(np.arctan2(dz, dists[None, :]))
    max_horizon = np.max(angles_deg, axis=1)

    # Smooth 1.5° penumbra around terrain horizon ridge
    factors = np.clip((float(alt_deg) - (max_horizon - 1.5)) / 1.5, 0.0, 1.0)
    return factors.astype(np.float32)


def compute_hourly_solar_insolation(
    buildings: list[dict[str, Any]],
    existing_buildings: list[dict[str, Any]] | None,
    spatial_bundle: dict[str, Any],
    season: str = "winter",
) -> dict[str, Any]:
    """Compute true hourly astronomical solar insolation (06:00–19:00) with neighbor shadows + DEM horizon checks."""
    mg = spatial_bundle["master_grid"]
    lat_deg = float(mg["center_lat"])
    elev_arr = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)
    n_b = len(buildings)

    all_polys = [b["poly_d96"] for b in buildings]
    all_heights = [float(b["height_m"]) for b in buildings]
    all_areas = [max(1.0, float(p.area)) for p in all_polys]
    bldg_centers = (
        np.array([[float(p.centroid.x), float(p.centroid.y)] for p in all_polys], dtype=np.float64)
        if n_b > 0
        else np.zeros((0, 2), dtype=np.float64)
    )
    bldg_mid_z = (
        np.array([float(b.get("base_elev_m", 150.0)) + 0.5 * float(b["height_m"]) for b in buildings], dtype=np.float64)
        if n_b > 0
        else np.zeros(0, dtype=np.float64)
    )

    # Prepare nearby existing buildings as shadow casters in EPSG:3794
    ex_casters: list[tuple[Polygon, float]] = []
    if existing_buildings:
        to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
        for eb in existing_buildings:
            ep = eb.get("poly_d96")
            if ep is None and eb.get("polygon"):
                try:
                    ep = Polygon([to_d96(pt[0], pt[1]) for pt in eb["polygon"]])
                    if not ep.is_valid:
                        ep = ep.buffer(0)
                except Exception:
                    ep = None
            if ep is not None and not ep.is_empty and ep.geom_type == "Polygon":
                ex_casters.append((ep, float(eb.get("height_m", 8.0))))

    bldg_sun_hours = np.zeros(n_b, dtype=np.float64)
    hourly_profile: list[dict[str, Any]] = []
    poly_tree = STRtree(all_polys) if n_b > 0 else None

    for hr in range(6, 20):
        alt_d, az_d = compute_sun_position(season, float(hr), lat_deg)
        if alt_d <= 5.0:
            continue

        if n_b == 0:
            hourly_profile.append(
                {
                    "hour": hr,
                    "hour_label": f"{hr:02d}:00",
                    "sun_alt_deg": alt_d,
                    "sun_az_deg": az_d,
                    "unshaded_pct": 100.0,
                    "terrain_unshaded_pct": 100.0,
                }
            )
            continue

        # 1. DEM horizon shading
        terrain_factors = _compute_terrain_horizon_factors(
            bldg_centers, bldg_mid_z, alt_d, az_d, elev_arr, mg
        )

        # 2. Neighbor shadow overlaps (proposed + existing buildings) using STRtree
        shaded_frac = np.zeros(n_b, dtype=np.float64)
        overlapping_shadows: list[list[Polygon]] = [[] for _ in range(n_b)]

        # Proposed building shadows
        for j, (p_src, h_src) in enumerate(zip(all_polys, all_heights)):
            sh = _project_shadow_polygon(p_src, h_src, alt_d, az_d, max_len_m=120.0)
            if sh is None or sh.is_empty:
                continue
            for cand_idx in poly_tree.query(sh):
                i = int(cand_idx)
                if i == j:
                    continue
                bp = all_polys[i]
                if p_src.touches(bp):
                    continue
                if sh.intersects(bp):
                    inter = sh.intersection(bp)
                    if not inter.is_empty and inter.area > 1.0:
                        overlapping_shadows[i].append(inter)

        # Nearby existing OSM building shadows
        for ep, eh in ex_casters:
            sh = _project_shadow_polygon(ep, eh, alt_d, az_d, max_len_m=120.0)
            if sh is None or sh.is_empty:
                continue
            for cand_idx in poly_tree.query(sh):
                i = int(cand_idx)
                bp = all_polys[i]
                if sh.intersects(bp):
                    inter = sh.intersection(bp)
                    if not inter.is_empty and inter.area > 1.0:
                        overlapping_shadows[i].append(inter)

        for i in range(n_b):
            if overlapping_shadows[i]:
                ov = (
                    overlapping_shadows[i][0]
                    if len(overlapping_shadows[i]) == 1
                    else unary_union(overlapping_shadows[i])
                )
                shaded_frac[i] = min(1.0, float(ov.area) / all_areas[i])

        unshaded_h = np.clip((1.0 - shaded_frac) * terrain_factors, 0.0, 1.0)
        bldg_sun_hours += unshaded_h

        hourly_profile.append(
            {
                "hour": hr,
                "hour_label": f"{hr:02d}:00",
                "sun_alt_deg": alt_d,
                "sun_az_deg": az_d,
                "unshaded_pct": round(float(np.mean(unshaded_h)) * 100.0, 1),
                "terrain_unshaded_pct": round(float(np.mean(terrain_factors)) * 100.0, 1),
            }
        )

    max_possible_sun_hours = float(len(hourly_profile))
    if n_b > 0 and max_possible_sun_hours > 0.0:
        per_bldg_pct = np.clip((bldg_sun_hours / max_possible_sun_hours) * 100.0, 0.0, 100.0)
        for i in range(n_b):
            buildings[i]["daily_sun_hours"] = round(float(bldg_sun_hours[i]), 2)
            buildings[i]["solar_unshaded_pct"] = round(float(per_bldg_pct[i]), 1)
        daily_sun_hours = float(np.mean(bldg_sun_hours))
        daily_unshaded_pct = float(np.mean(per_bldg_pct))
    else:
        daily_sun_hours = max_possible_sun_hours
        daily_unshaded_pct = 100.0

    return {
        "season": season,
        "daily_sun_hours": round(daily_sun_hours, 2),
        "max_possible_sun_hours": round(max_possible_sun_hours, 1),
        "daily_unshaded_pct": round(daily_unshaded_pct, 1),
        "hourly_profile": hourly_profile,
        "per_building_sun_hours": [round(float(v), 2) for v in bldg_sun_hours],
    }


# ---------------------------------------------------------------------------
# 4. Quantitative Concept Evaluation (Hourly Solar, Cut/Fill Balance, FZ/FI/FZP)
# ---------------------------------------------------------------------------
def evaluate_settlement_concepts(
    gen_bundle: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    season: str = "winter",
    hour: float = 12.0,
) -> dict[str, Any]:
    """Evaluate Concepts A, B, and C across hourly solar insolation, separate cut/fill balance, parking, and land use."""
    lat_deg = float(spatial_bundle["master_grid"]["center_lat"])
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    site_area_m2 = max(1.0, float(gen_bundle["site_area_m2"]))
    site_area_ha = site_area_m2 / 10000.0
    existing_ctx = gen_bundle.get("existing_buildings") or []
    disp_alt, disp_az = compute_sun_position(season, hour, lat_deg)

    evaluations: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for ckey in [k for k in ("A", "B", "C") if k in gen_bundle["concepts"]]:
        concept = gen_bundle["concepts"][ckey]
        is_perm = bool(concept.get("is_permissible", True))
        bldgs = concept["proposed_buildings"]
        n_b = len(bldgs)
        n_units = sum(int(b["units"]) for b in bldgs)
        target_units = int(concept.get("target_units", n_units))
        target_met = bool(concept.get("target_met", n_units >= target_units)) and is_perm
        limiting_factor = str(concept.get("limiting_factor", "Cilj dosežen"))
        total_parking_spaces = int(concept.get("total_parking_spaces", math.ceil(n_units * 1.5)))
        parking_area_m2 = float(concept.get("parking_area_m2", total_parking_spaces * 25.0))
        surface_parking_area_m2 = float(concept.get("surface_parking_area_m2", 0.0))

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

        ew = concept.get("earthwork_balance") or {}
        cut_m3 = float(ew.get("cut_m3", sum(float(b.get("cut_m3", 0.0)) for b in bldgs)))
        fill_m3 = float(ew.get("fill_m3", sum(float(b.get("fill_m3", 0.0)) for b in bldgs)))
        net_balance_m3 = cut_m3 - fill_m3
        total_earthwork_m3 = cut_m3 + fill_m3
        izkop_per_unit = cut_m3 / max(1, n_units)
        nasip_per_unit = fill_m3 / max(1, n_units)
        cf_per_unit = total_earthwork_m3 / max(1, n_units)
        mean_terrain_solar = float(np.mean([float(b["solar_index"]) for b in bldgs])) if bldgs else 70.0

        # Hourly astronomical solar insolation (neighbor shadows + DEM horizon)
        solar_res = compute_hourly_solar_insolation(bldgs, existing_ctx, spatial_bundle, season=season)
        daily_sun_h = float(solar_res["daily_sun_hours"]) if is_perm and n_b > 0 else 0.0
        max_poss_sun_h = float(solar_res["max_possible_sun_hours"])
        daily_unsh_pct = float(solar_res["daily_unshaded_pct"]) if is_perm and n_b > 0 else 0.0
        hourly_profile = solar_res["hourly_profile"]

        # Display shadow polygons at requested (season, hour) for PyDeck 3D map
        disp_shadows_wgs: list[dict[str, Any]] = []
        for b in bldgs:
            sh = _project_shadow_polygon(b["poly_d96"], float(b["height_m"]), disp_alt, disp_az, max_len_m=90.0)
            if sh is not None and not sh.is_empty and sh.geom_type == "Polygon":
                disp_shadows_wgs.append({"polygon": _poly_to_wgs84_ring(sh, to_wgs)})

        # Normalized sub-scores (0–100) for composite comparison
        if not is_perm or n_b == 0:
            solar_score = 0.0
            relief_score = 0.0
            green_score = 0.0
            landuse_score = 0.0
            composite_score = 0.0
        else:
            solar_score = float(np.clip(0.70 * daily_unsh_pct + 0.30 * mean_terrain_solar, 0.0, 100.0))
            relief_score = float(np.clip(100.0 - mean_slope * 3.5 - min(40.0, cf_per_unit * 0.35), 15.0, 100.0))
            green_score = float(np.clip((fzp_pct / 75.0) * 100.0, 20.0, 100.0))
            target_ratio = min(1.0, float(n_units) / max(1.0, float(target_units)))
            density_score = float(np.clip(30.0 + 40.0 * target_ratio + min(30.0, density_u_ha * 0.9), 30.0, 100.0))
            landuse_score = float(np.clip(0.55 * green_score + 0.45 * density_score - road_area_pct * 0.3, 15.0, 100.0))
            composite_score = round(0.35 * solar_score + 0.30 * relief_score + 0.35 * landuse_score, 1)

        ev = {
            "key": ckey,
            "name_sl": concept["spec"]["name_sl"],
            "short_sl": concept["spec"]["short_sl"],
            "is_permissible": is_perm,
            "status_sl": str(concept.get("status_sl", "Dopustna" if is_perm else "Nedopustna")),
            "inadmissible_reason_sl": str(concept.get("inadmissible_reason_sl", "")),
            "n_buildings": n_b,
            "n_units": n_units,
            "target_units": target_units,
            "achieved_units": n_units,
            "target_met": target_met,
            "limiting_factor": limiting_factor,
            "total_parking_spaces": total_parking_spaces,
            "parking_area_m2": round(parking_area_m2, 1),
            "surface_parking_area_m2": round(surface_parking_area_m2, 1),
            "underground_parking_spaces": int(concept.get("underground_parking_spaces", 0)),
            "total_btp_m2": round(total_btp, 0),
            "density_units_per_ha": round(density_u_ha, 1),
            "fz": round(fz, 3),
            "fi": round(fi, 2),
            "fzp_pct": round(fzp_pct, 1),
            "road_length_m": concept["road_length_m"],
            "road_area_pct": round(road_area_pct, 1),
            "mean_building_slope_deg": round(mean_slope, 1),
            "max_building_slope_deg": round(max_slope, 1),
            "cut_m3": round(cut_m3, 1),
            "fill_m3": round(fill_m3, 1),
            "net_balance_m3": round(net_balance_m3, 1),
            "total_earthwork_m3": round(total_earthwork_m3, 1),
            "izkop_na_stanovanje_m3": round(izkop_per_unit, 1),
            "nasip_na_stanovanje_m3": round(nasip_per_unit, 1),
            # Backward-compatible keys
            "total_cut_fill_m3": round(total_earthwork_m3, 0),
            "cut_fill_per_unit_m3": round(cf_per_unit, 1),
            "unshaded_pct": round(daily_unsh_pct, 1),
            "direct_sun_hours": round(daily_sun_h, 2),
            "daily_sun_hours": round(daily_sun_h, 2),
            "max_possible_sun_hours": round(max_poss_sun_h, 1),
            "daily_unshaded_pct": round(daily_unsh_pct, 1),
            "hourly_profile": hourly_profile,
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
                "Zasnova": concept["spec"]["short_sl"] if is_perm else f"❌ {concept['spec']['short_sl']} (Nedopustna)",
                "Pravna dopustnost": ev["status_sl"],
                "Stanovanja (doseženo / cilj)": f"{n_units} / {target_units}" if is_perm else "— (Nedopustna)",
                "Stavbe": n_b,
                "Parkirišča [PM]": total_parking_spaces,
                "BTP [m²]": int(round(total_btp)),
                "FZ": ev["fz"],
                "FI": ev["fi"],
                "FZP [%]": ev["fzp_pct"],
                "Dnevno sonce": f"{daily_sun_h:.1f} h ({daily_unsh_pct:.0f} %)" if (is_perm and n_b > 0) else "—",
                "Izkop [m³]": int(round(cut_m3)),
                "Nasip [m³]": int(round(fill_m3)),
                "Bilanca [m³]": f"{net_balance_m3:+.0f}",
                "Status cilja": limiting_factor,
                "Skupna ocena": composite_score if is_perm else None,
            }
        )

    perm_keys = [k for k in evaluations if evaluations[k]["is_permissible"] and evaluations[k]["n_buildings"] > 0]
    if not perm_keys:
        perm_keys = [k for k in evaluations if evaluations[k]["is_permissible"]]
    req_target_u = int((gen_bundle.get("design_params") or {}).get("target_units", 40))
    if req_target_u <= 2 and "A" in perm_keys and evaluations["A"]["n_buildings"] > 0:
        best_key = "A"
    else:
        best_key = max(perm_keys, key=lambda k: evaluations[k]["composite_score"]) if perm_keys else next(iter(evaluations.keys()))
    best_ev = evaluations[best_key]
    if best_ev["is_permissible"] and best_ev["n_buildings"] > 0:
        if req_target_u == 1 and best_key == "A":
            reason_sl = (
                f"Za zahtevo postavitve **1 enodružinske hiše** je neposredno izbrana **{best_ev['name_sl']}** "
                f"(1 stavba / 1 stanovanje, {best_ev['daily_sun_hours']:.1f} h/dan sonca, "
                f"izkop {best_ev['cut_m3']:.0f} m³, nasip {best_ev['fill_m3']:.0f} m³, "
                f"{best_ev['fzp_pct']:.1f} % zelenih površin FZP, ocena **{best_ev['composite_score']:.1f} / 100**)."
            )
        else:
            reason_sl = (
                f"Na podlagi urne analize osončenosti ({best_ev['daily_sun_hours']:.1f} h/dan oz. {best_ev['daily_unshaded_pct']:.0f} % "
                f"nezasenčenih fasad), bilance zemeljskih del (izkop {best_ev['cut_m3']:.0f} m³, nasip {best_ev['fill_m3']:.0f} m³) "
                f"in deleža zelenih površin ({best_ev['fzp_pct']:.1f} % FZP) dosega najvišjo skupno oceno "
                f"**{best_ev['name_sl']}** ({best_ev['composite_score']:.1f} / 100)."
            )
    else:
        reason_sl = (
            "Na izbranem območju nobena izmed ocenjevanih urbanističnih zasnov ni omogočila skladne postavitve stavb "
            "glede na aktivne prostorske izvedbene pogoje (PIP) in obliko območja."
        )

    is_hyp_m2 = bool(gen_bundle.get("is_hypothetical_mode2"))
    return {
        "evaluations": evaluations,
        "comparison_df": pd.DataFrame(rows),
        "recommended_key": best_key,
        "recommended_reason_sl": reason_sl,
        "is_hypothetical_mode2": is_hyp_m2,
        "mode2_warning_sl": HYPOTHETICAL_MODE2_WARNING_SL if is_hyp_m2 else "",
        "season": season,
        "hour": float(hour),
        "sun_alt_deg": disp_alt,
        "sun_az_deg": disp_az,
    }


# ---------------------------------------------------------------------------
# 4b. Semantic Building Records & 5-Rule Topological Validation Engine
# ---------------------------------------------------------------------------
def _building_topology_status_sl(bldg_id: str, topology_report: dict[str, Any] | None) -> tuple[bool, str]:
    if not topology_report:
        return True, "Ni preverjeno"
    issues = (topology_report.get("issues_by_building") or {}).get(bldg_id) or []
    if not issues:
        return True, "✅ Skladno (5/5 pravil)"
    return False, "❌ Napake: " + "; ".join(issues)


def get_building_semantic_record(
    building: dict[str, Any],
    topology_report: dict[str, Any] | None = None,
    *,
    lod_level: str = "LoD 2",
) -> dict[str, Any]:
    """Build a complete structured semantic attribute record for a single proposed building."""
    bid = str(building["id"])
    ckey = str(building.get("concept_key", "A"))
    typology_sl = str(building.get("typology_sl") or CONCEPT_SPECS.get(ckey, {}).get("typology_sl", "Stanovanjski objekt"))
    roof_sl = str(building.get("roof_type_sl") or ROOF_TYPE_LABELS_SL.get(str(building.get("roof_type", "gable")), "Dvokapnica"))
    c_d96 = building.get("centroid_d96")
    if not c_d96 and building.get("poly_d96") is not None:
        pt = building["poly_d96"].centroid
        c_d96 = (round(float(pt.x), 2), round(float(pt.y), 2))
    c_wgs = building.get("centroid_wgs84")
    if not c_wgs and c_d96:
        to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
        lon, lat = to_wgs(c_d96[0], c_d96[1])
        c_wgs = (round(float(lat), 6), round(float(lon), 6))

    eave_h = float(building.get("eave_height_m", building.get("height_m", 7.5)))
    ridge_h = float(building.get("ridge_height_m", eave_h))
    vol_lod1 = float(building.get("volume_lod1_m3", float(building.get("footprint_m2", 0.0)) * eave_h))
    vol_lod2 = float(building.get("volume_lod2_m3", vol_lod1))
    if lod_level == "LoD 0":
        active_vol = 0.0
    elif lod_level == "LoD 1":
        active_vol = vol_lod1
    else:
        active_vol = vol_lod2

    cut_m3 = float(building.get("cut_m3", 0.0))
    fill_m3 = float(building.get("fill_m3", 0.0))
    net_m3 = float(building.get("net_balance_m3", cut_m3 - fill_m3))
    topo_ok, topo_status = _building_topology_status_sl(bid, topology_report)
    floors_n = int(building.get("floors", 2))
    floors_sl = str(building.get("floors_sl") or _format_floors_sl(floors_n))

    return {
        "id": bid,
        "typology_and_roof": f"{typology_sl} · {roof_sl} ({lod_level})",
        "typology_sl": typology_sl,
        "roof_type": str(building.get("roof_type", "gable")),
        "roof_type_sl": roof_sl,
        "lod_level": lod_level,
        "d96_e": round(float(c_d96[0]), 2) if c_d96 else 0.0,
        "d96_n": round(float(c_d96[1]), 2) if c_d96 else 0.0,
        "d96_str": f"E {c_d96[0]:.2f} m, N {c_d96[1]:.2f} m" if c_d96 else "—",
        "wgs84_lat": round(float(c_wgs[0]), 6) if c_wgs else 0.0,
        "wgs84_lon": round(float(c_wgs[1]), 6) if c_wgs else 0.0,
        "wgs84_str": f"{c_wgs[0]:.6f}° N, {c_wgs[1]:.6f}° E" if c_wgs else "—",
        "z_pad_m": round(float(building.get("z_pad_m", building.get("base_elev_m", 0.0))), 2),
        "eave_height_m": round(eave_h, 2),
        "ridge_height_m": round(ridge_h, 2),
        "floors": floors_n,
        "floors_sl": floors_sl,
        "footprint_m2": round(float(building.get("footprint_m2", 0.0)), 1),
        "btp_m2": round(float(building.get("btp_m2", 0.0)), 1),
        "volume_lod1_m3": round(vol_lod1, 1),
        "volume_lod2_m3": round(vol_lod2, 1),
        "volume_m3": round(active_vol, 1),
        "units": int(building.get("units", 1)),
        "parking_spaces": int(building.get("parking_spaces", math.ceil(int(building.get("units", 1)) * 1.5))),
        "daily_sun_hours": round(float(building.get("daily_sun_hours", 0.0)), 2),
        "daily_unshaded_pct": round(float(building.get("solar_unshaded_pct", 100.0)), 1),
        "slope_deg": round(float(building.get("slope_deg", 0.0)), 1),
        "cut_m3": round(cut_m3, 1),
        "fill_m3": round(fill_m3, 1),
        "net_balance_m3": round(net_m3, 1),
        "topology_valid": topo_ok,
        "topology_status": topo_status,
    }


def build_buildings_semantic_dataframe(
    concept: dict[str, Any],
    topology_report: dict[str, Any] | None = None,
    *,
    lod_level: str = "LoD 2",
) -> pd.DataFrame:
    """Export all proposed buildings' semantic attributes as a clean Slovenian DataFrame for display & CSV download."""
    rows: list[dict[str, Any]] = []
    for b in concept.get("proposed_buildings") or []:
        rec = get_building_semantic_record(b, topology_report=topology_report, lod_level=lod_level)
        rows.append(
            {
                "ID objekta": rec["id"],
                "Tipologija in streha": rec["typology_and_roof"],
                "D96/TM E [m]": rec["d96_e"],
                "D96/TM N [m]": rec["d96_n"],
                "WGS84 φ [°]": rec["wgs84_lat"],
                "WGS84 λ [°]": rec["wgs84_lon"],
                "Kota platoja [m n.m.]": rec["z_pad_m"],
                "Etažnost": rec["floors_sl"],
                "Višina kapi [m]": rec["eave_height_m"],
                "Višina slemena [m]": rec["ridge_height_m"],
                "Tloris [m²]": rec["footprint_m2"],
                "BTP [m²]": rec["btp_m2"],
                f"Prostornina ({lod_level}) [m³]": rec["volume_m3"],
                "Stanovanja": rec["units"],
                "Parkirišča [PM]": rec["parking_spaces"],
                "Dnevno sonce [h/dan]": rec["daily_sun_hours"],
                "Nezasenčenost [%]": rec["daily_unshaded_pct"],
                "Izkop [m³]": rec["cut_m3"],
                "Nasip [m³]": rec["fill_m3"],
                "Bilanca [m³]": rec["net_balance_m3"],
                "Topološka kontrola": rec["topology_status"],
            }
        )
    return pd.DataFrame(rows)


def run_topological_validation(
    concept: dict[str, Any],
    site_info: dict[str, Any] | None,
    spatial_bundle: dict[str, Any],
    params: SettlementDesignParams | dict[str, Any] | None = None,
    *,
    max_road_access_m: float = 45.0,
    max_terrain_delta_m: float = 3.5,
    existing_buildings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run 5 deterministic Geoinformatics II topological rules on every proposed building in ``concept``.

    Rules checked:
    1. ``overlap``: intersection area > 0.05 m² with other proposed or existing OSM buildings.
    2. ``spacing_setback``: distance < ``min_building_spacing_m - 0.1`` (exempting touching Concept B party walls)
       or distance to site exterior < ``min_boundary_setback_m - 0.1``.
    3. ``road_access``: Euclidean distance to proposed roads or nearby OSM roads <= ``max_road_access_m``.
    4. ``terrain_fit``: finite DEM under footprint, ``max(|z_dem - z_pad_m|) <= max_terrain_delta_m``, and ``slope <= 20°``.
    5. ``within_boundary``: building strictly inside ``site_poly.buffer(0.15)``.
    """
    p = coerce_design_params(params)
    mg = spatial_bundle["master_grid"]
    rasters = spatial_bundle.get("rasters") or {}
    elev_arr = np.asarray(rasters["elevation_m"].values, dtype=np.float32)
    slope_arr = np.asarray(rasters["slope_deg"].values, dtype=np.float32)
    dist_roads_da = rasters.get("dist_roads_m")
    dist_roads_arr = np.asarray(dist_roads_da.values, dtype=np.float32) if dist_roads_da is not None else None
    interp_dem, fallback_z = _build_dem_interpolator(elev_arr, mg)

    site_poly: Polygon | None = concept.get("site_poly_d96")
    if site_poly is None:
        site_poly = _extract_site_polygon_d96(site_info, mg)
    site_allowed = site_poly.buffer(0.15)
    site_boundary = site_poly.exterior

    ckey = str(concept.get("key", "A"))
    bldgs = concept.get("proposed_buildings") or []
    roads_d96 = [r["poly_d96"] for r in (concept.get("proposed_roads") or []) if r.get("poly_d96") is not None]
    road_union = unary_union(roads_d96) if roads_d96 else None

    # Gather existing OSM building polygons in EPSG:3794
    ex_polys: list[Polygon] = []
    if existing_buildings is not None:
        ex_source = existing_buildings
    else:
        ex_source = (spatial_bundle.get("vectors") or {}).get("buildings", [])
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    site_buf = site_poly.buffer(30.0)
    for eb in ex_source:
        ep = eb.get("poly_d96")
        if ep is None and (eb.get("polygon") or eb.get("polygon_wgs84")):
            ring = eb.get("polygon") or eb.get("polygon_wgs84")
            try:
                ep = Polygon([to_d96(pt[0], pt[1]) for pt in ring])
                if not ep.is_valid:
                    ep = ep.buffer(0)
            except Exception:
                ep = None
        if ep is not None and not ep.is_empty and ep.geom_type == "Polygon" and ep.intersects(site_buf):
            ex_polys.append(ep)

    rule_fail_ids: dict[str, set[str]] = {rk: set() for rk in TOPOLOGY_RULE_META}
    issues_by_building: dict[str, list[str]] = {str(b["id"]): [] for b in bldgs}
    issues_table: list[dict[str, Any]] = []
    invalid_building_ids: set[str] = set()

    def _record_issue(bid: str, rule_key: str, measured: str, req: str, desc: str) -> None:
        rule_fail_ids[rule_key].add(bid)
        invalid_building_ids.add(bid)
        lbl = TOPOLOGY_RULE_META[rule_key]["label_sl"]
        if lbl not in issues_by_building[bid]:
            issues_by_building[bid].append(lbl)
        issues_table.append(
            {
                "ID stavbe": bid,
                "Pravilo": lbl,
                "Izmerjena vrednost": measured,
                "Zahteva": req,
                "Opis napake": desc,
            }
        )

    all_polys = [b["poly_d96"] for b in bldgs]
    n_b = len(bldgs)

    # For Concept B (attached row houses), group touching non-overlapping units into connected strips
    strip_ids = list(range(n_b))
    if ckey == "B" and n_b > 1:
        parent = list(range(n_b))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a in range(n_b):
            for b_idx in range(a + 1, n_b):
                if all_polys[a].touches(all_polys[b_idx]) and float(all_polys[a].intersection(all_polys[b_idx]).area) <= 0.05:
                    ra, rb = _find(a), _find(b_idx)
                    if ra != rb:
                        parent[rb] = ra
        strip_ids = [_find(x) for x in range(n_b)]

    for i, b in enumerate(bldgs):
        bid = str(b["id"])
        pi: Polygon = all_polys[i]

        # Rule 1: Overlap with other proposed buildings & existing OSM buildings
        overlap_hit = False
        for j in range(n_b):
            if i == j:
                continue
            pj = all_polys[j]
            if pi.intersects(pj):
                inter_a = float(pi.intersection(pj).area)
                if inter_a > 0.05:
                    _record_issue(
                        bid,
                        "overlap",
                        f"{inter_a:.2f} m² (z {bldgs[j]['id']})",
                        "≤ 0,05 m²",
                        f"Tloris stavbe se prekriva s sosednjo predlagano stavbo {bldgs[j]['id']}.",
                    )
                    overlap_hit = True
                    break
        if not overlap_hit:
            for ep in ex_polys:
                if pi.intersects(ep):
                    inter_a = float(pi.intersection(ep).area)
                    if inter_a > 0.05:
                        _record_issue(
                            bid,
                            "overlap",
                            f"{inter_a:.2f} m² (obstoječa stavba)",
                            "≤ 0,05 m²",
                            "Tloris stavbe se prekriva z obstoječo stavbo iz OSM.",
                        )
                        break

        # Rule 2: Minimum spacing between buildings & setback from site boundary
        min_b_dist = float("inf")
        nearest_bid = ""
        for j in range(n_b):
            if i == j:
                continue
            # Row-house units in the same attached strip form one contiguous row-house block
            if ckey == "B" and strip_ids[i] == strip_ids[j]:
                continue
            pj = all_polys[j]
            d_ij = float(pi.distance(pj))
            if d_ij < min_b_dist:
                min_b_dist = d_ij
                nearest_bid = str(bldgs[j]["id"])

        if min_b_dist < float(p.min_building_spacing_m) - 0.1:
            _record_issue(
                bid,
                "spacing_setback",
                f"{min_b_dist:.2f} m (do {nearest_bid})",
                f"≥ {p.min_building_spacing_m:.1f} m",
                f"Medsebojni odmik do stavbe {nearest_bid} je manjši od predpisanega minimalnega odmika.",
            )

        setback_d = float(pi.distance(site_boundary)) if site_allowed.contains(pi) else 0.0
        if setback_d < float(p.min_boundary_setback_m) - 0.1:
            _record_issue(
                bid,
                "spacing_setback",
                f"{setback_d:.2f} m (od meje)",
                f"≥ {p.min_boundary_setback_m:.1f} m",
                "Odmik stavbe od meje gradbenega območja je premajhen.",
            )

        # Rule 3: Road access (proposed internal roads OR existing OSM roads)
        d_prop_road = float(pi.distance(road_union)) if road_union is not None else float("inf")
        d_osm_road = float("inf")
        if dist_roads_arr is not None:
            bc = pi.centroid
            val_r = _sample_raster_at_en(dist_roads_arr, mg, bc.x, bc.y, fallback=float("inf"))
            if math.isfinite(val_r):
                d_osm_road = float(val_r)
        best_road_d = min(d_prop_road, d_osm_road)
        if best_road_d > float(max_road_access_m):
            meas_txt = f"{best_road_d:.1f} m" if math.isfinite(best_road_d) else "ni ceste"
            _record_issue(
                bid,
                "road_access",
                meas_txt,
                f"≤ {max_road_access_m:.0f} m",
                "Stavba nima zagotovljenega prometnega dostopa znotraj največje dovoljene razdalje.",
            )

        # Rule 4: Terrain fit (finite DEM, max(|z_dem - z_pad_m|) <= max_terrain_delta_m, slope <= 20°)
        coords_c = list(pi.exterior.coords)[:-1]
        bc = pi.centroid
        sx = np.array([bc.x] + [pt[0] for pt in coords_c], dtype=np.float64)
        sy = np.array([bc.y] + [pt[1] for pt in coords_c], dtype=np.float64)

        # Check raw DEM finiteness at centroid
        x0, y0, x1, y1 = [float(v) for v in mg["bbox_3794"]]
        res = float(mg["resolution_m"])
        h_g, w_g = elev_arr.shape
        cc = int(round((bc.x - x0) / res - 0.5))
        rr = int(round((y1 - bc.y) / res - 0.5))
        in_grid = 0 <= rr < h_g and 0 <= cc < w_g
        raw_z = float(elev_arr[rr, cc]) if in_grid else float("nan")
        if not math.isfinite(raw_z):
            _record_issue(
                bid,
                "terrain_fit",
                "DMR = NaN",
                "Veljaven DMR",
                "Pod stavbo manjka podatek o nadmorski višini (DMR).",
            )
        else:
            z_samples = _sample_dem_points(interp_dem, sx, sy, fallback_z)
            z_pad = float(b.get("z_pad_m", b.get("base_elev_m", float(np.mean(z_samples)))))
            max_dz = float(np.max(np.abs(z_samples - z_pad)))
            slp_val = float(b.get("slope_deg", _sample_raster_at_en(slope_arr, mg, bc.x, bc.y, 0.0)))
            if max_dz > float(max_terrain_delta_m):
                _record_issue(
                    bid,
                    "terrain_fit",
                    f"Δz = {max_dz:.2f} m",
                    f"≤ {max_terrain_delta_m:.1f} m",
                    "Preveliko višinsko odstopanje med niveliranim platojem in izvornim terenom (zahteva oporne zidove).",
                )
            elif slp_val > 20.0:
                _record_issue(
                    bid,
                    "terrain_fit",
                    f"naklon {slp_val:.1f}°",
                    "≤ 20,0°",
                    "Povprečni naklon terena pod stavbo presega 20°.",
                )

        # Rule 5: Strictly within site boundary
        if not site_allowed.contains(pi):
            outside_area = float(pi.difference(site_allowed).area)
            _record_issue(
                bid,
                "within_boundary",
                f"{outside_area:.1f} m² izven meje",
                "0,0 m² izven meje",
                "Stavba posega izven meje gradbenega območja / izbrane parcele.",
            )

    invalid_count = len(invalid_building_ids)
    valid_count = max(0, n_b - invalid_count)
    pass_rate_pct = round((valid_count / n_b) * 100.0, 1) if n_b > 0 else 100.0

    rule_summary: dict[str, dict[str, Any]] = {}
    for rk, meta in TOPOLOGY_RULE_META.items():
        n_fail = len(rule_fail_ids[rk])
        rule_summary[rk] = {
            "label_sl": meta["label_sl"],
            "short_sl": meta["short_sl"],
            "passed": n_fail == 0,
            "fail_count": n_fail,
            "pass_count": max(0, n_b - n_fail),
        }

    return {
        "total_buildings": n_b,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "pass_rate_pct": pass_rate_pct,
        "invalid_building_ids": invalid_building_ids,
        "issues_by_building": issues_by_building,
        "rule_summary": rule_summary,
        "issues_table": issues_table,
    }


def _format_concept_typology_label(ckey: str, spec: dict[str, Any] | None) -> str:
    """Format concept typology cleanly as 'Zasnova C — Vila bloki' without nested duplicated prefixes."""
    ck = str(ckey or "A").strip().upper()
    sp = spec if isinstance(spec, dict) else {}
    raw = str(sp.get("short_sl") or sp.get("name_sl") or "").strip()
    # Strip leading emoji/non-alphanumeric prefix and any leading "Zasnova X"
    cleaned = re.sub(r"^[^A-Za-zČŠŽčšž0-9]+", "", raw).strip()
    cleaned = re.sub(rf"^Zasnova\s+{re.escape(ck)}\b[\s—–\-:]*", "", cleaned, flags=re.IGNORECASE).strip()
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
    if cleaned:
        return f"Zasnova {ck} — {cleaned}"
    return f"Zasnova {ck}"


def run_compliance_audit(
    concept: dict[str, Any],
    site_info: dict[str, Any] | None,
    spatial_bundle: dict[str, Any],
    params: SettlementDesignParams | dict[str, Any] | None = None,
    *,
    pip_rule: dict[str, Any] | None = None,
    polygon_intersection: dict[str, Any] | None = None,
    topology_report: dict[str, Any] | None = None,
    app_mode: str = "compliant",
) -> dict[str, Any]:
    """Run an exact post-generation geometric & regulatory compliance audit across all buildings and site layout.

    Returns a structured 6-column table:
      ``Preverjeni pogoj | Predpisana vrednost | Modelirana vrednost | Rezultat preverjanja | Pravni vir | Morebitno odstopanje``
    with allowed statuses strictly in:
      ``Izpolnjeno``, ``Neizpolnjeno``, ``Pogojno``, ``Ni bilo mogoče preveriti``.
    """
    p = coerce_design_params(params)
    eff_mode = "evaluate_opn" if str(app_mode or p.app_mode) == "evaluate_opn" else "compliant"
    rule = pip_rule if isinstance(pip_rule, dict) else (p.pip_rule if isinstance(p.pip_rule, dict) else None)
    pip = (rule.get("pip") or {}) if isinstance(rule, dict) else {}
    has_bundle_opn = bool(spatial_bundle.get("opn_is_official")) or (
        spatial_bundle.get("opn_source_mode") == "official"
    )
    has_official_opn = bool((rule or {}).get("has_official_opn", False)) if isinstance(rule, dict) else False
    pip_verified = bool((rule or {}).get("verified", False)) if isinstance(rule, dict) else False

    pnrp_code = str((rule or {}).get("pnrp_code") or "Ni podatka")
    eup_code = str((rule or {}).get("eup_code") or "—")
    act_type = str((rule or {}).get("act_type") or "OPN")
    article_ref = str((rule or {}).get("article_ref") or "").strip()
    source_url = str((rule or {}).get("source_url") or "").strip()
    valid_date = str((rule or {}).get("valid_from_date") or "").strip()

    if (has_official_opn or has_bundle_opn) and pip_verified:
        base_legal_src = (
            f"{act_type} ({pnrp_code}, EUP {eup_code}) — {article_ref}"
            if article_ref
            else f"{act_type} ({pnrp_code}, EUP {eup_code})"
        )
    elif has_official_opn or has_bundle_opn:
        if article_ref:
            base_legal_src = f"{act_type} ({pnrp_code}, EUP {eup_code}) — {article_ref} · Grafični OPN je naložen; tekstualni PIP za to EUP niso verificirani"
        else:
            base_legal_src = "Grafični OPN je naložen; tekstualni PIP za to EUP niso verificirani"
    elif article_ref:
        base_legal_src = f"{article_ref} [splošna pravila PNRP; uradni PIP ni verificiran]"
    else:
        base_legal_src = "Uradni občinski OPN/PIP ni naložen (geometrijska kontrola D96/TM)"
    if valid_date:
        base_legal_src += f" (velj./prenos: {valid_date})"

    ckey = str(concept.get("key", "A")).upper()
    typology_lbl = _format_concept_typology_label(ckey, concept.get("spec"))
    is_perm_concept = bool(concept.get("is_permissible", True))
    bldgs = concept.get("proposed_buildings") or []
    roads = concept.get("proposed_roads") or []
    parkings = concept.get("proposed_parking") or []
    n_b = len(bldgs)
    n_units = sum(int(b.get("units", 1)) for b in bldgs)

    site_poly: Polygon | None = concept.get("site_poly_d96")
    if site_poly is None:
        site_poly = _extract_site_polygon_d96(site_info, spatial_bundle["master_grid"])
    site_area_m2 = max(1.0, float(site_poly.area))
    total_fp = sum(float(b.get("footprint_m2", 0.0)) for b in bldgs)
    total_btp = sum(float(b.get("btp_m2", 0.0)) for b in bldgs)
    fz = total_fp / site_area_m2
    fi = total_btp / site_area_m2
    fzp_pct = (float(concept.get("green_area_m2", 0.0)) / site_area_m2) * 100.0
    total_pm = int(concept.get("total_parking_spaces", 0))
    modeled_pm_per_unit = (float(total_pm) / float(n_units)) if n_units > 0 else 0.0

    rows: list[dict[str, str]] = []

    def _add(
        pogoj: str,
        predpis: str,
        modelirano: str,
        rezultat: str,
        vir: str,
        odstopanje: str = "Brez odstopanja",
    ) -> None:
        if rezultat not in COMPLIANCE_STATUS_SPECS:
            rezultat = "Ni bilo mogoče preveriti"
        rows.append(
            {
                "Preverjeni pogoj": pogoj,
                "Predpisana vrednost": predpis,
                "Modelirana vrednost": modelirano,
                "Rezultat preverjanja": rezultat,
                "Pravni vir": vir.strip() or base_legal_src,
                "Morebitno odstopanje": odstopanje,
            }
        )

    # 1. Allowed building typology (A / B / C)
    allowed_t = [str(t).upper() for t in ((rule or {}).get("allowed_typologies") or [])] if isinstance(rule, dict) else []
    if not has_official_opn:
        _add(
            "Dopustnost tipologije stavb (A / B / C)",
            "Zahteva uradni OPN / EUP",
            typology_lbl,
            "Ni bilo mogoče preveriti",
            base_legal_src,
            (
                "Grafični OPN je naložen, vendar tekstualni PIP za to EUP niso verificirani."
                if has_bundle_opn
                else "Uradni OPN ni naložen — dopustnost tipologije ni potrjena."
            ),
        )
    elif not is_perm_concept or (allowed_t and ckey not in allowed_t) or not allowed_t:
        _add(
            "Dopustnost tipologije stavb (A / B / C)",
            f"Dopustno: {', '.join(allowed_t) if allowed_t else 'Brez (nedopustno)'}",
            typology_lbl,
            "Neizpolnjeno",
            base_legal_src,
            f"Tipologija {ckey} na območju PNRP {pnrp_code} ni dopustna.",
        )
    else:
        _add(
            "Dopustnost tipologije stavb (A / B / C)",
            f"Dopustno: {', '.join(allowed_t)}",
            typology_lbl,
            "Izpolnjeno" if pip_verified else "Pogojno",
            base_legal_src,
            "Brez odstopanja" if pip_verified else "Skladno s splošno PNRP klasifikacijo; potreben vpogled v občinski tekst PIP.",
        )

    # 2. Vector boundary containment (all buildings, roads, parking strictly inside permissible vector boundary)
    check_bound = site_poly
    bound_src = "Vektorska geometrijska kontrola v D96/TM (EPSG:3794)"
    if eff_mode == "compliant" and isinstance(polygon_intersection, dict) and polygon_intersection.get("zelena_geom_d96") is not None:
        check_bound = polygon_intersection["zelena_geom_d96"]
        bound_src = f"Vektorski presek ZELENE dopustnosti v EPSG:3794 · {base_legal_src}"
    bound_tol = check_bound.buffer(0.25)
    out_bldgs = [b["id"] for b in bldgs if b.get("poly_d96") is not None and not bound_tol.contains(b["poly_d96"])]
    out_infra = sum(
        1 for it in (roads + parkings) if it.get("poly_d96") is not None and not bound_tol.contains(it["poly_d96"])
    )
    if n_b == 0:
        _add(
            "Znotraj dopustne vektorske meje območja",
            "100 % objektov in infrastrukture znotraj meje",
            "0 postavljenih stavb",
            "Neizpolnjeno" if not is_perm_concept else "Pogojno",
            bound_src,
            concept.get("limiting_factor", "Nobena stavba ni bila umeščena."),
        )
    elif out_bldgs or out_infra > 0:
        _add(
            "Znotraj dopustne vektorske meje območja",
            "100 % objektov znotraj dopustne meje",
            f"{n_b - len(out_bldgs)}/{n_b} stavb znotraj (izven infra: {out_infra})",
            "Neizpolnjeno",
            bound_src,
            f"Stavbe izven meje: {', '.join(out_bldgs[:5])}" if out_bldgs else f"{out_infra} infrastrukturnih elementov sega čez mejo.",
        )
    else:
        _add(
            "Znotraj dopustne vektorske meje območja",
            "100 % objektov znotraj dopustne meje",
            f"{n_b}/{n_b} stavb, {len(roads)} cest, {len(parkings)} parkirišč znotraj",
            "Izpolnjeno",
            bound_src,
        )

    # 3. Max floors
    max_fl_pip = pip.get("max_floors")
    mod_max_fl = max((int(b.get("floors", 1)) for b in bldgs), default=int(concept["spec"]["floors"]))
    if max_fl_pip is None:
        _add(
            "Etažnost objektov",
            "Ni evidentiranega PIP podatka",
            f"{_format_floors_sl(mod_max_fl)} ({mod_max_fl} et.)",
            "Ni bilo mogoče preveriti",
            base_legal_src,
            "Omejitev etažnosti v PIP ni podana.",
        )
    elif mod_max_fl > int(max_fl_pip):
        _add(
            "Etažnost objektov",
            f"≤ {_format_floors_sl(int(max_fl_pip))} ({int(max_fl_pip)} et.)",
            f"{_format_floors_sl(mod_max_fl)} ({mod_max_fl} et.)",
            "Neizpolnjeno",
            base_legal_src,
            f"Preseženo za +{mod_max_fl - int(max_fl_pip)} etažo/i.",
        )
    else:
        _add(
            "Etažnost objektov",
            f"≤ {_format_floors_sl(int(max_fl_pip))} ({int(max_fl_pip)} et.)",
            f"{_format_floors_sl(mod_max_fl)} ({mod_max_fl} et.)",
            "Izpolnjeno" if pip_verified else "Pogojno",
            base_legal_src,
            "Brez odstopanja" if pip_verified else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
        )

    # 4. Max building height (ridge height)
    max_h_pip = pip.get("max_height_m")
    mod_max_h = max((float(b.get("ridge_height_m", b.get("height_m", 0.0))) for b in bldgs), default=float(concept["spec"]["height_m"]))
    if max_h_pip is None:
        _add(
            "Največja višina objektov (do slemena)",
            "Ni evidentiranega PIP podatka",
            f"{mod_max_h:.1f} m",
            "Ni bilo mogoče preveriti",
            base_legal_src,
            "Največja dopustna višina v PIP ni podana.",
        )
    elif mod_max_h > float(max_h_pip) + 0.05:
        _add(
            "Največja višina objektov (do slemena)",
            f"≤ {float(max_h_pip):.1f} m",
            f"{mod_max_h:.1f} m",
            "Neizpolnjeno",
            base_legal_src,
            f"Višina slemena presega limit za +{mod_max_h - float(max_h_pip):.2f} m.",
        )
    else:
        _add(
            "Največja višina objektov (do slemena)",
            f"≤ {float(max_h_pip):.1f} m",
            f"{mod_max_h:.1f} m",
            "Izpolnjeno" if pip_verified else "Pogojno",
            base_legal_src,
            "Brez odstopanja" if pip_verified else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
        )

    # 5. Max FZ (Faktor zazidanosti)
    max_fz_pip = pip.get("max_fz")
    if max_fz_pip is None:
        _add(
            "Faktor zazidanosti (FZ)",
            "Ni evidentiranega PIP podatka",
            f"{fz:.3f}",
            "Ni bilo mogoče preveriti",
            base_legal_src,
            "Največji FZ v PIP ni podan.",
        )
    elif fz > float(max_fz_pip) + 1e-4:
        _add(
            "Faktor zazidanosti (FZ)",
            f"≤ {float(max_fz_pip):.2f}",
            f"{fz:.3f}",
            "Neizpolnjeno",
            base_legal_src,
            f"Modelirani FZ presega mejo za +{fz - float(max_fz_pip):.3f}.",
        )
    else:
        _add(
            "Faktor zazidanosti (FZ)",
            f"≤ {float(max_fz_pip):.2f}",
            f"{fz:.3f}",
            "Izpolnjeno" if pip_verified else "Pogojno",
            base_legal_src,
            "Brez odstopanja" if pip_verified else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
        )

    # 6. Max FI (Faktor izrabe)
    max_fi_pip = pip.get("max_fi")
    if max_fi_pip is None:
        _add(
            "Faktor izrabe (FI)",
            "Ni evidentiranega PIP podatka",
            f"{fi:.2f}",
            "Ni bilo mogoče preveriti",
            base_legal_src,
            "Največji FI v PIP ni podan.",
        )
    elif fi > float(max_fi_pip) + 1e-3:
        _add(
            "Faktor izrabe (FI)",
            f"≤ {float(max_fi_pip):.2f}",
            f"{fi:.2f}",
            "Neizpolnjeno",
            base_legal_src,
            f"Modelirani FI presega mejo za +{fi - float(max_fi_pip):.2f}.",
        )
    else:
        _add(
            "Faktor izrabe (FI)",
            f"≤ {float(max_fi_pip):.2f}",
            f"{fi:.2f}",
            "Izpolnjeno" if pip_verified else "Pogojno",
            base_legal_src,
            "Brez odstopanja" if pip_verified else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
        )

    # 7. Min green space share (FZP %)
    min_gr_req = float(pip["min_green_pct"]) if pip.get("min_green_pct") is not None else float(p.min_green_pct)
    gr_src = base_legal_src if pip.get("min_green_pct") is not None else "Uporabniški urbanistični kriterij (FZP)"
    if fzp_pct < min_gr_req - 0.1:
        _add(
            "Delež zelenih površin (FZP)",
            f"≥ {min_gr_req:.0f} %",
            f"{fzp_pct:.1f} %",
            "Neizpolnjeno",
            gr_src,
            f"Delež zelenih površin je prenizek za -{min_gr_req - fzp_pct:.1f} o.t.",
        )
    else:
        _add(
            "Delež zelenih površin (FZP)",
            f"≥ {min_gr_req:.0f} %",
            f"{fzp_pct:.1f} %",
            "Izpolnjeno" if (pip_verified or pip.get("min_green_pct") is None) else "Pogojno",
            gr_src,
            "Brez odstopanja" if (pip_verified or pip.get("min_green_pct") is None) else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
        )

    # 8. Min setback from boundary (exact Shapely exterior distance)
    min_sb_req = float(pip["min_setback_m"]) if pip.get("min_setback_m") is not None else float(p.min_boundary_setback_m)
    sb_src = base_legal_src if pip.get("min_setback_m") is not None else "Uporabniški parameter odmika (D96/TM)"
    if n_b > 0:
        min_sb_mod = min(float(b["poly_d96"].distance(site_poly.exterior)) for b in bldgs)
        if min_sb_mod < min_sb_req - 0.15:
            _add(
                "Odmik objektov od meje območja / parcel",
                f"≥ {min_sb_req:.1f} m",
                f"min. {min_sb_mod:.2f} m",
                "Neizpolnjeno",
                sb_src,
                f"Najmanjši odmik od meje je premajhen za -{min_sb_req - min_sb_mod:.2f} m.",
            )
        else:
            _add(
                "Odmik objektov od meje območja / parcel",
                f"≥ {min_sb_req:.1f} m",
                f"min. {min_sb_mod:.2f} m",
                "Izpolnjeno" if (pip_verified or pip.get("min_setback_m") is None) else "Pogojno",
                sb_src,
                "Brez odstopanja" if (pip_verified or pip.get("min_setback_m") is None) else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
            )
    else:
        _add("Odmik objektov od meje območja / parcel", f"≥ {min_sb_req:.1f} m", "0 stavb", "Ni bilo mogoče preveriti", sb_src, "Ni postavljenih stavb.")

    # 9. Min inter-building spacing
    min_sp_req = float(pip["min_spacing_m"]) if pip.get("min_spacing_m") is not None else float(p.min_building_spacing_m)
    sp_src = base_legal_src if pip.get("min_spacing_m") is not None else "Uporabniški parameter razmika (D96/TM)"
    if n_b >= 2:
        dists: list[float] = []
        for i in range(n_b):
            for j in range(i + 1, n_b):
                d_ij = float(bldgs[i]["poly_d96"].distance(bldgs[j]["poly_d96"]))
                # Skip shared party walls between adjacent terraced units in Concept B
                if ckey == "B" and d_ij < 0.2:
                    continue
                dists.append(d_ij)
        if dists:
            min_sp_mod = min(dists)
            if min_sp_mod < min_sp_req - 0.15:
                _add(
                    "Medsebojni odmik med stavbami",
                    f"≥ {min_sp_req:.1f} m",
                    f"min. {min_sp_mod:.2f} m",
                    "Neizpolnjeno",
                    sp_src,
                    f"Najmanjši medsebojni odmik je premajhen za -{min_sp_req - min_sp_mod:.2f} m.",
                )
            else:
                _add(
                    "Medsebojni odmik med stavbami",
                    f"≥ {min_sp_req:.1f} m",
                    f"min. {min_sp_mod:.2f} m",
                    "Izpolnjeno" if (pip_verified or pip.get("min_spacing_m") is None) else "Pogojno",
                    sp_src,
                    "Brez odstopanja" if (pip_verified or pip.get("min_spacing_m") is None) else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
                )
        else:
            _add("Medsebojni odmik med stavbami", f"≥ {min_sp_req:.1f} m", "Vrstni niz (skupni zidovi)", "Izpolnjeno", sp_src)
    else:
        _add("Medsebojni odmik med stavbami", f"≥ {min_sp_req:.1f} m", f"{n_b} stavba (ni parov)", "Izpolnjeno" if n_b == 1 else "Ni bilo mogoče preveriti", sp_src)

    # 10. Roof form & pitch
    pip_rforms = pip.get("roof_forms") or []
    pip_rpitch = pip.get("roof_pitch_deg")
    if not pip_rforms and not pip_rpitch:
        mod_r_str = ", ".join(sorted({str(b.get("roof_type_sl", "—")) for b in bldgs})) if bldgs else "—"
        _add(
            "Oblika in naklon strehe",
            "Ni evidentiranega PIP podatka",
            mod_r_str,
            "Ni bilo mogoče preveriti",
            base_legal_src,
            "Pogoji za oblikovanje streh v PIP niso navedeni.",
        )
    elif n_b == 0:
        _add("Oblika in naklon strehe", ", ".join(ROOF_TYPE_LABELS_SL.get(r, r) for r in pip_rforms), "0 stavb", "Ni bilo mogoče preveriti", base_legal_src, "Ni postavljenih stavb.")
    else:
        bad_forms = [b["id"] for b in bldgs if pip_rforms and b.get("roof_type") not in pip_rforms]
        bad_pitch = []
        if isinstance(pip_rpitch, (list, tuple)) and len(pip_rpitch) == 2:
            p_lo, p_hi = float(pip_rpitch[0]), float(pip_rpitch[1])
            for b in bldgs:
                bp_deg = float(b.get("roof_pitch_deg", 30.0))
                if bp_deg < p_lo - 0.5 or bp_deg > p_hi + 0.5:
                    bad_pitch.append(b["id"])
        req_r_str = ", ".join(ROOF_TYPE_LABELS_SL.get(r, r) for r in pip_rforms) if pip_rforms else "poljubna"
        if isinstance(pip_rpitch, (list, tuple)) and len(pip_rpitch) == 2:
            req_r_str += f" ({pip_rpitch[0]}°–{pip_rpitch[1]}°)"
        mod_forms_s = ", ".join(sorted({str(b.get("roof_type_sl", "—")) for b in bldgs}))
        mod_pitches = [float(b.get("roof_pitch_deg", 0.0)) for b in bldgs]
        mod_r_str = f"{mod_forms_s} ({min(mod_pitches):.0f}°–{max(mod_pitches):.0f}°)"
        if bad_forms or bad_pitch:
            _add(
                "Oblika in naklon strehe",
                req_r_str,
                mod_r_str,
                "Neizpolnjeno",
                base_legal_src,
                f"Neskladna streha pri {len(set(bad_forms + bad_pitch))} stavbah.",
            )
        else:
            _add(
                "Oblika in naklon strehe",
                req_r_str,
                mod_r_str,
                "Izpolnjeno" if pip_verified else "Pogojno",
                base_legal_src,
                "Brez odstopanja" if pip_verified else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
            )

    # 11. Minimum building plot size (min_parcel_m2)
    min_parc = pip.get("min_parcel_m2")
    if min_parc is None:
        _add(
            "Minimalna velikost gradbene parcele",
            "Ni evidentiranega PIP podatka",
            f"{site_area_m2 / max(1, n_b):.0f} m²/obj." if n_b > 0 else f"{site_area_m2:.0f} m²",
            "Ni bilo mogoče preveriti",
            base_legal_src,
            "Minimalna velikost gradbene parcele v PIP ni navedena.",
        )
    else:
        eff_parc = (site_area_m2 / float(max(1, n_b))) if ckey in ("A", "B") else site_area_m2
        if eff_parc < float(min_parc) - 1.0:
            _add(
                "Minimalna velikost gradbene parcele",
                f"≥ {float(min_parc):.0f} m²",
                f"{eff_parc:.0f} m²",
                "Neizpolnjeno",
                base_legal_src,
                f"Povprečna parcela na objekt je premajhna za -{float(min_parc) - eff_parc:.0f} m².",
            )
        else:
            _add(
                "Minimalna velikost gradbene parcele",
                f"≥ {float(min_parc):.0f} m²",
                f"{eff_parc:.0f} m²",
                "Izpolnjeno" if pip_verified else "Pogojno",
                base_legal_src,
                "Brez odstopanja" if pip_verified else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
            )

    # 12. Parking ratio (PM / unit)
    min_pm_req = float(pip["parking_per_unit"]) if pip.get("parking_per_unit") is not None else float(p.parking_per_unit)
    pm_src = base_legal_src if pip.get("parking_per_unit") is not None else "Uporabniški parkirni normativ"
    if n_units == 0:
        _add("Parkirni normativ (PM / stanovanje)", f"≥ {min_pm_req:.1f} PM/stan.", "0 stanovanj", "Ni bilo mogoče preveriti", pm_src, "Ni stanovanj.")
    elif modeled_pm_per_unit < min_pm_req - 0.05:
        _add(
            "Parkirni normativ (PM / stanovanje)",
            f"≥ {min_pm_req:.1f} PM/stan.",
            f"{modeled_pm_per_unit:.2f} PM/stan. ({total_pm} PM)",
            "Neizpolnjeno",
            pm_src,
            f"Manjka {max(1, int(math.ceil(n_units * min_pm_req)) - total_pm)} parkirnih mest.",
        )
    else:
        _add(
            "Parkirni normativ (PM / stanovanje)",
            f"≥ {min_pm_req:.1f} PM/stan.",
            f"{modeled_pm_per_unit:.2f} PM/stan. ({total_pm} PM)",
            "Izpolnjeno" if (pip_verified or pip.get("parking_per_unit") is None) else "Pogojno",
            pm_src,
            "Brez odstopanja" if (pip_verified or pip.get("parking_per_unit") is None) else "Izpolnjuje splošni PNRP okvir; občinski PIP ni verificiran.",
        )

    # 13. Public road access
    rasters = spatial_bundle.get("rasters") or {}
    b_stats = spatial_bundle.get("stats") or {}
    c_pt = site_poly.centroid
    osm_roads_ok = (
        spatial_bundle.get("osm_available") is not False
        and spatial_bundle.get("osm_ok") is not False
        and b_stats.get("osm_roads", b_stats.get("roads_count", 1)) > 0
    )
    dist_road = (
        _sample_raster_at_en(np.asarray(rasters["dist_roads_m"].values, dtype=np.float32), spatial_bundle["master_grid"], c_pt.x, c_pt.y, float("nan"))
        if (osm_roads_ok and "dist_roads_m" in rasters)
        else None
    )
    if dist_road is not None and not np.isfinite(dist_road):
        dist_road = None
    has_internal_road = len(roads) > 0
    road_access_src = "OpenStreetMap cestno omrežje + interna dovozna cesta (GZ-1 / OPN)"
    if not osm_roads_ok or dist_road is None:
        _add(
            "Dostop do javne ceste",
            "Urejen dostop in priključek na javno cesto",
            "Ni podatka (OSM nedosegljiv)",
            "Ni bilo mogoče preveriti",
            "OpenStreetMap cestno omrežje (nedosegljivo) + interna dovozna cesta",
            "OSM cestno omrežje ni bilo dosegljivo.",
        )
    elif not has_internal_road and n_b > 0:
        _add("Dostop do javne ceste", "Interna dovozna cesta + bližina javne ceste", f"Brez interne ceste (javna cesta: {dist_road:.0f} m)", "Neizpolnjeno", road_access_src, "V zasnovi ni bila umeščena interna dovozna cesta.")
    elif dist_road <= 150.0:
        _add("Dostop do javne ceste", "Priključek na javno cesto (≤ 150 m)", f"Interna cesta ({concept.get('road_length_m', 0):.0f} m), javna cesta {dist_road:.0f} m", "Pogojno", road_access_src, "Priključek na javno cesto zahteva projektne pogoje in soglasje upravljavca ceste.")
    else:
        _add("Dostop do javne ceste", "Priključek na javno cesto (≤ 150 m)", f"Javna cesta oddaljena {dist_road:.0f} m", "Pogojno", road_access_src, f"Potrebna gradnja novega dostopnega priključka (~{dist_road:.0f} m) in ureditev služnosti.")

    # 14. Utility readiness (honest GJI check)
    dist_built = (
        _sample_raster_at_en(np.asarray(rasters["dist_builtup_m"].values, dtype=np.float32), spatial_bundle["master_grid"], c_pt.x, c_pt.y, 999.0)
        if "dist_builtup_m" in rasters
        else None
    )
    util_src = "Zbirni kataster gospodarske javne infrastrukture (GJI) — NI naložen (ocena po bližini pozidave)"
    if dist_built is None:
        _add("Komunalna opremljenost (GJI)", "Priključitev na vodovod, kanalizacijo, EE", "Podatki GJI niso naloženi", "Ni bilo mogoče preveriti", util_src, "Potrebna preveritev pri lokalnem komunalnem podjetju.")
    else:
        _add(
            "Komunalna opremljenost (GJI)",
            "Minimalna komunalna oskrba (GZ-1)",
            f"Bližina obstoječe pozidave: {dist_built:.0f} m (GJI ni naložen)",
            "Ni bilo mogoče preveriti",
            util_src,
            "Dejanskih kapacitet vodovoda, kanalizacije in elektrike brez uradnega GJI ni mogoče potrditi.",
        )

    # 15. Special PIP conditions & overlapping legal regimes
    spec_cond = str((rule or {}).get("special_conditions") or "").strip()
    rumena_ha = float((polygon_intersection or {}).get("rumena_area_m2", 0.0)) / 10000.0
    if spec_cond or rumena_ha > 0.0:
        note_parts = []
        if spec_cond:
            note_parts.append(spec_cond)
        if rumena_ha > 0.0:
            note_parts.append(f"Del izvirnega poligona ({rumena_ha:.2f} ha) leži v pogojnih območjih (RUMENA — potrebna soglasja).")
        _add(
            "Posebni pogoji PIP in varstveni režimi",
            "Skladnost s posebnimi pogoji EUP / NUP",
            "Evidentirani posebni pogoji" if spec_cond else "Delno prekrivanje s pogojnimi režimi",
            "Pogojno",
            base_legal_src,
            " ".join(note_parts)[:260],
        )
    else:
        _add(
            "Posebni pogoji PIP in varstveni režimi",
            "Skladnost s posebnimi pogoji EUP / NUP",
            "Brez posebnih tekstualnih pogojev v bazi",
            "Ni bilo mogoče preveriti",
            base_legal_src,
            "Občinsko specifični tekstualni pogoji EUP niso verificirani.",
        )

    # Aggregate verdict (NEVER claim compliant if ANY condition is Neizpolnjeno or Mode 2 hypothetical!)
    fail_count = sum(1 for r in rows if r["Rezultat preverjanja"] == "Neizpolnjeno")
    cond_count = sum(1 for r in rows if r["Rezultat preverjanja"] == "Pogojno")
    unverif_count = sum(1 for r in rows if r["Rezultat preverjanja"] == "Ni bilo mogoče preveriti")
    pass_count = sum(1 for r in rows if r["Rezultat preverjanja"] == "Izpolnjeno")

    if eff_mode == "evaluate_opn":
        is_compliant = False
        overall_status = "Hipotetični scenarij (Način 2 — ni pravna potrditev)"
    elif fail_count > 0:
        is_compliant = False
        overall_status = "Neizpolnjeno"
    elif cond_count > 0 or unverif_count > 0 or not pip_verified:
        is_compliant = False
        overall_status = "Pogojno / delno preverjeno"
    else:
        is_compliant = True
        overall_status = "Izpolnjeno"

    return {
        "rows": rows,
        "audit_df": pd.DataFrame(rows),
        "is_compliant": is_compliant,
        "overall_status": overall_status,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "conditional_count": cond_count,
        "unverified_count": unverif_count,
        "total_checks": len(rows),
        "pip_verified": pip_verified,
        "has_official_opn": has_official_opn,
        "app_mode": eff_mode,
        "mode2_warning_sl": HYPOTHETICAL_MODE2_WARNING_SL if eff_mode == "evaluate_opn" else "",
        "disclaimer_sl": COMPLIANCE_DISCLAIMER_SL,
        "source_url": source_url,
    }


def build_building_selector_map_figure(
    concept: dict[str, Any],
    gen_bundle: dict[str, Any],
    *,
    selected_building_id: str | None = None,
    topology_report: dict[str, Any] | None = None,
) -> go.Figure:
    """Build a compact clickable 2D footprint map in local D96/TM meters so clicking any building selects its ID."""
    ce, cn = gen_bundle["centroid_d96"]
    invalid_ids = (topology_report or {}).get("invalid_building_ids") or set()
    base_hex = concept["spec"]["hex"]

    fig = go.Figure()

    # Site boundary
    s_coords = list(gen_bundle["site_poly_d96"].exterior.coords)
    fig.add_trace(
        go.Scatter(
            x=[float(p[0]) - ce for p in s_coords],
            y=[float(p[1]) - cn for p in s_coords],
            mode="lines",
            fill="toself",
            fillcolor="rgba(15, 118, 110, 0.06)",
            line=dict(color="#0F766E", width=2, dash="dash"),
            name="Meja območja",
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Roads
    for r in concept.get("proposed_roads") or []:
        rc = list(r["poly_d96"].exterior.coords)
        fig.add_trace(
            go.Scatter(
                x=[float(p[0]) - ce for p in rc],
                y=[float(p[1]) - cn for p in rc],
                mode="lines",
                fill="toself",
                fillcolor="rgba(100, 116, 139, 0.35)",
                line=dict(color="rgba(100, 116, 139, 0.55)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Building footprints + clickable centroid scatter
    cx_list: list[float] = []
    cy_list: list[float] = []
    id_list: list[str] = []
    col_list: list[str] = []
    hover_list: list[str] = []

    for b in concept.get("proposed_buildings") or []:
        bid = str(b["id"])
        is_inv = bid in invalid_ids
        is_sel = selected_building_id is not None and bid == selected_building_id
        if is_inv:
            fill_c, line_c, lw = "rgba(220, 38, 38, 0.72)", "#991B1B", 2.2
            pt_col = "#DC2626"
        elif is_sel:
            fill_c, line_c, lw = "rgba(245, 158, 11, 0.80)", "#B45309", 2.8
            pt_col = "#F59E0B"
        else:
            fill_c, line_c, lw = base_hex, "#FFFFFF", 1.2
            pt_col = base_hex

        bc_coords = list(b["poly_d96"].exterior.coords)
        fig.add_trace(
            go.Scatter(
                x=[float(p[0]) - ce for p in bc_coords],
                y=[float(p[1]) - cn for p in bc_coords],
                mode="lines",
                fill="toself",
                fillcolor=fill_c,
                opacity=0.88 if (is_inv or is_sel) else 0.58,
                line=dict(color=line_c, width=lw),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        cpt = b["poly_d96"].centroid
        cx_list.append(float(cpt.x) - ce)
        cy_list.append(float(cpt.y) - cn)
        id_list.append(bid)
        col_list.append(pt_col)
        _, t_stat = _building_topology_status_sl(bid, topology_report)
        hover_list.append(
            f"<b>{bid}</b> ({b.get('roof_type_sl', '')})<br>"
            f"Etaže: {b.get('floors_sl', b['floors'])} · Sleme: {b.get('ridge_height_m', b['height_m'])} m<br>"
            f"Stanovanja: {b['units']} · BTP: {b['btp_m2']:.0f} m²<br>"
            f"Topologija: {t_stat}"
        )

    if cx_list:
        fig.add_trace(
            go.Scatter(
                x=cx_list,
                y=cy_list,
                mode="markers+text",
                text=[bid.split("-")[-1] for bid in id_list],
                textposition="middle center",
                textfont=dict(size=9, color="#FFFFFF"),
                customdata=id_list,
                marker=dict(size=18, color=col_list, line=dict(color="#FFFFFF", width=1.4)),
                hovertext=hover_list,
                hovertemplate="%{hovertext}<extra></extra>",
                name="Stavbe (kliknite za izbor)",
                showlegend=False,
            )
        )

    fig.update_layout(
        height=310,
        margin=dict(l=8, r=8, t=28, b=8),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        title=dict(text="Kliknite na stavbo za semantični vpogled", font=dict(size=12, color="#0F172A")),
        clickmode="event+select",
        xaxis=dict(title="ΔE [m]", scaleanchor="y", scaleratio=1.0, gridcolor="#E2E8F0"),
        yaxis=dict(title="ΔN [m]", gridcolor="#E2E8F0"),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Renderer 1: Key-Free PyDeck 3D Urban Map (LoD 0 / LoD 1 / LoD 2 + Shadows)
# ---------------------------------------------------------------------------
def _inset_poly_wgs84(poly_d96: Polygon, factor: float, to_wgs: Any) -> list[list[float]] | None:
    """Scale a polygon around its centroid by ``factor`` (0 < factor <= 1) and project to WGS84 ring."""
    c = poly_d96.centroid
    coords = list(poly_d96.exterior.coords)[:-1]
    if len(coords) < 3:
        return None
    scaled = [(c.x + (x - c.x) * factor, c.y + (y - c.y) * factor) for x, y in coords]
    scaled.append(scaled[0])
    try:
        return _poly_to_wgs84_ring(Polygon(scaled), to_wgs)
    except Exception:
        return None


def build_pydeck_3d_scene(
    gen_bundle: dict[str, Any],
    eval_bundle: dict[str, Any],
    concept_key: str = "A",
    *,
    basemap_mode: str = "satellite",
    lod_level: str = "LoD 2",
    selected_building_id: str | None = None,
    topology_report: dict[str, Any] | None = None,
) -> pdk.Deck:
    """Build a key-free PyDeck 3D urban scene supporting LoD 0/1/2, error red highlighting, and selection highlight."""
    concept = gen_bundle["concepts"][concept_key]
    ev = eval_bundle["evaluations"][concept_key]
    clat, clon = gen_bundle["centroid_wgs84"]
    base_rgb = concept["spec"]["rgb"]
    invalid_ids = (topology_report or {}).get("invalid_building_ids") or set()
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform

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
            data=[{"polygon": gen_bundle["site_ring_wgs84"]}],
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
    if concept.get("proposed_green_spaces"):
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=[{"polygon": g["polygon_wgs84"]} for g in concept["proposed_green_spaces"]],
                get_polygon="polygon",
                get_fill_color=[34, 197, 94, 72],
                stroked=False,
                filled=True,
                pickable=False,
            )
        )

    # 3. Proposed internal roads
    if concept.get("proposed_roads"):
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=[{"polygon": r["polygon_wgs84"]} for r in concept["proposed_roads"]],
                get_polygon="polygon",
                get_fill_color=[71, 85, 105, 200],
                stroked=False,
                filled=True,
                pickable=False,
            )
        )

    # 3b. Proposed surface parking bays
    if concept.get("proposed_parking"):
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=[{"polygon": pk["polygon_wgs84"]} for pk in concept["proposed_parking"]],
                get_polygon="polygon",
                get_fill_color=[100, 116, 139, 185],
                get_line_color=[226, 232, 240, 200],
                line_width_min_pixels=1,
                stroked=True,
                filled=True,
                pickable=False,
            )
        )

    # 4. Live sun shadow footprints (only for LoD 1 & LoD 2)
    if lod_level != "LoD 0" and ev.get("shadows_wgs84"):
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
        ex_clean = [
            {"polygon": eb["polygon"], "height_m": eb["height_m"]}
            for eb in gen_bundle["existing_buildings"]
            if eb.get("polygon")
        ]
        if ex_clean:
            layers.append(
                pdk.Layer(
                    "PolygonLayer",
                    data=ex_clean,
                    get_polygon="polygon",
                    get_elevation="height_m",
                    extruded=(lod_level != "LoD 0"),
                    wireframe=False,
                    get_fill_color=[203, 213, 225, 195],
                    get_line_color=[100, 116, 139, 180],
                    pickable=False,
                )
            )

    # 6. Proposed buildings (LoD 0 / LoD 1 / LoD 2 with per-building color for errors & selection)
    bldg_records: list[dict[str, Any]] = []
    roof_tier_records: list[dict[str, Any]] = []

    for b in concept["proposed_buildings"]:
        bid = str(b["id"])
        is_inv = bid in invalid_ids
        is_sel = selected_building_id is not None and bid == selected_building_id
        _, topo_status = _building_topology_status_sl(bid, topology_report)
        eave_h = float(b.get("eave_height_m", b["height_m"]))
        ridge_h = float(b.get("ridge_height_m", eave_h))
        vol_disp = (
            0.0 if lod_level == "LoD 0" else (float(b.get("volume_lod1_m3", 0.0)) if lod_level == "LoD 1" else float(b.get("volume_lod2_m3", 0.0)))
        )

        if is_inv:
            fill_rgba = [220, 38, 38, 240]
            line_rgba = [127, 29, 29, 255]
        elif is_sel:
            fill_rgba = [245, 158, 11, 245]
            line_rgba = [180, 83, 9, 255]
        elif lod_level == "LoD 2":
            # Architectural stone/light facade walls under colored roof tiers
            fill_rgba = [241, 245, 249, 238]
            line_rgba = [100, 116, 139, 220]
        else:
            fill_rgba = list(base_rgb)
            line_rgba = [255, 255, 255, 220]

        bldg_records.append(
            {
                "polygon": b["polygon_wgs84"],
                "eave_height_m": eave_h,
                "ridge_height_m": ridge_h,
                "fill_color": fill_rgba,
                "line_color": line_rgba,
                "id": bid,
                "typology": f"{b.get('typology_sl', '')} ({b.get('roof_type_sl', '')})",
                "floors_sl": b.get("floors_sl", _format_floors_sl(b["floors"])),
                "btp_m2": int(round(float(b["btp_m2"]))),
                "volume_m3": int(round(vol_disp)),
                "units": b["units"],
                "daily_sun_hours": b.get("daily_sun_hours", 0.0),
                "solar_unshaded_pct": b["solar_unshaded_pct"],
                "topology_status": topo_status,
            }
        )

        # For LoD 2, add stepped roof ridge / parapet tiers in terracotta or slate color
        if lod_level == "LoD 2" and ridge_h > eave_h + 0.05:
            rtype = str(b.get("roof_type", "gable"))
            if is_inv:
                roof_rgba = [185, 28, 28, 245]
            elif is_sel:
                roof_rgba = [217, 119, 6, 245]
            elif rtype in ("gable", "hip") and concept_key == "A":
                roof_rgba = [194, 65, 12, 238]  # Terracotta
            else:
                roof_rgba = [51, 65, 85, 235]  # Architectural slate

            if rtype == "flat_parapet":
                ring_top = _inset_poly_wgs84(b["poly_d96"], 0.94, to_wgs)
                if ring_top:
                    roof_tier_records.append(
                        {"polygon": ring_top, "elevation_m": ridge_h, "fill_color": roof_rgba}
                    )
            else:
                for step_frac, scale_f in ((0.35, 0.82), (0.70, 0.54), (1.0, 0.26)):
                    ring_t = _inset_poly_wgs84(b["poly_d96"], scale_f, to_wgs)
                    if ring_t:
                        roof_tier_records.append(
                            {
                                "polygon": ring_t,
                                "elevation_m": round(eave_h + (ridge_h - eave_h) * step_frac, 2),
                                "fill_color": roof_rgba,
                            }
                        )

    layers.append(
        pdk.Layer(
            "PolygonLayer",
            data=bldg_records,
            get_polygon="polygon",
            get_elevation="eave_height_m",
            extruded=(lod_level != "LoD 0"),
            wireframe=(lod_level != "LoD 0"),
            stroked=True,
            filled=True,
            line_width_min_pixels=2 if lod_level == "LoD 0" else 1,
            get_fill_color="fill_color",
            get_line_color="line_color",
            pickable=True,
            auto_highlight=True,
        )
    )

    if lod_level == "LoD 2" and roof_tier_records:
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=roof_tier_records,
                get_polygon="polygon",
                get_elevation="elevation_m",
                extruded=True,
                wireframe=False,
                stroked=False,
                filled=True,
                get_fill_color="fill_color",
                pickable=False,
            )
        )

    view_state = pdk.ViewState(
        latitude=float(clat),
        longitude=float(clon),
        zoom=16.2,
        pitch=15 if lod_level == "LoD 0" else 52,
        bearing=-25,
    )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_provider="carto",
        map_style="light",
        tooltip={
            "html": (
                "<b>{id}</b> · {typology}<br/>"
                "Etažnost: {floors_sl} · Kap / Sleme: {eave_height_m} m / {ridge_height_m} m<br/>"
                "BTP: {btp_m2} m² · Prostornina: {volume_m3} m³ · Stanovanja: {units}<br/>"
                "Osončenost: {daily_sun_hours} h/dan ({solar_unshaded_pct} %)<br/>"
                "Topologija: {topology_status}"
            ),
            "style": {"backgroundColor": "#0F172A", "color": "#FFFFFF", "fontSize": "12px", "borderRadius": "6px"},
        },
    )


# ---------------------------------------------------------------------------
# 6. Renderer 2: Plotly True 3D Relief Surface + LoD 0 / LoD 1 / LoD 2 Meshes
# ---------------------------------------------------------------------------
def _faces_to_mesh3d(
    faces: list[list[tuple[float, float, float]]],
    ce: float,
    cn: float,
    color_hex: str,
    name: str,
    *,
    opacity: float = 0.96,
    showlegend: bool = True,
) -> go.Mesh3d | None:
    """Triangulate convex 3D polygon faces (EPSG:3794) into a single batched Plotly ``go.Mesh3d`` trace."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    ii: list[int] = []
    jj: list[int] = []
    kk: list[int] = []

    for face in faces:
        n = len(face)
        if n < 3:
            continue
        base_idx = len(xs)
        for px, py, pz in face:
            xs.append(float(px) - ce)
            ys.append(float(py) - cn)
            zs.append(float(pz))
        for m in range(1, n - 1):
            ii.append(base_idx)
            jj.append(base_idx + m)
            kk.append(base_idx + m + 1)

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
        opacity=opacity,
        flatshading=True,
        name=name,
        showlegend=showlegend,
        hoverinfo="skip",
        lighting=dict(ambient=0.58, diffuse=0.82, specular=0.18, roughness=0.68),
    )


def _build_extruded_boxes_mesh(
    buildings: list[dict[str, Any]],
    ce: float,
    cn: float,
    color_hex: str,
    name: str,
) -> go.Mesh3d | None:
    """Batch LoD 1 flat-roofed extruded rectangular/polygonal buildings into a single fast Plotly Mesh3d trace."""
    faces: list[list[tuple[float, float, float]]] = []
    for b in buildings:
        coords = list(b["poly_d96"].exterior.coords)[:-1]
        if len(coords) < 3:
            continue
        z0 = float(b.get("z_pad_m", b["base_elev_m"])) - 1.0
        z1 = float(b.get("z_pad_m", b["base_elev_m"])) + float(b.get("eave_height_m", b["height_m"]))
        n = len(coords)
        for m in range(n):
            a = coords[m]
            c2 = coords[(m + 1) % n]
            faces.append([(a[0], a[1], z0), (c2[0], c2[1], z0), (c2[0], c2[1], z1), (a[0], a[1], z1)])
        faces.append([(x, y, z1) for x, y in coords])
    return _faces_to_mesh3d(faces, ce, cn, color_hex, name)


def _fill_nan_nearest(arr: np.ndarray, fallback: float = 100.0) -> np.ndarray:
    """Fill any NaN/Inf cells via nearest valid neighbor so 3D terrain meshes never have holes or cliff artifacts."""
    out = np.asarray(arr, dtype=np.float32).copy()
    valid = np.isfinite(out)
    if np.all(valid):
        return out
    if not np.any(valid):
        return np.full_like(out, float(fallback), dtype=np.float32)
    _, indices = distance_transform_edt(~valid, return_indices=True)
    return out[tuple(indices)].astype(np.float32, copy=False)


def _latlon_to_tile_xy_float(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    lat_c = max(-85.0511, min(85.0511, float(lat)))
    n = 2.0 ** int(zoom)
    xt = (float(lon) + 180.0) / 360.0 * n
    lat_rad = math.radians(lat_c)
    yt = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n
    return xt, yt


@_st_cache_data(ttl=3600, show_spinner=False)
def _fetch_esri_satellite_rgb_cached(
    south: float,
    west: float,
    north: float,
    east: float,
    zoom: int,
    ny: int,
    nx: int,
) -> np.ndarray | None:
    """Fetch & stitch crisp Esri World Imagery XYZ tiles for a WGS84 bbox and resample to (ny, nx, 3) uint8."""
    try:
        x0_f, y0_f = _latlon_to_tile_xy_float(north, west, zoom)
        x1_f, y1_f = _latlon_to_tile_xy_float(south, east, zoom)
        tx_min = int(math.floor(min(x0_f, x1_f)))
        tx_max = int(math.floor(max(x0_f, x1_f)))
        ty_min = int(math.floor(min(y0_f, y1_f)))
        ty_max = int(math.floor(max(y0_f, y1_f)))

        # Cap tile grid cleanly to <= 16 tiles (fast & lightweight)
        while (tx_max - tx_min + 1) * (ty_max - ty_min + 1) > 16 and zoom > 11:
            zoom -= 1
            x0_f, y0_f = _latlon_to_tile_xy_float(north, west, zoom)
            x1_f, y1_f = _latlon_to_tile_xy_float(south, east, zoom)
            tx_min = int(math.floor(min(x0_f, x1_f)))
            tx_max = int(math.floor(max(x0_f, x1_f)))
            ty_min = int(math.floor(min(y0_f, y1_f)))
            ty_max = int(math.floor(max(y0_f, y1_f)))

        cols = tx_max - tx_min + 1
        rows = ty_max - ty_min + 1
        canvas = Image.new("RGB", (cols * 256, rows * 256))
        fetched = 0
        headers = {"User-Agent": "GeoNaselje3D/1.0 (geodesy-research)"}
        for ty in range(ty_min, ty_max + 1):
            for tx in range(tx_min, tx_max + 1):
                url = (
                    f"https://server.arcgisonline.com/ArcGIS/rest/services/"
                    f"World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
                )
                resp = requests.get(url, headers=headers, timeout=4)
                if resp.status_code == 200 and resp.content:
                    tile_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    canvas.paste(tile_img, ((tx - tx_min) * 256, (ty - ty_min) * 256))
                    fetched += 1
        if fetched == 0:
            return None

        px_left = max(0.0, (min(x0_f, x1_f) - tx_min) * 256.0)
        px_right = min(float(cols * 256), (max(x0_f, x1_f) - tx_min) * 256.0)
        px_top = max(0.0, (min(y0_f, y1_f) - ty_min) * 256.0)
        px_bot = min(float(rows * 256), (max(y0_f, y1_f) - ty_min) * 256.0)
        if px_right <= px_left + 2 or px_bot <= px_top + 2:
            return None

        cropped = canvas.crop((px_left, px_top, px_right, px_bot))
        resized = cropped.resize((int(nx), int(ny)), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)
    except Exception:
        return None


def sample_satellite_texture_for_dem_grid(
    x_grid_d96: np.ndarray,
    y_grid_d96: np.ndarray,
    spatial_bundle: dict[str, Any],
) -> tuple[np.ndarray, list[list[Any]], str]:
    """Sample a natural RGB satellite/orthophoto texture onto a 3D DEM grid and quantize to a 256-color Plotly surfacecolor.

    Priority:
    1. Crisp Esri World Imagery XYZ tiles (cached, 4–9 tiles, z=14..16).
    2. Sentinel-2 RGB from ``spatial_bundle["rgb_ds"]`` / ``s2_rgb`` resampled onto ``(y_grid_d96, x_grid_d96)``.
    3. Realistic shaded landcover/NDVI RGB synthesis (offline fallback, guarantees zero holes/errors).

    Returns ``(palette_index_grid_f32, plotly_256_colorscale, source_label)``.
    """
    x_arr = np.asarray(x_grid_d96, dtype=np.float64)
    y_arr = np.asarray(y_grid_d96, dtype=np.float64)
    nx = int(x_arr.size)
    ny = int(y_arr.size)
    y_ascending = bool(ny > 1 and y_arr[0] < y_arr[-1])

    minx, maxx = float(np.min(x_arr)), float(np.max(x_arr))
    miny, maxy = float(np.min(y_arr)), float(np.max(y_arr))
    span_m = max(maxx - minx, maxy - miny, 100.0)

    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True)
    lons, lats = to_wgs.transform([minx, maxx, minx, maxx], [miny, miny, maxy, maxy])
    west, east = float(min(lons)), float(max(lons))
    south, north = float(min(lats)), float(max(lats))

    if span_m <= 460.0:
        zoom = 16
    elif span_m <= 980.0:
        zoom = 15
    else:
        zoom = 14

    rgb_u8: np.ndarray | None = _fetch_esri_satellite_rgb_cached(
        round(south, 5), round(west, 5), round(north, 5), round(east, 5), zoom, ny, nx
    )
    src_label = f"Esri World Imagery (z={zoom})"

    # Fallback 1: Sentinel-2 RGB from spatial_bundle
    if rgb_u8 is None:
        rgb_ds = spatial_bundle.get("rgb_ds") or spatial_bundle.get("s2_rgb")
        mg = spatial_bundle.get("master_grid") or {}
        if rgb_ds is not None and "x_coords" in mg and "y_coords" in mg:
            try:
                gx = np.asarray(mg["x_coords"], dtype=np.float64)
                gy = np.asarray(mg["y_coords"], dtype=np.float64)
                gy_asc = gy.copy()
                flip_gy = bool(gy.size > 1 and gy[0] > gy[-1])
                if flip_gy:
                    gy_asc = gy[::-1]

                band_names = list(rgb_ds.data_vars)[:3] if hasattr(rgb_ds, "data_vars") else []
                if len(band_names) == 3:
                    yy, xx = np.meshgrid(y_arr, x_arr, indexing="ij")
                    pts = np.column_stack([yy.ravel(), xx.ravel()])
                    pts[:, 0] = np.clip(pts[:, 0], gy_asc[0], gy_asc[-1])
                    pts[:, 1] = np.clip(pts[:, 1], gx[0], gx[-1])
                    chans = []
                    for bn in band_names:
                        barr = np.asarray(rgb_ds[bn].values, dtype=np.float32)
                        if flip_gy:
                            barr = barr[::-1, :]
                        barr = _fill_nan_nearest(barr, fallback=0.1)
                        interp = RegularGridInterpolator((gy_asc, gx), barr, bounds_error=False, fill_value=None)
                        samp = interp(pts).reshape((ny, nx))
                        lo, hi = np.nanpercentile(samp, [2, 98])
                        denom = max(float(hi - lo), 1e-4)
                        ch = np.clip((samp - lo) / denom * 255.0, 0, 255).astype(np.uint8)
                        chans.append(ch)
                    rgb_u8 = np.stack(chans, axis=-1)
                    if y_ascending:
                        # RegularGridInterpolator already sampled at y_arr directly
                        y_ascending = False
                    src_label = "Sentinel-2 L2A RGB"
            except Exception:
                rgb_u8 = None
    elif y_ascending:
        # Esri image row 0 is North; flip if y_arr runs South->North
        rgb_u8 = rgb_u8[::-1, :, :].copy()

    # Fallback 2: Shaded natural landcover / NDVI RGB synthesis (offline guarantee)
    if rgb_u8 is None:
        mg = spatial_bundle.get("master_grid") or {}
        rasters = spatial_bundle.get("rasters") or {}
        rgb_synth = np.zeros((ny, nx, 3), dtype=np.uint8)
        rgb_synth[..., 0] = 122
        rgb_synth[..., 1] = 148
        rgb_synth[..., 2] = 104
        try:
            gx = np.asarray(mg["x_coords"], dtype=np.float64)
            gy = np.asarray(mg["y_coords"], dtype=np.float64)
            flip_gy = bool(gy.size > 1 and gy[0] > gy[-1])
            gy_asc = gy[::-1] if flip_gy else gy
            yy, xx = np.meshgrid(y_arr, x_arr, indexing="ij")
            pts = np.column_stack([
                np.clip(yy.ravel(), gy_asc[0], gy_asc[-1]),
                np.clip(xx.ravel(), gx[0], gx[-1]),
            ])
            wc_da = rasters.get("worldcover")
            if wc_da is not None:
                wc_arr = np.asarray(wc_da.values, dtype=np.float32)
                if flip_gy:
                    wc_arr = wc_arr[::-1, :]
                wc_arr = _fill_nan_nearest(wc_arr, fallback=30.0)
                interp_wc = RegularGridInterpolator(
                    (gy_asc, gx), wc_arr, method="nearest", bounds_error=False, fill_value=30.0
                )
                wc_s = np.round(interp_wc(pts).reshape((ny, nx))).astype(np.int32)
                palette_wc = {
                    10: (56, 98, 52),    # Forest
                    20: (116, 134, 82),  # Shrubland
                    30: (146, 174, 108), # Grassland
                    40: (186, 176, 114), # Cropland
                    50: (168, 162, 158), # Built-up
                    60: (184, 172, 154), # Bare
                    80: (66, 118, 166),  # Water
                }
                for code, col in palette_wc.items():
                    m = wc_s == code
                    if np.any(m):
                        rgb_synth[m] = col
        except Exception:
            pass
        rgb_u8 = rgb_synth
        src_label = "Sintetična tekstura rabe tal (WorldCover)"

    # Quantize RGB to 256-color palette for fast Plotly WebGL go.Surface rendering
    pil_img = Image.fromarray(rgb_u8, mode="RGB")
    q_img = pil_img.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    idx_grid = np.asarray(q_img, dtype=np.float32)
    raw_pal = q_img.getpalette() or ([120, 145, 110] * 256)
    if len(raw_pal) < 256 * 3:
        raw_pal = list(raw_pal) + [120, 145, 110] * (256 - len(raw_pal) // 3)
    colorscale: list[list[Any]] = [
        [i / 255.0, f"rgb({int(raw_pal[3 * i])},{int(raw_pal[3 * i + 1])},{int(raw_pal[3 * i + 2])})"]
        for i in range(256)
    ]
    return idx_grid, colorscale, src_label


def build_3d_location_context_map(
    site_info: dict[str, Any] | None,
    concept: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    terrain_radius_m: int = 700,
    gen_bundle: dict[str, Any] | None = None,
) -> folium.Map:
    """Build a compact 2D Folium location-context map showing where the 3D settlement sits inside the municipality."""
    mg = spatial_bundle["master_grid"]
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform

    site_poly: Polygon | None = concept.get("site_poly_d96")
    if site_poly is None and gen_bundle is not None:
        site_poly = gen_bundle.get("site_poly_d96")
    if site_poly is not None:
        ce, cn = float(site_poly.centroid.x), float(site_poly.centroid.y)
        s_minx, s_miny, s_maxx, s_maxy = site_poly.bounds
    else:
        ce, cn = float(mg["center_e"]), float(mg["center_n"])
        s_minx, s_miny, s_maxx, s_maxy = ce - 100.0, cn - 100.0, ce + 100.0, cn + 100.0

    clon, clat = to_wgs(ce, cn)
    half_span = max(float(terrain_radius_m) / 2.0, 0.58 * max(s_maxx - s_minx, s_maxy - s_miny))

    fmap = folium.Map(
        location=[float(clat), float(clon)],
        zoom_start=15,
        tiles=None,
        control_scale=True,
        max_zoom=19,
        scroll_wheel_zoom=True,
        height="340px",
    )

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="🛰️ Satelitska podlaga (Esri)",
        max_zoom=19,
        show=True,
    ).add_to(fmap)
    folium.WmsTileLayer(
        url=GURS_WMS_ENDPOINT,
        layers="SI.GURS.ZPD:DOF025",
        fmt="image/jpeg",
        transparent=False,
        version="1.1.1",
        attr="© GURS — DOF 0,25 m",
        name="🇸🇮 GURS Ortofoto (DOF 0,25 m)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(fmap)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="🛣️ Osnovna karta (OpenStreetMap)",
        max_zoom=19,
        show=False,
    ).add_to(fmap)
    folium.WmsTileLayer(
        url=GURS_WMS_ENDPOINT,
        layers=GURS_KN_LAYERS,
        fmt="image/png",
        transparent=True,
        version="1.1.1",
        attr="© GURS — Kataster nepremičnin",
        name="📐 GURS Kataster nepremičnin (parcele)",
        overlay=True,
        control=True,
        show=False,
    ).add_to(fmap)

    # 1. Municipality / AOI outer boundary
    aoi_gj = spatial_bundle.get("aoi_polygon_wgs84")
    fg_aoi = folium.FeatureGroup(name=f"Meja občine / AOI ({mg.get('municipality_label', '')})", show=True)
    if aoi_gj is not None:
        folium.GeoJson(
            {"type": "Feature", "geometry": aoi_gj, "properties": {}},
            style_function=lambda _f: {
                "color": "#475569",
                "weight": 2.0,
                "dashArray": "6, 4",
                "fill": False,
                "fillOpacity": 0.0,
            },
            tooltip=f"Meja območja: {mg.get('municipality_label', '')}",
        ).add_to(fg_aoi)
    elif mg.get("bbox_4326") and len(mg["bbox_4326"]) == 4:
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in mg["bbox_4326"])
        folium.Rectangle(
            bounds=[[min_lat, min_lon], [max_lat, max_lon]],
            color="#475569",
            weight=2.0,
            dash_array="6, 4",
            fill=False,
            tooltip=f"Meja analize: {mg.get('municipality_label', '')}",
        ).add_to(fg_aoi)
    fg_aoi.add_to(fmap)

    # 2. Full MCDA candidate site polygon (soft amber dashed outline)
    cand_gj = (site_info or {}).get("polygon_wgs84")
    if cand_gj is not None:
        fg_cand = folium.FeatureGroup(name="🎯 Celotno MCDA kandidatno območje", show=True)
        folium.GeoJson(
            {"type": "Feature", "geometry": cand_gj, "properties": {}},
            style_function=lambda _f: {
                "color": "#F59E0B",
                "weight": 2.2,
                "dashArray": "5, 4",
                "fillColor": "#F59E0B",
                "fillOpacity": 0.06,
            },
            tooltip=f"MCDA območje: {(site_info or {}).get('label', '')}",
        ).add_to(fg_cand)
        fg_cand.add_to(fmap)

    # 3. Active 3D relief extent dashed box (±half_span)
    rel_box_d96 = box(ce - half_span, cn - half_span, ce + half_span, cn + half_span)
    rel_box_wgs = shapely_transform(to_wgs, rel_box_d96)
    fg_rel = folium.FeatureGroup(name=f"🏔️ Obseg 3D reliefa ({int(round(half_span * 2))} m)", show=True)
    folium.GeoJson(
        {"type": "Feature", "geometry": mapping(rel_box_wgs), "properties": {}},
        style_function=lambda _f: {
            "color": "#6366F1",
            "weight": 2.0,
            "dashArray": "4, 5",
            "fill": False,
            "fillOpacity": 0.0,
        },
        tooltip=f"Obseg 3D modela terena (±{int(round(half_span))} m okoli naselja)",
    ).add_to(fg_rel)
    fg_rel.add_to(fmap)

    # 4. Exact 3D settlement footprint boundary + proposed building footprints
    fg_set = folium.FeatureGroup(name="🏘️ 3D Zasnova naselja in stavbe", show=True)
    if site_poly is not None:
        site_wgs = shapely_transform(to_wgs, site_poly)
        folium.GeoJson(
            {"type": "Feature", "geometry": mapping(site_wgs), "properties": {}},
            style_function=lambda _f: {
                "color": "#0F766E",
                "weight": 3.0,
                "fillColor": "#14B8A6",
                "fillOpacity": 0.14,
            },
            tooltip=f"Območje 3D zasnove ({site_poly.area / 10000.0:.2f} ha)",
        ).add_to(fg_set)

    b_col = (concept.get("spec") or {}).get("hex", "#0F766E")
    b_feats = []
    for b in concept.get("proposed_buildings") or []:
        ring = b.get("polygon_wgs84")
        if ring and len(ring) >= 4:
            b_feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {"id": b.get("id", "")},
                }
            )
    if b_feats:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": b_feats},
            style_function=lambda _f, _c=b_col: {
                "color": "#0F172A",
                "weight": 1.0,
                "fillColor": _c,
                "fillOpacity": 0.78,
            },
        ).add_to(fg_set)

    loc_hint = (site_info or {}).get("location_hint") or ""
    hint_sep = f" · {loc_hint}" if loc_hint else ""
    pin_tip = (
        f"<b>📍 3D Zasnova naselja{hint_sep}</b><br>"
        f"D96/TM: E {ce:.0f} m, N {cn:.0f} m<br>"
        f"WGS84: {clat:.5f}° N, {clon:.5f}° E"
    )
    pin_html = (
        "<div style='background:#0F766E;color:#FFFFFF;border:2.5px solid #FFFFFF;"
        "border-radius:999px;width:28px;height:28px;line-height:23px;text-align:center;"
        "font-size:13px;box-shadow:0 2px 8px rgba(15,23,42,0.45);'>📍</div>"
    )
    folium.Marker(
        location=[float(clat), float(clon)],
        icon=folium.DivIcon(html=pin_html, icon_size=(28, 28), icon_anchor=(14, 14)),
        tooltip=pin_tip,
    ).add_to(fg_set)
    fg_set.add_to(fmap)

    # Fit cleanly to the 3D relief extent box so settlement + neighborhood context are immediately legible
    rb_w, rb_s, rb_e, rb_n = rel_box_wgs.bounds
    fmap.fit_bounds([[rb_s, rb_w], [rb_n, rb_e]], padding=(18, 18))
    map_var = fmap.get_name()
    fmap.get_root().script.add_child(
        folium.Element(
            f"""
            setTimeout(function() {{
                try {{
                    {map_var}.invalidateSize(true);
                    {map_var}.fitBounds([[{rb_s}, {rb_w}], [{rb_n}, {rb_e}]], {{padding: [18, 18]}});
                }} catch (e) {{}}
            }}, 160);
            """
        )
    )

    Fullscreen(position="topleft").add_to(fmap)
    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def _collect_existing_buildings_in_extent(
    spatial_bundle: dict[str, Any],
    ce: float,
    cn: float,
    half_span: float,
    site_poly_d96: Polygon,
    elev_interp: RegularGridInterpolator,
    fallback_z: float,
    max_buildings: int = 180,
) -> list[dict[str, Any]]:
    """Collect up to ``max_buildings`` nearest existing OSM buildings inside the visible 3D terrain extent."""
    raw_bldgs = (spatial_bundle.get("vectors") or {}).get("buildings") or []
    if not raw_bldgs:
        return []

    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    extent_box = box(ce - half_span, cn - half_span, ce + half_span, cn + half_span)
    site_buf = site_poly_d96.buffer(2.0)

    candidates: list[tuple[float, Polygon, float]] = []
    for rec in raw_bldgs:
        ring = rec.get("polygon_wgs84")
        if not ring or len(ring) < 4:
            continue
        try:
            poly_w = Polygon(ring)
            if not poly_w.is_valid or poly_w.is_empty:
                continue
            poly_d = shapely_transform(to_d96, poly_w)
            if not extent_box.intersects(poly_d):
                continue
            if site_buf.intersects(poly_d):
                continue
            if poly_d.area < 12.0:
                continue
            cpt = poly_d.centroid
            dist = math.hypot(float(cpt.x) - ce, float(cpt.y) - cn)
            h_m = float(np.clip(float(rec.get("height_m") or 8.0), 3.5, 28.0))
            candidates.append((dist, poly_d, h_m))
        except Exception:
            continue

    candidates.sort(key=lambda t: t[0])
    out: list[dict[str, Any]] = []
    for _dist, poly_d, h_m in candidates[:max_buildings]:
        cpt = poly_d.centroid
        z_base = float(_sample_dem_points(elev_interp, np.array([cpt.x]), np.array([cpt.y]), fallback_z)[0])
        out.append({"poly_d96": poly_d, "base_elev_m": z_base, "height_m": h_m})
    return out


def build_plotly_3d_terrain_scene(
    gen_bundle: dict[str, Any],
    spatial_bundle: dict[str, Any],
    concept_key: str = "A",
    *,
    mcda_result: dict[str, Any] | None = None,
    color_by: str = "elevation",
    z_exag: float = 1.5,
    terrain_extent_m: int = 700,
    lod_level: str = "LoD 2",
    selected_building_id: str | None = None,
    topology_report: dict[str, Any] | None = None,
) -> go.Figure:
    """Build a true 3D Plotly DEM terrain surface (350/700/1400 m extent) with elevation, hole-free MCDA, or satellite texture + LoD 0/1/2 buildings."""
    mg = spatial_bundle["master_grid"]
    ce, cn = float(gen_bundle["centroid_d96"][0]), float(gen_bundle["centroid_d96"][1])
    x_coords = np.asarray(mg["x_coords"], dtype=np.float64)
    y_coords = np.asarray(mg["y_coords"], dtype=np.float64)
    elev_full_raw = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)
    z_med_full = float(np.nanmedian(elev_full_raw)) if np.any(np.isfinite(elev_full_raw)) else 100.0
    elev_full = _fill_nan_nearest(elev_full_raw, fallback=z_med_full)

    s_minx, s_miny, s_maxx, s_maxy = gen_bundle["site_poly_d96"].bounds
    req_half = max(120.0, float(terrain_extent_m) / 2.0)
    half_span = max(req_half, 0.58 * max(s_maxx - s_minx, s_maxy - s_miny))

    x_min_clip = max(float(np.min(x_coords)), ce - half_span)
    x_max_clip = min(float(np.max(x_coords)), ce + half_span)
    y_min_clip = max(float(np.min(y_coords)), cn - half_span)
    y_max_clip = min(float(np.max(y_coords)), cn + half_span)
    if x_max_clip <= x_min_clip + 10.0:
        x_min_clip, x_max_clip = float(np.min(x_coords)), float(np.max(x_coords))
    if y_max_clip <= y_min_clip + 10.0:
        y_min_clip, y_max_clip = float(np.min(y_coords)), float(np.max(y_coords))

    # Build smooth 90x90 mesh over the active relief extent (instant <0.5 s WebGL even at 1400 m)
    n_mesh = 90
    x_sub = np.linspace(x_min_clip, x_max_clip, n_mesh, dtype=np.float64)
    y_sub = np.linspace(y_max_clip, y_min_clip, n_mesh, dtype=np.float64)  # North -> South

    flip_y = bool(y_coords.size > 1 and y_coords[0] > y_coords[-1])
    y_asc = y_coords[::-1] if flip_y else y_coords
    elev_asc = elev_full[::-1, :] if flip_y else elev_full
    elev_interp = RegularGridInterpolator((y_asc, x_coords), elev_asc, bounds_error=False, fill_value=None)

    yy, xx = np.meshgrid(y_sub, x_sub, indexing="ij")
    pts_grid = np.column_stack([
        np.clip(yy.ravel(), y_asc[0], y_asc[-1]),
        np.clip(xx.ravel(), x_coords[0], x_coords[-1]),
    ])
    Z = elev_interp(pts_grid).reshape((n_mesh, n_mesh)).astype(np.float32)
    Z = _fill_nan_nearest(Z, fallback=z_med_full)
    z_med = float(np.median(Z))

    X = x_sub - ce
    Y = y_sub - cn

    mode_key = str(color_by or "elevation").strip().lower()
    surface_kw: dict[str, Any] = {
        "x": X,
        "y": Y,
        "z": Z,
        "opacity": 0.96,
        "name": "Teren (DMR D96/TM)",
    }

    if mode_key in ("suitability", "mcda") and mcda_result is not None:
        # Hole-free MCDA surface: map excluded/NaN pixels to strictly finite -5.0 (neutral slate gray #94A3B8)
        sc_da = mcda_result.get("suitability_score")
        sc_raw = (
            np.asarray(sc_da.values, dtype=np.float32)
            if sc_da is not None
            else np.asarray(mcda_result["suitability_score_zeroed"], dtype=np.float32)
        )
        excl_raw = np.asarray(mcda_result.get("exclusion_mask", np.zeros_like(sc_raw, dtype=bool)), dtype=bool)
        sc_clean = np.where((~excl_raw) & np.isfinite(sc_raw), np.clip(sc_raw, 0.0, 100.0), -5.0).astype(np.float32)
        sc_asc = sc_clean[::-1, :] if flip_y else sc_clean
        sc_interp = RegularGridInterpolator(
            (y_asc, x_coords), sc_asc, method="nearest", bounds_error=False, fill_value=-5.0
        )
        surf_color = sc_interp(pts_grid).reshape((n_mesh, n_mesh)).astype(np.float32)
        surf_color = np.where(np.isfinite(surf_color), surf_color, -5.0).astype(np.float32)

        # cmin=-5.0, cmax=100.0 -> 0.0 sits at 5/105 ≈ 0.0476
        t0 = 5.0 / 105.0
        mcda_colorscale = [
            [0.0, "#94A3B8"],
            [t0 - 0.002, "#94A3B8"],
            [t0, "#E11D48"],
            [t0 + 0.35 * (1.0 - t0), "#F97316"],
            [t0 + 0.55 * (1.0 - t0), "#FACC15"],
            [t0 + 0.78 * (1.0 - t0), "#34D399"],
            [1.0, "#0F766E"],
        ]
        surface_kw.update(
            {
                "surfacecolor": surf_color,
                "colorscale": mcda_colorscale,
                "cmin": -5.0,
                "cmax": 100.0,
                "showscale": True,
                "colorbar": dict(title="MCDA (0–100)", len=0.55, thickness=14),
            }
        )
    elif mode_key == "satellite":
        idx_grid, sat_colorscale, _sat_src = sample_satellite_texture_for_dem_grid(x_sub, y_sub, spatial_bundle)
        idx_grid = np.where(np.isfinite(idx_grid), idx_grid, 0.0).astype(np.float32)
        surface_kw.update(
            {
                "surfacecolor": idx_grid,
                "colorscale": sat_colorscale,
                "cmin": 0.0,
                "cmax": 255.0,
                "showscale": False,
                "opacity": 1.0,
                "lighting": dict(ambient=0.78, diffuse=0.45, specular=0.05),
            }
        )
    else:
        surface_kw.update(
            {
                "surfacecolor": Z,
                "colorscale": "Earth",
                "showscale": True,
                "colorbar": dict(title="Višina [m n.m.]", len=0.55, thickness=14),
            }
        )

    fig = go.Figure()
    fig.add_trace(go.Surface(**surface_kw))

    # Nearby existing OSM buildings inside the visible relief extent (capped to 180 nearest)
    existing_ctx_3d = _collect_existing_buildings_in_extent(
        spatial_bundle,
        ce,
        cn,
        half_span,
        gen_bundle["site_poly_d96"],
        elev_interp,
        z_med,
        max_buildings=180,
    )
    if existing_ctx_3d:
        ex_tr = _build_extruded_boxes_mesh(existing_ctx_3d, ce, cn, "#CBD5E1", "Obstoječe stavbe (OSM)")
        if ex_tr is not None:
            ex_tr.update(opacity=0.88)
            fig.add_trace(ex_tr)

    concept = gen_bundle["concepts"][concept_key]
    bldgs = concept["proposed_buildings"]
    invalid_ids = (topology_report or {}).get("invalid_building_ids") or set()
    base_hex = concept["spec"]["hex"]

    normal_bldgs = [b for b in bldgs if b["id"] not in invalid_ids and b["id"] != selected_building_id]
    selected_bldgs = [b for b in bldgs if b["id"] == selected_building_id and b["id"] not in invalid_ids]
    invalid_bldgs = [b for b in bldgs if b["id"] in invalid_ids]

    if lod_level == "LoD 0":
        # Flat 2D footprints draped +0.3 m above DEM surface
        for grp, col_hex, grp_name in (
            (normal_bldgs, base_hex, f"{concept['spec']['short_sl']} (LoD 0)"),
            (selected_bldgs, "#F59E0B", "Izbrana stavba"),
            (invalid_bldgs, "#DC2626", "Topološka napaka"),
        ):
            if not grp:
                continue
            fp_faces: list[list[tuple[float, float, float]]] = []
            for b in grp:
                coords = list(b["poly_d96"].exterior.coords)[:-1]
                z_fp = float(b.get("z_pad_m", b["base_elev_m"])) + 0.3
                fp_faces.append([(x, y, z_fp) for x, y in coords])
            tr = _faces_to_mesh3d(fp_faces, ce, cn, col_hex, grp_name, opacity=0.92)
            if tr is not None:
                fig.add_trace(tr)

    elif lod_level == "LoD 1":
        for grp, col_hex, grp_name in (
            (normal_bldgs, base_hex, f"{concept['spec']['short_sl']} (LoD 1)"),
            (selected_bldgs, "#F59E0B", "Izbrana stavba"),
            (invalid_bldgs, "#DC2626", "Topološka napaka"),
        ):
            if not grp:
                continue
            tr = _build_extruded_boxes_mesh(grp, ce, cn, col_hex, grp_name)
            if tr is not None:
                fig.add_trace(tr)

    else:
        # LoD 2: Distinct architectural stone walls + terracotta/slate pitched roofs
        wall_faces_norm: list[list[tuple[float, float, float]]] = []
        roof_faces_terra: list[list[tuple[float, float, float]]] = []
        roof_faces_slate: list[list[tuple[float, float, float]]] = []
        sel_faces: list[list[tuple[float, float, float]]] = []
        inv_faces: list[list[tuple[float, float, float]]] = []

        for b in bldgs:
            surf = b.get("lod2_surfaces") or build_lod2_building_geometry(b)
            w_f = surf.get("WallSurface") or []
            r_f = surf.get("RoofSurface") or []
            bid = b["id"]
            if bid in invalid_ids:
                inv_faces.extend(w_f)
                inv_faces.extend(r_f)
            elif selected_building_id is not None and bid == selected_building_id:
                sel_faces.extend(w_f)
                sel_faces.extend(r_f)
            else:
                wall_faces_norm.extend(w_f)
                if b.get("roof_type") in ("gable", "hip") and concept_key == "A":
                    roof_faces_terra.extend(r_f)
                else:
                    roof_faces_slate.extend(r_f)

        for faces_grp, col_hex, g_name in (
            (wall_faces_norm, "#F1F5F9", "Fasade (LoD 2)"),
            (roof_faces_terra, "#C2410C", "Strehe — opečne (LoD 2)"),
            (roof_faces_slate, "#334155", "Strehe — temne / atika (LoD 2)"),
            (sel_faces, "#F59E0B", "Izbrana stavba"),
            (inv_faces, "#DC2626", "Topološka napaka"),
        ):
            if faces_grp:
                tr = _faces_to_mesh3d(faces_grp, ce, cn, col_hex, g_name, opacity=0.97)
                if tr is not None:
                    fig.add_trace(tr)

    # Interactive semantic hover markers at building roof tops
    if bldgs:
        hx, hy, hz, htxt, hcol = [], [], [], [], []
        for b in bldgs:
            cpt = b["poly_d96"].centroid
            hx.append(float(cpt.x) - ce)
            hy.append(float(cpt.y) - cn)
            z_top = (
                float(b.get("z_pad_m", b["base_elev_m"])) + 0.6
                if lod_level == "LoD 0"
                else float(b.get("z_pad_m", b["base_elev_m"])) + float(b.get("ridge_height_m", b["height_m"])) + 0.8
            )
            hz.append(z_top)
            rec = get_building_semantic_record(b, topology_report=topology_report, lod_level=lod_level)
            htxt.append(
                f"<b>{rec['id']}</b> · {rec['typology_and_roof']}<br>"
                f"Etaže: {rec['floors_sl']} · Kap / Sleme: {rec['eave_height_m']} / {rec['ridge_height_m']} m<br>"
                f"BTP: {rec['btp_m2']:.0f} m² · Prostornina: {rec['volume_m3']:.0f} m³ · Stanovanja: {rec['units']}<br>"
                f"Osončenost: {rec['daily_sun_hours']:.1f} h/dan ({rec['daily_unshaded_pct']:.0f} %)<br>"
                f"Topologija: {rec['topology_status']}"
            )
            hcol.append("#DC2626" if b["id"] in invalid_ids else ("#F59E0B" if b["id"] == selected_building_id else "#0F766E"))
        fig.add_trace(
            go.Scatter3d(
                x=hx,
                y=hy,
                z=hz,
                mode="markers",
                marker=dict(size=4, color=hcol, opacity=0.85),
                hovertext=htxt,
                hovertemplate="%{hovertext}<extra></extra>",
                name="Semantični vpogled (hover)",
                showlegend=False,
            )
        )

    site_coords = list(gen_bundle["site_poly_d96"].exterior.coords)
    bx = [float(p[0]) - ce for p in site_coords]
    by = [float(p[1]) - cn for p in site_coords]
    bz = [
        float(_sample_dem_points(elev_interp, np.array([float(p[0])]), np.array([float(p[1])]), z_med)[0]) + 1.0
        for p in site_coords
    ]
    fig.add_trace(
        go.Scatter3d(
            x=bx,
            y=by,
            z=bz,
            mode="lines",
            line=dict(color="#0F766E", width=4.5),
            name="Meja območja zasnove",
        )
    )

    xy_span = max(float(abs(X[-1] - X[0])), float(abs(Y[0] - Y[-1])), 100.0)
    z_span = max(float(np.max(Z) - np.min(Z)) + 18.0, 25.0)
    z_ratio = max(0.14, min(1.25, (z_span / xy_span) * float(z_exag)))

    fig.update_layout(
        height=550,
        margin=dict(l=0, r=0, t=28, b=0),
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", y=1.01, x=0.01),
        scene=dict(
            xaxis=dict(title=f"ΔE [m] (E={ce:.0f})", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            yaxis=dict(title=f"ΔN [m] (N={cn:.0f})", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            zaxis=dict(title="Nadmorska višina [m n.m.]", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=z_ratio),
            camera=dict(eye=dict(x=1.35, y=-1.45, z=0.85)),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# 7. Thesis-Ready 2D Geodetic Terrain Cross-Section & Hourly Solar Curve
# ---------------------------------------------------------------------------
def build_terrain_cross_section_figure(
    concept: dict[str, Any],
    spatial_bundle: dict[str, Any],
    axis: str = "steepest",
) -> go.Figure:
    """Build a 2D geodetic terrain cross-section showing original DEM, leveled building pads, Cut (red), Fill (blue), and buildings."""
    mg = spatial_bundle["master_grid"]
    rasters = spatial_bundle.get("rasters") or {}
    elev_arr = np.asarray(rasters["elevation_m"].values, dtype=np.float32)
    interp, fallback_z = _build_dem_interpolator(elev_arr, mg)

    bldgs = concept.get("proposed_buildings") or []
    site_poly: Polygon | None = concept.get("site_poly_d96")
    if site_poly is not None:
        cx, cy = float(site_poly.centroid.x), float(site_poly.centroid.y)
        minx, miny, maxx, maxy = site_poly.bounds
        span = max(80.0, math.hypot(maxx - minx, maxy - miny) * 0.65)
    elif bldgs:
        u_b = unary_union([b["poly_d96"] for b in bldgs])
        cx, cy = float(u_b.centroid.x), float(u_b.centroid.y)
        minx, miny, maxx, maxy = u_b.bounds
        span = max(80.0, math.hypot(maxx - minx, maxy - miny) * 0.75)
    else:
        cx, cy = float(mg["center_e"]), float(mg["center_n"])
        span = 100.0

    # Determine transect unit vector (dx, dy)
    if axis == "ew":
        ux, uy = 1.0, 0.0
        axis_label = "Prečni prerez (Z–V)"
    else:
        # Compute local DEM gradient around site centroid to find steepest slope direction (padnica)
        h_d = max(15.0, float(mg["resolution_m"]))
        z_e = float(_sample_dem_points(interp, np.array([cx + h_d]), np.array([cy]), fallback_z)[0])
        z_w = float(_sample_dem_points(interp, np.array([cx - h_d]), np.array([cy]), fallback_z)[0])
        z_n = float(_sample_dem_points(interp, np.array([cx]), np.array([cy + h_d]), fallback_z)[0])
        z_s = float(_sample_dem_points(interp, np.array([cx]), np.array([cy - h_d]), fallback_z)[0])
        gx = (z_e - z_w) / (2.0 * h_d)
        gy = (z_n - z_s) / (2.0 * h_d)
        gmag = math.hypot(gx, gy)
        if gmag > 1e-4:
            # Slice uphill -> downhill (high to low) or low to high cleanly
            ux, uy = gx / gmag, gy / gmag
        else:
            ux, uy = 0.0, 1.0
        axis_label = "Glavna padnica (smer največjega naklona)"

    # Optimize lateral offset slightly so the transect passes through the maximum number of buildings
    nx, ny = -uy, ux
    best_offset = 0.0
    best_hits = -1
    if bldgs:
        for off in np.linspace(-min(35.0, span * 0.35), min(35.0, span * 0.35), 15):
            ocx, ocy = cx + nx * float(off), cy + ny * float(off)
            cand_line = LineString([(ocx - ux * span, ocy - uy * span), (ocx + ux * span, ocy + uy * span)])
            hits = sum(1 for b in bldgs if cand_line.intersects(b["poly_d96"]))
            if hits > best_hits:
                best_hits = hits
                best_offset = float(off)

    tcx = cx + nx * best_offset
    tcy = cy + ny * best_offset
    p0 = (tcx - ux * span, tcy - uy * span)
    p1 = (tcx + ux * span, tcy + uy * span)
    transect_len = 2.0 * span
    transect_line = LineString([p0, p1])

    # Sample 180 points along transect
    n_pts = 180
    s_vals = np.linspace(0.0, transect_len, n_pts, dtype=np.float64)
    xs = p0[0] + ux * s_vals
    ys = p0[1] + uy * s_vals
    z_terr = _sample_dem_points(interp, xs, ys, fallback_z)

    fig = go.Figure()

    # Original DEM terrain line
    fig.add_trace(
        go.Scatter(
            x=s_vals,
            y=z_terr,
            mode="lines",
            line=dict(color="#1E293B", width=2.2, dash="dash"),
            name="Izvorni teren (DMR)",
            hovertemplate="Razdalja: %{x:.1f} m<br>Teren: %{y:.2f} m n.m.<extra></extra>",
        )
    )

    # Intersect buildings along transect and draw Cut (red), Fill (blue), Pad, and Building silhouettes
    cut_legend_shown = False
    fill_legend_shown = False
    bldg_legend_shown = False
    pad_legend_shown = False
    bldg_hex = concept["spec"]["hex"]

    for b in bldgs:
        bp: Polygon = b["poly_d96"]
        inter = transect_line.intersection(bp.buffer(0.6))
        if inter.is_empty:
            continue
        segs = [inter] if inter.geom_type == "LineString" else (
            [g for g in inter.geoms if g.geom_type == "LineString"] if hasattr(inter, "geoms") else []
        )
        for seg in segs:
            if seg.length < 1.5:
                continue
            c0, c1 = seg.coords[0], seg.coords[-1]
            s0 = (c0[0] - p0[0]) * ux + (c0[1] - p0[1]) * uy
            s1 = (c1[0] - p0[0]) * ux + (c1[1] - p0[1]) * uy
            if s1 < s0:
                s0, s1 = s1, s0

            s_seg = np.linspace(s0, s1, 24, dtype=np.float64)
            x_seg = p0[0] + ux * s_seg
            y_seg = p0[1] + uy * s_seg
            z_seg = _sample_dem_points(interp, x_seg, y_seg, fallback_z)
            z_pad = float(b.get("z_pad_m", b["base_elev_m"]))
            z_roof = z_pad + float(b["height_m"])

            # Cut fill polygon (where terrain > z_pad -> Red)
            z_cut_top = np.maximum(z_seg, z_pad)
            if float(np.max(z_cut_top - z_pad)) > 0.03:
                poly_x = np.concatenate([s_seg, s_seg[::-1]])
                poly_y = np.concatenate([z_cut_top, np.full_like(s_seg, z_pad)])
                fig.add_trace(
                    go.Scatter(
                        x=poly_x,
                        y=poly_y,
                        fill="toself",
                        fillcolor="rgba(239, 68, 68, 0.45)",
                        line=dict(color="rgba(239, 68, 68, 0.85)", width=0.8),
                        mode="lines",
                        name="Izkop (Cut)",
                        legendgroup="cut",
                        showlegend=not cut_legend_shown,
                        hoverinfo="skip",
                    )
                )
                cut_legend_shown = True

            # Fill polygon (where terrain < z_pad -> Blue)
            z_fill_bot = np.minimum(z_seg, z_pad)
            if float(np.max(z_pad - z_fill_bot)) > 0.03:
                poly_x = np.concatenate([s_seg, s_seg[::-1]])
                poly_y = np.concatenate([np.full_like(s_seg, z_pad), z_fill_bot[::-1]])
                fig.add_trace(
                    go.Scatter(
                        x=poly_x,
                        y=poly_y,
                        fill="toself",
                        fillcolor="rgba(59, 130, 246, 0.45)",
                        line=dict(color="rgba(59, 130, 246, 0.85)", width=0.8),
                        mode="lines",
                        name="Nasip (Fill)",
                        legendgroup="fill",
                        showlegend=not fill_legend_shown,
                        hoverinfo="skip",
                    )
                )
                fill_legend_shown = True

            # Building architectural silhouette (z_pad -> z_roof)
            fig.add_trace(
                go.Scatter(
                    x=[s0, s1, s1, s0, s0],
                    y=[z_pad, z_pad, z_roof, z_roof, z_pad],
                    fill="toself",
                    fillcolor=bldg_hex,
                    opacity=0.28,
                    line=dict(color=bldg_hex, width=1.8),
                    mode="lines",
                    name="Predlagane stavbe",
                    legendgroup="bldgs",
                    showlegend=not bldg_legend_shown,
                    hovertemplate=(
                        f"<b>Objekt {b['id']}</b><br>"
                        f"Kota platoja: {z_pad:.2f} m n.m.<br>"
                        f"Višina: {b['height_m']:.1f} m ({b['floors']} et.)<br>"
                        f"Izkop: {b.get('cut_m3', 0):.0f} m³ · Nasip: {b.get('fill_m3', 0):.0f} m³"
                        "<extra></extra>"
                    ),
                )
            )
            bldg_legend_shown = True

            # Solid teal leveled pad line
            fig.add_trace(
                go.Scatter(
                    x=[s0, s1],
                    y=[z_pad, z_pad],
                    mode="lines",
                    line=dict(color="#0F766E", width=3.0),
                    name="Niveliran plato",
                    legendgroup="pad",
                    showlegend=not pad_legend_shown,
                    hoverinfo="skip",
                )
            )
            pad_legend_shown = True

    ew = concept.get("earthwork_balance") or {}
    cut_tot = float(ew.get("cut_m3", 0.0))
    fill_tot = float(ew.get("fill_m3", 0.0))
    net_tot = cut_tot - fill_tot
    summary_txt = f"Izkop: {cut_tot:,.0f} m³ · Nasip: {fill_tot:,.0f} m³ · Bilanca: {net_tot:+,.0f} m³"

    fig.update_layout(
        title=dict(
            text=f"2D Geodetski prerez terena — {axis_label}<br><sup>{summary_txt}</sup>",
            font=dict(size=13, color="#0F172A"),
        ),
        height=340,
        margin=dict(l=15, r=15, t=58, b=35),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis=dict(title="Razdalja vzdolž prereza [m]", gridcolor="#E2E8F0"),
        yaxis=dict(title="Nadmorska višina [m n.m.]", gridcolor="#E2E8F0"),
        legend=dict(orientation="h", y=-0.22, x=0.0, font=dict(size=11)),
    )
    return fig


def build_hourly_solar_curve_figure(eval_bundle: dict[str, Any]) -> go.Figure:
    """Build a crisp Plotly curve showing hourly unshaded sunlight (%) across daylight hours (06:00–19:00) for A, B, C."""
    season_lbl = SEASON_SPECS.get(eval_bundle.get("season", "winter"), {}).get("label_sl", "Zima")
    fig = go.Figure()
    for ck in ("A", "B", "C"):
        ev = eval_bundle["evaluations"][ck]
        prof = ev.get("hourly_profile") or []
        if not prof:
            continue
        spec = CONCEPT_SPECS[ck]
        hrs = [p["hour_label"] for p in prof]
        vals = [p["unshaded_pct"] for p in prof]
        alts = [p["sun_alt_deg"] for p in prof]
        fig.add_trace(
            go.Scatter(
                x=hrs,
                y=vals,
                mode="lines+markers",
                name=f"{spec['short_sl']} ({ev['daily_sun_hours']:.1f} h)",
                line=dict(color=spec["hex"], width=2.6),
                marker=dict(size=6),
                customdata=alts,
                hovertemplate=(
                    f"<b>{spec['short_sl']}</b><br>"
                    "Ura: %{x}<br>"
                    "Nezasenčenost: %{y:.1f} %<br>"
                    "Višina sonca: %{customdata:.1f}°<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Urni potek osončenosti skozi dan — {season_lbl}<br><sup>Sence sosednjih objektov + horizont reliefa (DMR)</sup>",
            font=dict(size=13, color="#0F172A"),
        ),
        height=340,
        margin=dict(l=15, r=15, t=58, b=35),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis=dict(title="Sončna ura dneva", gridcolor="#E2E8F0"),
        yaxis=dict(title="Nezasenčenost [%]", range=[0, 106], gridcolor="#E2E8F0"),
        legend=dict(orientation="h", y=-0.22, x=0.0, font=dict(size=11)),
    )
    return fig


# ---------------------------------------------------------------------------
# 8. GeoJSON Export & Full Parts 1–4 Technical Report Synthesis
# ---------------------------------------------------------------------------
def export_concept_geojson(gen_bundle: dict[str, Any], concept_key: str = "A") -> bytes:
    """Export proposed buildings, roads, parking bays, green spaces, and site boundary as WGS84 GeoJSON bytes."""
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
                    "z_pad_m": b.get("z_pad_m", b["base_elev_m"]),
                    "slope_deg": b["slope_deg"],
                    "cut_m3": b.get("cut_m3", 0.0),
                    "fill_m3": b.get("fill_m3", 0.0),
                    "net_balance_m3": b.get("net_balance_m3", 0.0),
                    "daily_sun_hours": b.get("daily_sun_hours", 0.0),
                    "solar_unshaded_pct": b["solar_unshaded_pct"],
                },
            }
        )
    for r in concept.get("proposed_roads", []):
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [r["polygon_wgs84"]]},
                "properties": {"layer": "proposed_road", "area_m2": r["area_m2"]},
            }
        )
    for pk in concept.get("proposed_parking", []):
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [pk["polygon_wgs84"]]},
                "properties": {"layer": "proposed_parking", "area_m2": pk["area_m2"]},
            }
        )
    for g in concept.get("proposed_green_spaces", []):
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
    *,
    permissibility_result: dict[str, Any] | None = None,
    sensitivity_result: dict[str, Any] | None = None,
    topology_report: dict[str, Any] | None = None,
    benchmark_result: dict[str, Any] | None = None,
    cityjson_validation: dict[str, Any] | None = None,
    compliance_audit: dict[str, Any] | None = None,
    app_mode: str | None = None,
    lod_level: str = "LoD 2",
) -> str:
    """Synthesize all Geoinformatics II modules into a complete, report-ready Slovenian Markdown elaborat."""
    mg = spatial_bundle["master_grid"]
    st = spatial_bundle.get("stats") or {}
    prov = spatial_bundle.get("data_provenance") or {}
    eff_perm = permissibility_result or (mcda_result or {}).get("permissibility_result")
    eff_mode = app_mode or ((model_3d_gen or {}).get("app_mode")) or "compliant"
    mode_lbl = (
        "Način 2 — Vrednotenje smiselnosti OPN (raziskovalni scenarij)"
        if eff_mode == "evaluate_opn"
        else "Način 1 — Načrtovanje v skladu s prostorskimi akti"
    )
    lines = [
        f"# GeoNaselje 3D — Prostorsko-urbanistični elaborat ({mg['municipality_label']})",
        f"*Datum izdelave: {date.today().isoformat()} · Način: {mode_lbl} · Koordinatni sistem: D96/TM (EPSG:3794) · Mreža: {mg['resolution_m']:.0f} m*",
        "",
    ]
    if eff_mode == "evaluate_opn" or (model_3d_gen and model_3d_gen.get("is_hypothetical_mode2")):
        lines.extend([f"> ⚠️ **OPOZORILO:** {HYPOTHETICAL_MODE2_WARNING_SL}", ""])
    opn_prov_rep = (
        (opn_result or {}).get("opn_provenance")
        or (eff_perm or {}).get("opn_provenance")
        or spatial_bundle.get("opn_source_meta")
        or {}
    )
    has_off_opn_rep = bool(
        (opn_result and opn_result.get("is_actual_opn_evaluation"))
        or (eff_perm and eff_perm.get("has_official_opn"))
        or spatial_bundle.get("opn_source_mode") == "official"
    )
    opn_line_rep = (
        f"🟢 **Uradni OPN:** {opn_prov_rep.get('source_name') or 'PIS / GURS NRP'} "
        f"(datum: {opn_prov_rep.get('downloaded_date') or date.today().strftime('%d. %m. %Y')})"
        if has_off_opn_rep
        else "⚪ **Uradni OPN:** MANJKAJOČI PODATKI (uradni OPN ni naložen; proxy se v Načinu 1 ne uporablja kot pravna presoja)"
    )
    _osm_ok_rep = spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
    _rd_val = st.get("dist_roads_mean_m") if st.get("dist_roads_mean_m") is not None else st.get("dist_roads_median_m")
    _sv_val = st.get("dist_services_mean_m") if st.get("dist_services_mean_m") is not None else st.get("dist_services_median_m")
    _road_dist_str = (
        f"{float(_rd_val):.0f} m"
        if (_osm_ok_rep and (st.get("osm_roads", st.get("roads_count", 1)) > 0) and _rd_val is not None)
        else "Ni podatka (OSM nedosegljiv)"
    )
    _svc_dist_str = (
        f"{float(_sv_val):.0f} m"
        if (_osm_ok_rep and (st.get("osm_services", st.get("services_count", 1)) > 0) and _sv_val is not None)
        else "Ni podatka (OSM nedosegljiv)"
    )
    lines.extend(
        [
            "## 1. Območje analize, dejavniki in izvor prostorskih podatkov",
            f"- **Občina / lokacija:** {mg['municipality_label']} ({mg['mode_label_sl']})",
            f"- **Koordinatni sistem in mreža:** D96/TM (`EPSG:3794`), ločljivost `{mg['resolution_m']:.0f} m`",
            f"- **Površina območja:** {st.get('area_ha', 0):.1f} ha",
            f"- **Model reliefa (DMR):** {spatial_bundle.get('dem_source')}",
            f"- **Nadmorska višina:** {st.get('elev_min_m', 0):.0f} – {st.get('elev_max_m', 0):.0f} m n.m. (povp. {st.get('elev_mean_m', 0):.0f} m)",
            f"- **Povprečni naklon:** {st.get('slope_mean_deg', 0):.1f}° · **Povprečna osončenost:** {st.get('solar_mean', 0):.1f}/100",
            f"- **Povprečni NDVI:** {st.get('ndvi_mean', 0):.2f} · **Delež gozda:** {st.get('forest_pct', 0):.1f} % · **Pozidano:** {st.get('builtup_pct', 0):.1f} %",
            f"- **Povp. oddaljenost od cest:** {_road_dist_str} · **Od javnih storitev:** {_svc_dist_str}",
            f"- **Poplavna nevarnost:** {spatial_bundle.get('flood_provenance')} · **Plazljivost:** {spatial_bundle.get('landslide_provenance')}",
            f"- {opn_line_rep}",
        ]
    )
    if prov:
        lines.append("")
        lines.append("### Pregled zanesljivosti slojev (Uradni vs. Približek)")
        for pk, pv in prov.items():
            if isinstance(pv, dict):
                badge = "🟢 Uradni podatek" if pv.get("status") == "official" else "🟡 Približek (odprti vir)"
                lines.append(f"- **{pk.upper()}:** {badge} — {pv.get('source_label', '')}")
    lines.append("")

    if isinstance(eff_perm, dict):
        pm = eff_perm.get("metrics") or {}
        lines.extend(
            [
                "## 2. Presoja dopustnosti gradnje in pravni režimi",
                f"- **Tipologija presoje:** Tip {eff_perm.get('building_typology', 'A')}",
                f"- **ZELENA (Dopustno za gradnjo):** {float(pm.get('zelena_ha', 0.0)):.1f} ha ({float(pm.get('zelena_pct', 0.0)):.1f} %)",
                f"- **RUMENA (Pogojno / potrebna soglasja):** {float(pm.get('rumena_ha', 0.0)):.1f} ha ({float(pm.get('rumena_pct', 0.0)):.1f} %)",
                f"- **RDEČA (Prepoved / nedopustno):** {float(pm.get('rdeca_ha', 0.0)):.1f} ha ({float(pm.get('rdeca_pct', 0.0)):.1f} %)",
                f"- **SIVA (Manjkajoči podatki):** {float(pm.get('siva_ha', 0.0)):.1f} ha ({float(pm.get('siva_pct', 0.0)):.1f} %)",
                "",
            ]
        )
        reg_sum = eff_perm.get("regime_summary") or []
        if reg_sum:
            lines.extend(
                [
                    "### Pregled preverjenih pravnih in prostorskih režimov",
                    "| Pravni / prostorski režim | Pravni status | Površina [ha] | Vir podatkov | Opomba |",
                    "|---|---|---:|---|---|",
                ]
            )
            for r in reg_sum:
                lines.append(
                    f"| {r.get('regime_sl', '—')} | {r.get('legal_status', 'missing_data')} | "
                    f"{float(r.get('area_ha', 0.0)):.1f} | {r.get('source', '—')} | {r.get('note', '—')} |"
                )
            lines.append("")

    if mcda_result:
        s = mcda_result["summary"]
        wpct = mcda_result.get("weights_pct") or {}
        w_str = ", ".join(f"{k}: {v:.0f} %" for k, v in wpct.items())
        lines.extend(
            [
                "## 3. Večkriterijska analiza primernosti (MCDA) in občutljivost",
                f"- **Najprimernejše (Razred 5, ≥80):** {s['class5_ha']:.1f} ha ({s['class5_pct']:.1f} %)",
                f"- **Zelo primerno (Razred 4, 65–80):** {s['class4_ha']:.1f} ha ({s['class4_pct']:.1f} %)",
                f"- **Izključeno (trde omejitve):** {s['excluded_ha']:.1f} ha ({s['excluded_pct']:.1f} %)",
                f"- **Povprečna ocena primernosti:** {s['mean_score']:.1f} / 100",
                *([f"- **Uteži kriterijev:** {w_str}"] if w_str else []),
                "",
            ]
        )
        if mcda_result.get("candidate_sites"):
            lines.append("### Top 5 kandidatnih območij")
            for c in mcda_result["candidate_sites"][:5]:
                loc_h = c.get("location_hint") or ""
                lines.append(
                    f"- **{c['label']}** ({loc_h}): {c['area_ha']:.2f} ha, ocena {c['mean_score']:.1f}/100, "
                    f"naklon {c.get('mean_slope_deg')}°, osončenost {c.get('mean_solar_index')}/100"
                )
            lines.append("")
        if isinstance(sensitivity_result, dict) and sensitivity_result.get("n_scenarios"):
            c5_rng = sensitivity_result.get("class5_area_range_ha") or (0.0, 0.0)
            c5_min = float(c5_rng[0]) if len(c5_rng) >= 1 else 0.0
            c5_max = float(c5_rng[1]) if len(c5_rng) >= 2 else c5_min
            top_c = sensitivity_result.get("most_influential_criterion") or "—"
            if isinstance(top_c, dict):
                top_c = top_c.get("label_sl") or top_c.get("criterion") or "—"
            lines.extend(
                [
                    "### Analiza občutljivosti MCDA (OAT ±20 % + scenariji)",
                    f"- **Število testiranih scenarijev:** {sensitivity_result.get('n_scenarios', 18)}",
                    f"- **Stabilnost zmagovalca (#1):** {float(sensitivity_result.get('top1_stability_pct', 0.0)):.1f} %",
                    f"- **Najbolj vpliven kriterij:** {top_c}",
                    f"- **Razpon površine Razreda 5:** {c5_min:.1f} – {c5_max:.1f} ha",
                    "",
                ]
            )

    if opn_result:
        m = opn_result["metrics"]
        causes = [c for c in (opn_result.get("conflict_causes") or []) if c.get("area_ha", 0) > 0]
        causes_str = ", ".join(f"{c['vzrok']} ({c['area_ha']:.1f} ha)" for c in causes[:4]) or "ni izrazitih konfliktov"
        lines.extend(
            [
                "## 4. Primerjava z občinskim prostorskim načrtom (OPN)",
                f"- **Vir OPN:** {opn_result['opn_source_label']}",
                f"- **Skladno (OPN + Model):** {m['concordant_ha']:.1f} ha (potrjenost OPN: {m['opn_validated_pct']:.1f} %)",
                f"- **Neizkoriščen potencial:** {m['potential_ha']:.1f} ha",
                f"- **Konflikt / odstopanje:** {m['conflict_ha']:.1f} ha (vzroki: {causes_str})",
                f"- **Indeks prekrivanja (IoU / Jaccard):** {m['jaccard_iou_pct']:.1f} %",
                "",
            ]
        )

    if model_3d_gen and model_3d_eval:
        lines.extend(
            [
                f"## 5. 3D zasnova stanovanjskega naselja ({model_3d_gen['site_label']}, {model_3d_gen['site_area_ha']:.2f} ha, {lod_level})",
                f"- **Sezona senčenja:** {SEASON_SPECS.get(model_3d_eval['season'], {}).get('label_sl', model_3d_eval['season'])}",
                "",
                "| Zasnova | Stanovanja (cilj) | Parkirišča [PM] | FZ | FI | FZP [%] | Izkop [m³] | Nasip [m³] | Bilanca [m³] | Sonce [h/dan] | Ocena |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ck in ("A", "B", "C"):
            if ck not in model_3d_eval.get("evaluations", {}):
                continue
            ev = model_3d_eval["evaluations"][ck]
            lines.append(
                f"| {ev['name_sl']} | {ev['n_units']} ({ev['target_units']}) | {ev['total_parking_spaces']} | "
                f"{ev['fz']:.3f} | {ev['fi']:.2f} | {ev['fzp_pct']:.1f} | {ev['cut_m3']:.0f} | "
                f"{ev['fill_m3']:.0f} | {ev['net_balance_m3']:+.0f} | {ev['daily_sun_hours']:.1f} h | **{ev['composite_score']:.1f}** |"
            )
        lines.extend(["", f"**Priporočilo:** {model_3d_eval['recommended_reason_sl']}", ""])

        if topology_report:
            lines.extend(
                [
                    "### Topološka kontrola 3D zasnove (5 pravil)",
                    f"- **Skupna skladnost:** {topology_report['valid_count']} / {topology_report['total_buildings']} stavb ({topology_report['pass_rate_pct']:.1f} %)",
                ]
            )
            for rk, rinfo in (topology_report.get("rule_summary") or {}).items():
                st_txt = "✅ Skladno" if rinfo["passed"] else f"❌ {rinfo['fail_count']} napak"
                lines.append(f"- **{rinfo['label_sl']}:** {st_txt}")
            lines.append("")

    if benchmark_result and benchmark_result.get("records"):
        lines.extend(
            [
                "## 6. Dokaz dodane vrednosti 3D-modeliranja (2D MCDA vs. 3D rang Top 5)",
                benchmark_result.get("benchmark_summary_sl", ""),
                "",
                "| Lokacija | 2D rang | 3D rang | Premik | 2D ocena | 3D ocena | Stanovanja | Sonce [h/dan] | Izkop [m³] | Nasip [m³] |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for rec in benchmark_result["records"]:
            sh = rec["rank_shift"]
            sh_s = f"+{sh}" if sh > 0 else str(sh)
            lines.append(
                f"| #{rec['rank_2d']} ({rec['location_hint']}) | {rec['rank_2d']} | {rec['rank_3d']} | {sh_s} | "
                f"{rec['mcda_score_2d']:.1f} | {rec['score_3d']:.1f} | {rec['achieved_units']}/{rec['target_units']} | "
                f"{rec['daily_sun_hours']:.1f} | {rec['cut_m3']:.0f} | {rec['fill_m3']:.0f} |"
            )
        lines.append("")

    if cityjson_validation:
        st_cj = "✅ Veljaven" if cityjson_validation.get("is_valid") else "⚠️ Opozorila"
        lines.extend(
            [
                "## 7. Standard interoperabilnosti — CityJSON v2.0",
                f"- **Status validacije:** {st_cj}",
                f"- **Koordinatni sistem:** `EPSG:3794 (D96/TM)` (`transform.scale = [0.001, 0.001, 0.001]`)",
                f"- **Raven podrobnosti (LoD):** {cityjson_validation.get('lod', lod_level)}",
                f"- **Objekti:** {cityjson_validation.get('n_city_objects', 0)} ({cityjson_validation.get('n_buildings', 0)} stavb)",
                f"- **Kvantizirana oglišča:** {cityjson_validation.get('n_vertices', 0)}",
                f"- **Semantične ploskve (`GroundSurface`, `WallSurface`, `RoofSurface`):** {cityjson_validation.get('n_semantic_surfaces', 0)}",
                "- **Interoperabilnost:** neposredna podpora v [ninja.cityjson.org](https://ninja.cityjson.org/) in QGIS (CityJSON Loader).",
                "",
            ]
        )

    if compliance_audit and compliance_audit.get("rows"):
        lines.extend(
            [
                "## 8. Preveritev skladnosti 3D zasnove s prostorskimi pogoji (PIP)",
                f"- **Skupna presoja:** {compliance_audit.get('overall_status', '—')} "
                f"(Izpolnjeno: {compliance_audit.get('pass_count', 0)}, Pogojno: {compliance_audit.get('conditional_count', 0)}, "
                f"Neizpolnjeno: {compliance_audit.get('fail_count', 0)}, Ni bilo mogoče preveriti: {compliance_audit.get('unverified_count', 0)})",
                "",
                "| Preverjeni pogoj | Predpisana vrednost | Modelirana vrednost | Rezultat preverjanja | Pravni vir | Morebitno odstopanje |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in compliance_audit["rows"]:
            lines.append(
                f"| {row['Preverjeni pogoj']} | {row['Predpisana vrednost']} | {row['Modelirana vrednost']} | "
                f"{row['Rezultat preverjanja']} | {row['Pravni vir']} | {row['Morebitno odstopanje']} |"
            )
        lines.extend(["", f"*{compliance_audit.get('disclaimer_sl', COMPLIANCE_DISCLAIMER_SL)}*", ""])

    return "\n".join(lines)


def build_elaborat_html(md_text: str, title: str = "GeoNaselje 3D — Elaborat") -> bytes:
    """Convert the Markdown elaborat into a clean, print-ready standalone HTML document (Ctrl+P -> PDF)."""
    import html as _html
    import re as _re

    def _fmt_inline(s: str) -> str:
        esc = _html.escape(s)
        esc = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
        esc = _re.sub(r"\*(.+?)\*", r"<em>\1</em>", esc)
        esc = _re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
        esc = _re.sub(r"\[(.+?)\]\((https?://[^\)]+)\)", r'<a href="\2" target="_blank">\1</a>', esc)
        return esc

    body_parts: list[str] = []
    in_ul = False
    in_table = False
    table_header_done = False

    def _close_blocks() -> None:
        nonlocal in_ul, in_table, table_header_done
        if in_ul:
            body_parts.append("</ul>")
            in_ul = False
        if in_table:
            body_parts.append("</tbody></table>")
            in_table = False
            table_header_done = False

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line:
            _close_blocks()
            continue
        if line.startswith("|") and line.endswith("|"):
            if in_ul:
                body_parts.append("</ul>")
                in_ul = False
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if not in_table:
                body_parts.append("<table><thead><tr>" + "".join(f"<th>{_fmt_inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
                table_header_done = True
            else:
                body_parts.append("<tr>" + "".join(f"<td>{_fmt_inline(c)}</td>" for c in cells) + "</tr>")
            continue

        _close_blocks()
        if line.startswith("### "):
            body_parts.append(f"<h3>{_fmt_inline(line[4:])}</h3>")
        elif line.startswith("## "):
            body_parts.append(f"<h2>{_fmt_inline(line[3:])}</h2>")
        elif line.startswith("# "):
            body_parts.append(f"<h1>{_fmt_inline(line[2:])}</h1>")
        elif line.startswith("> "):
            body_parts.append(f"<blockquote>{_fmt_inline(line[2:])}</blockquote>")
        elif line.startswith("- "):
            if not in_ul:
                body_parts.append("<ul>")
                in_ul = True
            body_parts.append(f"<li>{_fmt_inline(line[2:])}</li>")
        else:
            body_parts.append(f"<p>{_fmt_inline(line)}</p>")

    _close_blocks()
    safe_title = _html.escape(title)
    doc = f"""<!DOCTYPE html>
<html lang="sl">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0F172A; max-width: 960px; margin: 24px auto; padding: 0 24px 40px 24px; line-height: 1.55; font-size: 13.5px; }}
  h1 {{ color: #0F766E; border-bottom: 2px solid #0F766E; padding-bottom: 6px; font-size: 22px; }}
  h2 {{ color: #0F172A; margin-top: 24px; border-bottom: 1px solid #CBD5E1; padding-bottom: 4px; font-size: 16.5px; page-break-after: avoid; }}
  h3 {{ color: #334155; margin-top: 16px; font-size: 14px; page-break-after: avoid; }}
  blockquote {{ border-left: 4px solid #D97706; background: #FFFBEB; padding: 8px 14px; margin: 12px 0; color: #92400E; border-radius: 4px; }}
  code {{ background: #F1F5F9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 16px 0; font-size: 12px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 6px 8px; text-align: left; }}
  th {{ background: #F0FDFA; color: #0F766E; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  ul {{ margin: 6px 0 12px 0; padding-left: 22px; }}
  li {{ margin-bottom: 4px; }}
  @media print {{ body {{ margin: 0; max-width: 100%; font-size: 11.5px; }} table {{ page-break-inside: auto; }} tr {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
{"".join(body_parts)}
</body>
</html>"""
    return doc.encode("utf-8")


# ---------------------------------------------------------------------------
# 9. 3D Multi-Site Benchmark Across Top-5 MCDA Locations (2D MCDA vs. 3D Reality)
# ---------------------------------------------------------------------------
def benchmark_top5_sites_in_3d(
    candidates: list[dict[str, Any]],
    spatial_bundle: dict[str, Any],
    concept_key: str = "A",
    params: SettlementDesignParams | dict[str, Any] | None = None,
    *,
    season: str = "winter",
    mcda_result: dict[str, Any] | None = None,
    app_mode: str | None = None,
    opn_gdf: Any = None,
) -> dict[str, Any]:
    """Run the EXACT same concept & SettlementDesignParams across up to Top-5 MCDA sites and compare 2D vs. 3D ranks.

    - Mode 1 (``compliant``): benchmarks ONLY ZELENA admissible sites with active per-site EUP/OPN PIP enforced.
    - Mode 2 (``evaluate_opn``): runs hypothetical multi-site 3D comparison with mandatory research-scenario disclaimer.
    """
    p_base = coerce_design_params(params)
    p_base.is_custom_polygon = False
    eff_mode = (
        ("evaluate_opn" if str(app_mode) == "evaluate_opn" else "compliant")
        if app_mode is not None
        else p_base.app_mode
    )
    p_base.app_mode = eff_mode
    p_base.enforce_pip_limits = eff_mode == "compliant"
    is_hyp_m2 = eff_mode == "evaluate_opn"
    ckey = concept_key if concept_key in CONCEPT_SPECS else "A"
    sites = list(candidates or [])[:5]

    resolve_pip_fn = None
    if eff_mode == "compliant":
        try:
            from opn_primerjava import resolve_site_pip_rule as resolve_pip_fn
        except Exception:
            resolve_pip_fn = None

    raw_records: list[dict[str, Any]] = []
    for idx, site in enumerate(sites, start=1):
        rank_2d = int(site.get("rank", idx))
        site_pip = p_base.pip_rule
        if eff_mode == "compliant" and resolve_pip_fn is not None and site.get("polygon_d96") is not None:
            try:
                site_pip = resolve_pip_fn(site["polygon_d96"], spatial_bundle, opn_gdf=opn_gdf)
            except Exception:
                pass
        p_site = coerce_design_params(p_base.to_dict())
        p_site.app_mode = eff_mode
        p_site.pip_rule = site_pip
        p_site.enforce_pip_limits = eff_mode == "compliant"

        gen_s = generate_settlement_concepts(
            site,
            spatial_bundle,
            params=p_site,
            mcda_result=mcda_result,
            only_concepts=(ckey,),
            app_mode=eff_mode,
            pip_rule=site_pip,
        )
        eval_s = evaluate_settlement_concepts(gen_s, spatial_bundle, season=season, hour=12.0)
        concept_s = gen_s["concepts"][ckey]
        ev_s = eval_s["evaluations"][ckey]
        is_perm_site = bool(concept_s.get("is_permissible", True))
        topo_s = run_topological_validation(
            concept_s,
            site,
            spatial_bundle,
            p_site,
            existing_buildings=gen_s.get("existing_buildings"),
        )

        achieved_u = int(ev_s["achieved_units"])
        target_u = int(ev_s["target_units"])
        fulfill_pct = min(100.0, (achieved_u / max(1, target_u)) * 100.0) if is_perm_site else 0.0
        unsh_pct = float(ev_s["daily_unshaded_pct"])
        sun_h = float(ev_s["daily_sun_hours"])
        cut_m3 = float(ev_s["cut_m3"])
        fill_m3 = float(ev_s["fill_m3"])
        net_m3 = float(ev_s["net_balance_m3"])
        ew_per_unit = (cut_m3 + fill_m3) / max(1, achieved_u)
        fzp_pct = float(ev_s["fzp_pct"])
        topo_pct = float(topo_s["pass_rate_pct"]) if is_perm_site else 0.0

        # Transparent 3D composite score (0–100):
        # 25% Target Unit Fulfillment + 25% Hourly Solar + 25% Low Earthwork/unit + 15% FZP + 10% Topology
        if not is_perm_site or achieved_u == 0:
            score_3d = 0.0
        else:
            earthwork_score = float(np.clip(100.0 - ew_per_unit * 0.45, 0.0, 100.0))
            fzp_score = float(np.clip((fzp_pct / 75.0) * 100.0, 0.0, 100.0))
            score_3d = round(
                0.25 * fulfill_pct
                + 0.25 * unsh_pct
                + 0.25 * earthwork_score
                + 0.15 * fzp_score
                + 0.10 * topo_pct,
                1,
            )

        raw_records.append(
            {
                "site_info": site,
                "label": str(site.get("label") or f"Kandidatno območje #{rank_2d}"),
                "location_hint": str(site.get("location_hint") or "—"),
                "is_permissible": is_perm_site,
                "pip_pnrp": str((site_pip or {}).get("pnrp_code") or "—"),
                "rank_2d": rank_2d,
                "mcda_score_2d": round(float(site.get("mean_score", 0.0)), 1),
                "site_slope_2d_deg": round(float(site.get("mean_slope_deg", ev_s["mean_building_slope_deg"])), 1),
                "site_area_ha": round(float(gen_s["site_area_ha"]), 2),
                "achieved_units": achieved_u,
                "target_units": target_u,
                "target_fulfillment_pct": round(fulfill_pct, 1),
                "limiting_factor": str(ev_s.get("limiting_factor", "")),
                "daily_sun_hours": round(sun_h, 2),
                "daily_unshaded_pct": round(unsh_pct, 1),
                "cut_m3": round(cut_m3, 1),
                "fill_m3": round(fill_m3, 1),
                "net_balance_m3": round(net_m3, 1),
                "earthwork_per_unit_m3": round(ew_per_unit, 1),
                "fzp_pct": round(fzp_pct, 1),
                "total_parking_spaces": int(ev_s["total_parking_spaces"]),
                "topo_pass_rate_pct": round(topo_pct, 1),
                "score_3d": score_3d,
            }
        )

    # Sort by score_3d descending to assign rank_3d (1..N)
    sorted_by_3d = sorted(raw_records, key=lambda r: (r["is_permissible"], r["score_3d"], r["mcda_score_2d"]), reverse=True)
    for r3, rec in enumerate(sorted_by_3d, start=1):
        rec["rank_3d"] = r3
        rec["rank_shift"] = int(rec["rank_2d"] - r3)

    # Keep table ordered by 3D rank for clarity
    table_rows: list[dict[str, Any]] = []
    for rec in sorted_by_3d:
        sh = rec["rank_shift"]
        shift_str = f"▲ +{sh}" if sh > 0 else (f"▼ {sh}" if sh < 0 else "＝ 0")
        table_rows.append(
            {
                "Lokacija": f"#{rec['rank_2d']}",
                "Lega": rec["location_hint"],
                "Status PIP": "🟢 Dopustno" if (rec["is_permissible"] and not is_hyp_m2) else ("🟡 Hipotetično (Način 2)" if is_hyp_m2 else "🔴 Nedopustno"),
                "2D MCDA rang": rec["rank_2d"],
                "3D rang": rec["rank_3d"],
                "Premik": shift_str,
                "2D ocena": rec["mcda_score_2d"],
                "3D ocena": rec["score_3d"],
                "Stanovanja (dos./cilj)": f"{rec['achieved_units']} / {rec['target_units']}",
                "Sonce [h/dan]": f"{rec['daily_sun_hours']:.1f} h ({rec['daily_unshaded_pct']:.0f} %)",
                "Izkop [m³]": int(round(rec["cut_m3"])),
                "Nasip [m³]": int(round(rec["fill_m3"])),
                "FZP [%]": rec["fzp_pct"],
                "Topologija [%]": rec["topo_pass_rate_pct"],
            }
        )

    # Build automatic Slovenian analytical verdict
    winner_3d = sorted_by_3d[0] if sorted_by_3d else None
    site_2d_1 = next((r for r in raw_records if r["rank_2d"] == 1), raw_records[0] if raw_records else None)
    rank_changed = bool(winner_3d and site_2d_1 and winner_3d["rank_2d"] != site_2d_1["rank_2d"])

    if winner_3d is None or site_2d_1 is None:
        summary_sl = (
            "Na izbranem območju v Načinu 1 ni dopustnih (ZELENIH) kandidatnih lokacij za 3D primerjavo."
            if eff_mode == "compliant"
            else "Ni najdenih kandidatnih območij za 3D primerjavo."
        )
    elif not rank_changed:
        summary_sl = (
            f"**2D zmagovalec (#1, {site_2d_1['location_hint']}) je potrdil 1. mesto tudi po 3D postavitvi naselja** "
            f"(2D ocena **{site_2d_1['mcda_score_2d']:.1f}** → 3D ocena **{site_2d_1['score_3d']:.1f}/100**): "
            f"dosega **{site_2d_1['achieved_units']}/{site_2d_1['target_units']}** stanovanj, "
            f"**{site_2d_1['daily_sun_hours']:.1f} h/dan** sonca (**{site_2d_1['daily_unshaded_pct']:.0f} %** nezasenčenosti), "
            f"**{site_2d_1['earthwork_per_unit_m3']:.1f} m³/stan.** zemeljskih del in **{site_2d_1['fzp_pct']:.1f} %** zelenih površin (FZP)."
        )
    else:
        reasons: list[str] = []
        if site_2d_1["earthwork_per_unit_m3"] > winner_3d["earthwork_per_unit_m3"] + 5.0:
            reasons.append(
                f"večjih zemeljskih del ({site_2d_1['earthwork_per_unit_m3']:.1f} vs. {winner_3d['earthwork_per_unit_m3']:.1f} m³/stan.)"
            )
        if site_2d_1["daily_unshaded_pct"] < winner_3d["daily_unshaded_pct"] - 3.0:
            reasons.append(
                f"močnejšega medsebojnega/reliefnega senčenja ({site_2d_1['daily_unshaded_pct']:.0f} % vs. {winner_3d['daily_unshaded_pct']:.0f} % nezasenčenosti)"
            )
        if site_2d_1["achieved_units"] < winner_3d["achieved_units"]:
            reasons.append(
                f"manjše dosežene kapacitete ({site_2d_1['achieved_units']}/{site_2d_1['target_units']} vs. {winner_3d['achieved_units']}/{winner_3d['target_units']} stanovanj)"
            )
        if site_2d_1["topo_pass_rate_pct"] < winner_3d["topo_pass_rate_pct"] - 1.0:
            reasons.append(
                f"nižje topološke skladnosti ({site_2d_1['topo_pass_rate_pct']:.0f} % vs. {winner_3d['topo_pass_rate_pct']:.0f} %)"
            )
        reason_join = ", ".join(reasons) if reasons else "boljšega skupnega ravnovesja med osončenostjo, reliefom in zelenimi površinami"
        summary_sl = (
            f"**Preobrat po 3D postavitvi!** Lokacija **#1** po 2D MCDA ({site_2d_1['location_hint']}, 2D ocena {site_2d_1['mcda_score_2d']:.1f}) "
            f"je v 3D realnosti zdrsnila na **#{site_2d_1['rank_3d']} mesto** (3D ocena **{site_2d_1['score_3d']:.1f}**), "
            f"prehitela pa jo je lokacija **#{winner_3d['rank_2d']}** ({winner_3d['location_hint']}, 3D ocena **{winner_3d['score_3d']:.1f}/100**, "
            f"premik **+{winner_3d['rank_shift']}**) zaradi {reason_join}."
        )

    return {
        "app_mode": eff_mode,
        "is_hypothetical_mode2": is_hyp_m2,
        "mode2_warning_sl": HYPOTHETICAL_MODE2_WARNING_SL if is_hyp_m2 else "",
        "concept_key": ckey,
        "season": season,
        "records": sorted_by_3d,
        "comparison_df": pd.DataFrame(table_rows),
        "winner_3d": winner_3d,
        "winner_2d": site_2d_1,
        "rank_changed": rank_changed,
        "benchmark_summary_sl": summary_sl,
    }


def build_benchmark_rank_chart(bench_res: dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing 2D MCDA score vs. 3D post-placement score across Top-5 candidate sites."""
    recs = sorted(bench_res.get("records") or [], key=lambda r: r["rank_2d"])
    labels = [f"#{r['rank_2d']} (3D: #{r['rank_3d']})" for r in recs]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="2D MCDA ocena (0–100)",
            x=labels,
            y=[r["mcda_score_2d"] for r in recs],
            marker_color="#94A3B8",
            text=[f"{r['mcda_score_2d']:.1f}" for r in recs],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="3D ocena po postavitvi (0–100)",
            x=labels,
            y=[r["score_3d"] for r in recs],
            marker_color="#0F766E",
            text=[f"{r['score_3d']:.1f}" for r in recs],
            textposition="auto",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(text="2D MCDA ocena vs. 3D ocena zasnove (Top 5 lokacij)", font=dict(size=13, color="#0F172A")),
        height=310,
        margin=dict(l=12, r=12, t=42, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        yaxis=dict(range=[0, 108], title="Ocena (0–100)", gridcolor="#E2E8F0"),
        legend=dict(orientation="h", y=1.10, x=0.0),
    )
    return fig


def build_benchmark_earthwork_solar_chart(bench_res: dict[str, Any]) -> go.Figure:
    """Dual-axis chart showing Cut & Fill volumes [m³] and Hourly Solar Unshaded [%] across Top-5 sites."""
    recs = sorted(bench_res.get("records") or [], key=lambda r: r["rank_2d"])
    labels = [f"#{r['rank_2d']}" for r in recs]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Izkop [m³]",
            x=labels,
            y=[r["cut_m3"] for r in recs],
            marker_color="#EF4444",
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Nasip [m³]",
            x=labels,
            y=[r["fill_m3"] for r in recs],
            marker_color="#3B82F6",
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Nezasenčenost [%]",
            x=labels,
            y=[r["daily_unshaded_pct"] for r in recs],
            mode="lines+markers",
            line=dict(color="#D97706", width=2.5),
            marker=dict(size=8),
            yaxis="y2",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(text="Zemeljska dela (Izkop / Nasip) in osončenost po lokacijah", font=dict(size=13, color="#0F172A")),
        height=310,
        margin=dict(l=12, r=28, t=42, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        yaxis=dict(title="Volumen [m³]", gridcolor="#E2E8F0"),
        yaxis2=dict(title="Nezasenčenost [%]", overlaying="y", side="right", range=[0, 108], showgrid=False),
        legend=dict(orientation="h", y=1.10, x=0.0),
    )
    return fig


# ---------------------------------------------------------------------------
# 10. Validated CityJSON v2.0 Exporter (EPSG:3794 D96/TM) & Structural Validator
# ---------------------------------------------------------------------------
def validate_cityjson_dict(cj_dict: dict[str, Any]) -> dict[str, Any]:
    """Structurally validate a CityJSON v2.0 dictionary and return counts + exact error list."""
    errors: list[str] = []
    if cj_dict.get("type") != "CityJSON":
        errors.append("Manjkajoč ali napačen 'type' (mora biti 'CityJSON').")
    if cj_dict.get("version") != "2.0":
        errors.append(f"Nepodprta verzija CityJSON: {cj_dict.get('version')!r} (zahtevano '2.0').")

    tr = cj_dict.get("transform")
    if not isinstance(tr, dict) or len(tr.get("scale", [])) != 3 or len(tr.get("translate", [])) != 3:
        errors.append("Neveljaven 'transform' (zahtevana sta 3-elementna 'scale' in 'translate').")

    meta = cj_dict.get("metadata") or {}
    ref_sys = str(meta.get("referenceSystem", ""))
    if "3794" not in ref_sys:
        errors.append(f"Manjkajoč EPSG:3794 v metadata.referenceSystem ({ref_sys!r}).")
    ext = meta.get("geographicalExtent")
    if not isinstance(ext, list) or len(ext) != 6:
        errors.append("metadata.geographicalExtent mora vsebovati natanko 6 števil [minx, miny, minz, maxx, maxy, maxz].")

    verts = cj_dict.get("vertices")
    if not isinstance(verts, list) or len(verts) == 0:
        errors.append("Seznam 'vertices' je prazen.")
        n_verts = 0
    else:
        n_verts = len(verts)
        for vi, v in enumerate(verts[:50]):
            if not (isinstance(v, list) and len(v) == 3 and all(isinstance(c, int) for c in v)):
                errors.append(f"Oglišče #{vi} ni 3-elementni celoštevilski vektor [ix, iy, iz].")
                break

    city_objs = cj_dict.get("CityObjects")
    if not isinstance(city_objs, dict) or len(city_objs) == 0:
        errors.append("'CityObjects' je prazen.")
        city_objs = {}

    n_buildings = 0
    n_sem_surfaces = 0
    lods_seen: set[str] = set()

    def _check_ring(ring: Any, ctx: str) -> None:
        if not isinstance(ring, list) or len(ring) < 3:
            errors.append(f"{ctx}: obroč ima manj kot 3 oglišča.")
            return
        for idx in ring:
            if not isinstance(idx, int) or idx < 0 or idx >= n_verts:
                errors.append(f"{ctx}: indeks oglišča {idx} je izven meja [0, {n_verts - 1}].")
                return

    for oid, obj in city_objs.items():
        if obj.get("type") == "Building":
            n_buildings += 1
        for gi, geom in enumerate(obj.get("geometry") or []):
            gtype = geom.get("type")
            lods_seen.add(str(geom.get("lod", "")))
            bounds = geom.get("boundaries") or []
            sem = geom.get("semantics") or {}
            sem_vals = sem.get("values")

            if gtype == "MultiSurface":
                for fi, face in enumerate(bounds):
                    if not isinstance(face, list) or not face:
                        errors.append(f"{oid}.geometry[{gi}].face[{fi}] je prazen.")
                    else:
                        _check_ring(face[0], f"{oid}.MultiSurface[{fi}]")
                if sem_vals is not None:
                    if not isinstance(sem_vals, list) or len(sem_vals) != len(bounds):
                        errors.append(f"{oid}: semantics.values dolžina ({len(sem_vals) if isinstance(sem_vals, list) else -1}) != število ploskev ({len(bounds)}).")
                    else:
                        n_sem_surfaces += len(sem_vals)

            elif gtype == "Solid":
                if not isinstance(bounds, list) or not bounds:
                    errors.append(f"{oid}.geometry[{gi}] Solid ima prazne lupine.")
                for si, shell in enumerate(bounds):
                    for fi, face in enumerate(shell):
                        if not isinstance(face, list) or not face:
                            errors.append(f"{oid}.Solid[{si}].face[{fi}] je prazen.")
                        else:
                            _check_ring(face[0], f"{oid}.Solid[{si}][{fi}]")
                    if sem_vals is not None:
                        if not isinstance(sem_vals, list) or si >= len(sem_vals) or len(sem_vals[si]) != len(shell):
                            errors.append(f"{oid}: Solid semantics.values[{si}] se ne ujema s številom ploskev ({len(shell)}).")
                        else:
                            n_sem_surfaces += len(sem_vals[si])
            else:
                errors.append(f"{oid}: nepodprt tip geometrije {gtype!r}.")

    return {
        "n_buildings": n_buildings,
        "n_city_objects": len(city_objs),
        "n_vertices": n_verts,
        "n_semantic_surfaces": n_sem_surfaces,
        "lod": ", ".join(sorted(lods_seen)) if lods_seen else "—",
        "is_valid": len(errors) == 0,
        "errors": errors,
    }


def export_settlement_to_cityjson(
    concept: dict[str, Any],
    site_info: dict[str, Any] | None,
    spatial_bundle: dict[str, Any],
    *,
    lod_level: str = "LoD 2",
    include_roads: bool = True,
    include_green: bool = True,
    topology_report: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    """Export a settlement concept to a strictly valid CityJSON v2.0 file in EPSG:3794 (D96/TM).

    Returns ``(cityjson_dict, json_bytes, validation_report)``.
    """
    mg = spatial_bundle["master_grid"]
    elev_arr = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)
    interp_dem, fallback_z = _build_dem_interpolator(elev_arr, mg)
    bldgs = concept.get("proposed_buildings") or []

    # 1. Collect all 3D float faces first so we can compute exact bounding box & millimeter quantization origin
    raw_objects: list[dict[str, Any]] = []
    all_pts: list[tuple[float, float, float]] = []

    def _register_faces(faces: list[list[tuple[float, float, float]]]) -> None:
        for f in faces:
            for pt in f:
                all_pts.append((float(pt[0]), float(pt[1]), float(pt[2])))

    lod_digit = "0" if lod_level == "LoD 0" else ("1" if lod_level == "LoD 1" else "2")

    for b in bldgs:
        rec = get_building_semantic_record(b, topology_report=topology_report, lod_level=lod_level)
        z0 = float(b.get("z_pad_m", b.get("base_elev_m", 0.0)))
        eave_h = float(b.get("eave_height_m", b["height_m"]))
        poly_ccw = shapely_orient(b["poly_d96"], sign=1.0)
        coords_2d = [(float(x), float(y)) for x, y in list(poly_ccw.exterior.coords)[:-1]]

        attrs = {
            "concept": str(concept.get("key", "A")),
            "typology": rec["typology_sl"],
            "roofType": rec["roof_type"],
            "roofTypeLabel": rec["roof_type_sl"],
            "floors": int(rec["floors"]),
            "eaveHeight_m": float(rec["eave_height_m"]),
            "ridgeHeight_m": float(rec["ridge_height_m"]),
            "baseElevation_m": float(rec["z_pad_m"]),
            "footprintArea_m2": float(rec["footprint_m2"]),
            "btp_m2": float(rec["btp_m2"]),
            "volume_m3": float(rec["volume_m3"]),
            "housingUnits": int(rec["units"]),
            "parkingSpaces": int(rec["parking_spaces"]),
            "dailySunHours": float(rec["daily_sun_hours"]),
            "dailyUnshaded_pct": float(rec["daily_unshaded_pct"]),
            "cutVolume_m3": float(rec["cut_m3"]),
            "fillVolume_m3": float(rec["fill_m3"]),
            "earthworkBalance_m3": float(rec["net_balance_m3"]),
            "topologyValid": bool(rec["topology_valid"]),
        }

        if lod_digit == "0":
            g_face = [(x, y, z0) for x, y in coords_2d]
            _register_faces([g_face])
            raw_objects.append(
                {
                    "id": rec["id"],
                    "type": "Building",
                    "attributes": attrs,
                    "geom_type": "MultiSurface",
                    "lod": "0",
                    "faces": [g_face],
                    "sem_surfaces": [{"type": "GroundSurface"}],
                    "sem_values": [0],
                }
            )
        elif lod_digit == "1":
            z1 = z0 + eave_h
            faces_l1: list[list[tuple[float, float, float]]] = []
            sem_vals_l1: list[int] = []
            # GroundSurface (CW from above -> outward -Z)
            faces_l1.append([(x, y, z0) for x, y in reversed(coords_2d)])
            sem_vals_l1.append(0)
            # WallSurface (CCW outward)
            n = len(coords_2d)
            for k in range(n):
                a = coords_2d[k]
                c2 = coords_2d[(k + 1) % n]
                faces_l1.append([(a[0], a[1], z0), (c2[0], c2[1], z0), (c2[0], c2[1], z1), (a[0], a[1], z1)])
                sem_vals_l1.append(1)
            # RoofSurface (CCW from above -> outward +Z)
            faces_l1.append([(x, y, z1) for x, y in coords_2d])
            sem_vals_l1.append(2)
            _register_faces(faces_l1)
            raw_objects.append(
                {
                    "id": rec["id"],
                    "type": "Building",
                    "attributes": attrs,
                    "geom_type": "Solid",
                    "lod": "1",
                    "faces": faces_l1,
                    "sem_surfaces": [
                        {"type": "GroundSurface"},
                        {"type": "WallSurface"},
                        {"type": "RoofSurface"},
                    ],
                    "sem_values": sem_vals_l1,
                }
            )
        else:
            surf = b.get("lod2_surfaces") or build_lod2_building_geometry(b)
            g_fs = surf.get("GroundSurface") or []
            w_fs = surf.get("WallSurface") or []
            r_fs = surf.get("RoofSurface") or []
            faces_l2 = list(g_fs) + list(w_fs) + list(r_fs)
            sem_vals_l2 = [0] * len(g_fs) + [1] * len(w_fs) + [2] * len(r_fs)
            _register_faces(faces_l2)
            raw_objects.append(
                {
                    "id": rec["id"],
                    "type": "Building",
                    "attributes": attrs,
                    "geom_type": "Solid",
                    "lod": "2",
                    "faces": faces_l2,
                    "sem_surfaces": [
                        {"type": "GroundSurface"},
                        {"type": "WallSurface"},
                        {"type": "RoofSurface"},
                    ],
                    "sem_values": sem_vals_l2,
                }
            )

    def _poly_surface_at_dem(poly_d96: Polygon, z_offset: float = 0.05) -> list[tuple[float, float, float]]:
        p_ccw = shapely_orient(poly_d96, sign=1.0)
        pts2 = [(float(x), float(y)) for x, y in list(p_ccw.exterior.coords)[:-1]]
        xs_a = np.array([p[0] for p in pts2], dtype=np.float64)
        ys_a = np.array([p[1] for p in pts2], dtype=np.float64)
        zs_a = _sample_dem_points(interp_dem, xs_a, ys_a, fallback_z) + z_offset
        return [(pts2[k][0], pts2[k][1], float(zs_a[k])) for k in range(len(pts2))]

    if include_roads:
        for r_idx, r in enumerate(concept.get("proposed_roads") or [], start=1):
            rp = r.get("poly_d96")
            if rp is None or rp.is_empty:
                continue
            r_face = _poly_surface_at_dem(rp, z_offset=0.05)
            if len(r_face) >= 3:
                _register_faces([r_face])
                raw_objects.append(
                    {
                        "id": f"GN-{concept.get('key', 'A')}-ROAD-{r_idx:02d}",
                        "type": "Road",
                        "attributes": {"function": "internal_access_road", "area_m2": float(r.get("area_m2", rp.area))},
                        "geom_type": "MultiSurface",
                        "lod": "0",
                        "faces": [r_face],
                        "sem_surfaces": [{"type": "TrafficArea"}],
                        "sem_values": [0],
                    }
                )

    if include_green:
        for g_idx, g in enumerate(concept.get("proposed_green_spaces") or [], start=1):
            gp = g.get("poly_d96")
            if gp is None or gp.is_empty:
                continue
            g_face = _poly_surface_at_dem(gp, z_offset=0.02)
            if len(g_face) >= 3:
                _register_faces([g_face])
                raw_objects.append(
                    {
                        "id": f"GN-{concept.get('key', 'A')}-GREEN-{g_idx:02d}",
                        "type": "PlantCover",
                        "attributes": {"function": "public_green_space", "area_m2": float(g.get("area_m2", gp.area))},
                        "geom_type": "MultiSurface",
                        "lod": "0",
                        "faces": [g_face],
                        "sem_surfaces": [],
                        "sem_values": None,
                    }
                )

    # 2. Compute geographicalExtent & deduplicated millimeter-quantized integer vertices
    if all_pts:
        arr_pts = np.asarray(all_pts, dtype=np.float64)
        min_x, min_y, min_z = [round(float(v), 3) for v in np.min(arr_pts, axis=0)]
        max_x, max_y, max_z = [round(float(v), 3) for v in np.max(arr_pts, axis=0)]
    else:
        min_x, min_y, min_z = float(mg["center_e"]), float(mg["center_n"]), 0.0
        max_x, max_y, max_z = min_x + 1.0, min_y + 1.0, 1.0

    scale = [0.001, 0.001, 0.001]
    translate = [min_x, min_y, min_z]

    vert_map: dict[tuple[int, int, int], int] = {}
    vertices: list[list[int]] = []

    def _quantize_idx(pt: tuple[float, float, float]) -> int:
        key = (
            int(round((float(pt[0]) - min_x) / 0.001)),
            int(round((float(pt[1]) - min_y) / 0.001)),
            int(round((float(pt[2]) - min_z) / 0.001)),
        )
        idx = vert_map.get(key)
        if idx is None:
            idx = len(vertices)
            vert_map[key] = idx
            vertices.append([key[0], key[1], key[2]])
        return idx

    city_objects: dict[str, Any] = {}
    for item in raw_objects:
        ring_faces: list[list[list[int]]] = []
        for face in item["faces"]:
            ring = [_quantize_idx(pt) for pt in face]
            # Remove consecutive duplicate indices if quantization collapsed tiny edges
            dedup: list[int] = []
            for r_i in ring:
                if not dedup or dedup[-1] != r_i:
                    dedup.append(r_i)
            if len(dedup) > 1 and dedup[0] == dedup[-1]:
                dedup.pop()
            if len(dedup) >= 3:
                ring_faces.append([dedup])

        if not ring_faces:
            continue

        if item["geom_type"] == "Solid":
            geom_obj: dict[str, Any] = {
                "type": "Solid",
                "lod": item["lod"],
                "boundaries": [ring_faces],
            }
            if item["sem_surfaces"] and item["sem_values"] is not None:
                sem_vals_trim = item["sem_values"][: len(ring_faces)]
                geom_obj["semantics"] = {
                    "surfaces": item["sem_surfaces"],
                    "values": [sem_vals_trim],
                }
        else:
            geom_obj = {
                "type": "MultiSurface",
                "lod": item["lod"],
                "boundaries": ring_faces,
            }
            if item["sem_surfaces"] and item["sem_values"] is not None:
                sem_vals_trim = item["sem_values"][: len(ring_faces)]
                geom_obj["semantics"] = {
                    "surfaces": item["sem_surfaces"],
                    "values": sem_vals_trim,
                }

        city_objects[item["id"]] = {
            "type": item["type"],
            "attributes": item["attributes"],
            "geometry": [geom_obj],
        }

    muni_lbl = str(mg.get("municipality_label") or "Slovenija")
    muni_slug = str(mg.get("municipality_key") or "slovenija")
    concept_name = str(concept["spec"]["name_sl"])
    iso_today = date.today().isoformat()
    is_hyp_cj = "hipotet" in str(concept.get("status_sl", "")).lower()
    cj_title = (
        f"GeoNaselje 3D — [HIPOTETIČNI SCENARIJ — NI POTRDITEV DOPUSTNOSTI] {muni_lbl} ({concept_name}, {lod_level})"
        if is_hyp_cj
        else f"GeoNaselje 3D — {muni_lbl} ({concept_name}, {lod_level})"
    )

    cj_dict: dict[str, Any] = {
        "type": "CityJSON",
        "version": "2.0",
        "transform": {
            "scale": scale,
            "translate": translate,
        },
        "metadata": {
            "title": cj_title,
            "identifier": f"geonaselje3d-{muni_slug}-{concept.get('key', 'A')}-lod{lod_digit}-{iso_today}",
            "referenceDate": iso_today,
            "referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/3794",
            "geographicalExtent": [min_x, min_y, min_z, max_x, max_y, max_z],
        },
        "CityObjects": city_objects,
        "vertices": vertices,
    }

    validation_report = validate_cityjson_dict(cj_dict)
    json_bytes = json.dumps(cj_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return cj_dict, json_bytes, validation_report

