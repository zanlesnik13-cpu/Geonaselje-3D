"""
kataster_parcele.py — Real Slovenian Cadastral Parcels (GURS Kataster nepremičnin),
Manual GPKG/GeoJSON/SHP Import, Two Search Modes (A & B), User Requirements Filtering,
and Zonal D96/TM (EPSG:3794) Spatial + OPN Compliance Analysis.

Design guarantees:
- NEVER generates synthetic/fake parcels or invented parcel numbers when GURS services are unreachable.
- Operates strictly in Slovenian D96/TM (EPSG:3794) with ``shapely.make_valid`` geometry normalization.
- Uses GeoPandas ``sindex`` + Rasterio/NumPy zonal statistics for fast, RAM-safe analysis.
- Classifies every parcel into ``ZELENA``, ``RUMENA``, ``RDEČA``, or ``SIVA``.
- In Mode 1 (``compliant``), ONLY ``ZELENA`` parcels enter recommended results.
"""

from __future__ import annotations

import io
import math
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from rasterio.features import rasterize as rio_rasterize
from shapely import make_valid as shapely_make_valid
from shapely.geometry import MultiPolygon, Point, Polygon, box, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform, unary_union

from geodezija_crs import EPSG_D96TM, EPSG_WGS84
from opn_primerjava import intersect_polygon_with_permissibility
from parcelna_analiza import (
    DEFAULT_PARCEL_WEIGHTS,
    PARCEL_CRITERIA_KEYS,
    _clean_polygon,
    _shape_score_2d,
    normalize_parcel_weights,
)

# ---------------------------------------------------------------------------
# 1. Official GURS Kataster nepremičnin (KN) Vector Endpoints
# ---------------------------------------------------------------------------
GURS_KN_OGC_ITEMS_URL: str = (
    "https://ipi.eprostor.gov.si/wfs-si-gurs-kn/ogc/features/collections/SI.GURS.KN:PARCELE/items"
)
GURS_KN_WFS_URLS: tuple[str, ...] = (
    "https://ipi.eprostor.gov.si/wfs-si-gurs-kn/wfs",
    "https://prostor4.gov.si/ows2-wfs-pub/wfs",
)
GURS_KN_LAYER_NAMES: tuple[str, ...] = (
    "SI.GURS.KN:PARCELE",
    "SI.GURS.KN:PARCELE_TABELA",
)

PARCEL_LEGAL_STATUS_SL: dict[str, dict[str, str]] = {
    "ZELENA": {
        "label_sl": "ZELENA — po razpoložljivih in preverjenih podatkih ustrezna",
        "short_sl": "🟢 ZELENA — Ustrezna",
        "hex": "#16A34A",
    },
    "RUMENA": {
        "label_sl": "RUMENA — pogojno ustrezna / potrebna dodatna preveritev",
        "short_sl": "🟡 RUMENA — Pogojno / soglasja",
        "hex": "#D97706",
    },
    "RDEČA": {
        "label_sl": "RDEČA — zaznana izključujoča omejitev",
        "short_sl": "🔴 RDEČA — Izključena",
        "hex": "#DC2626",
    },
    "SIVA": {
        "label_sl": "SIVA — premalo podatkov za zanesljivo presojo",
        "short_sl": "⚪ SIVA — Premalo podatkov",
        "hex": "#64748B",
    },
}


# ---------------------------------------------------------------------------
# 2. User Requirements Dataclass
# ---------------------------------------------------------------------------
@dataclass
class ParcelSearchRequirements:
    """User requirements for Mode A (automatic search) and Mode B (targeted parcel evaluation)."""

    building_purpose: str = "enostanovanjska_hisa"  # enostanovanjska_hisa | stanovanjsko_naselje
    min_area_m2: float = 400.0
    max_area_m2: float = 5000.0
    min_usable_area_m2: float = 300.0
    max_slope_deg: float = 16.0
    min_solar_index: float = 45.0
    max_road_dist_m: float = 250.0
    max_services_dist_m: float = 2500.0
    house_width_m: float = 12.0
    house_length_m: float = 10.0
    house_floors: int = 2
    min_setback_m: float = 4.0
    min_garden_m2: float = 150.0
    max_budget_eur: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_requirements(req: ParcelSearchRequirements | dict[str, Any] | None) -> ParcelSearchRequirements:
    if isinstance(req, ParcelSearchRequirements):
        return req
    if isinstance(req, dict):
        return ParcelSearchRequirements(**{k: v for k, v in req.items() if k in ParcelSearchRequirements.__dataclass_fields__})
    return ParcelSearchRequirements()


# ---------------------------------------------------------------------------
# 3. Attribute Normalization & Safe CRS Reprojection to D96/TM (EPSG:3794)
# ---------------------------------------------------------------------------
def _first_nonempty_col(row: Any, candidates: tuple[str, ...]) -> str:
    cols_lower = {str(c).lower(): c for c in row.index}
    for cand in candidates:
        orig = cols_lower.get(cand.lower())
        if orig is not None:
            val = row.get(orig)
            if val is not None and str(val).strip() and str(val).strip().lower() not in ("nan", "none"):
                return str(val).strip()
    return ""


def normalize_cadastral_gdf(
    gdf: gpd.GeoDataFrame,
    *,
    source_label: str = "Uvoženi katastrski podatki",
) -> gpd.GeoDataFrame:
    """Normalize any Slovenian cadastral parcel GeoDataFrame into valid EPSG:3794 polygons with canonical fields."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(
            columns=["parcel_id", "parcel_number", "ko_code", "ko_name", "area_m2", "asking_price_eur", "source_label", "geometry"],
            crs=EPSG_D96TM,
        )

    df = gdf.copy()
    # Filter to valid polygonal geometries
    df = df[df.geometry.notnull()].copy()
    if df.empty:
        return gpd.GeoDataFrame(
            columns=["parcel_id", "parcel_number", "ko_code", "ko_name", "area_m2", "asking_price_eur", "source_label", "geometry"],
            crs=EPSG_D96TM,
        )

    # Detect true CRS from coordinate bounds: GeoJSON readers default to EPSG:4326 even for metric D96/TM exports!
    tb = df.total_bounds
    looks_wgs84 = len(tb) == 4 and abs(tb[0]) <= 180.0 and abs(tb[1]) <= 90.0 and abs(tb[2]) <= 180.0 and abs(tb[3]) <= 90.0
    looks_d96_metric = len(tb) == 4 and (tb[0] > 100000.0 and tb[1] > 10000.0)

    if looks_d96_metric:
        df = df.set_crs(EPSG_D96TM, allow_override=True)
    elif df.crs is None:
        df = df.set_crs(EPSG_WGS84 if looks_wgs84 else EPSG_D96TM)

    if str(df.crs).upper() != EPSG_D96TM:
        try:
            df = df.to_crs(EPSG_D96TM)
        except Exception:
            df = df.set_crs(EPSG_D96TM, allow_override=True)

    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        geom = _clean_polygon(row.geometry)
        if geom is None:
            continue
        p_num = _first_nonempty_col(
            row,
            ("PARC_ST", "ST_PARCELE", "PARCELNA_STEVILKA", "PARCEL_NUMBER", "PARCELA", "OZNAKA", "EID_PARCELA", "STEVILKA", "NAME", "IME"),
        )
        ko_code = _first_nonempty_col(
            row,
            ("KO_ID", "KO_SIFKO", "SIFRA_KO", "KO_CODE", "SIFKO", "KATASTRSKA_OBCINA_ID"),
        )
        ko_name = _first_nonempty_col(
            row,
            ("KO_IME", "IME_KO", "KO_NAME", "KATASTRSKA_OBCINA", "KO", "NAZIV_KO"),
        )
        if not p_num:
            p_num = f"#{idx + 1}"
        p_id = f"{ko_code or ko_name or 'KO'}-{p_num}"
        area_m2 = round(float(geom.area), 1)

        # Optional price column if provided in uploaded file
        price_val: float | None = None
        raw_pr = _first_nonempty_col(row, ("CENA_EUR", "CENA", "ASKING_PRICE_EUR", "PRICE_EUR", "PRICE"))
        if raw_pr:
            try:
                pv = float(raw_pr.replace(" ", "").replace(",", "."))
                if pv > 0:
                    price_val = pv
            except Exception:
                price_val = None

        rows.append(
            {
                "parcel_id": p_id,
                "parcel_number": p_num,
                "ko_code": ko_code or "Ni podatka",
                "ko_name": ko_name or "Ni podatka",
                "area_m2": area_m2,
                "asking_price_eur": price_val,
                "source_label": source_label,
                "geometry": geom,
            }
        )

    if not rows:
        return gpd.GeoDataFrame(
            columns=["parcel_id", "parcel_number", "ko_code", "ko_name", "area_m2", "asking_price_eur", "source_label", "geometry"],
            crs=EPSG_D96TM,
        )
    return gpd.GeoDataFrame(rows, crs=EPSG_D96TM)


# ---------------------------------------------------------------------------
# 4. Official GURS Vector Parcel Fetching (OGC API Features + WFS 2.0)
# ---------------------------------------------------------------------------
def _fetch_gurs_parcels_raw(
    bbox_3794: tuple[float, float, float, float],
    max_features: int = 350,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Query official GURS public KN vector services strictly within ``bbox_3794``.

    NEVER generates synthetic parcels if GURS services are unreachable or empty.
    """
    min_e, min_n, max_e, max_n = [float(v) for v in bbox_3794]
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    min_lon, min_lat = to_wgs(min_e, min_n)
    max_lon, max_lat = to_wgs(max_e, max_n)
    limit = max(10, min(600, int(max_features)))

    errors: list[str] = []
    headers = {"Accept": "application/geo+json, application/json", "User-Agent": "GeoNaselje-3D/1.0"}

    # Attempt 1: Official GURS OGC API Features (GeoJSON directly in WGS84 -> reprojected to D96/TM)
    try:
        resp = requests.get(
            GURS_KN_OGC_ITEMS_URL,
            params={
                "f": "json",
                "bbox": f"{min_lon:.6f},{min_lat:.6f},{max_lon:.6f},{max_lat:.6f}",
                "limit": limit,
            },
            headers=headers,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            js = resp.json()
            feats = js.get("features") or []
            if feats:
                gdf_raw = gpd.GeoDataFrame.from_features(feats, crs=EPSG_WGS84)
                gdf_norm = normalize_cadastral_gdf(gdf_raw, source_label="Uradni GURS KN (OGC API Features)")
                if not gdf_norm.empty:
                    return {
                        "status": "ok",
                        "gdf": gdf_norm,
                        "source_label": "Uradni GURS Kataster nepremičnin (OGC API Features)",
                        "endpoint": GURS_KN_OGC_ITEMS_URL,
                        "count": len(gdf_norm),
                        "warning_sl": "",
                    }
            else:
                errors.append("OGC API Features je vrnil 0 parcel za to območje.")
        else:
            errors.append(f"OGC API Features HTTP {resp.status_code}")
    except Exception as exc:
        errors.append(f"OGC API Features nedosegljiv ({type(exc).__name__})")

    # Attempt 2: Official GURS WFS 2.0 endpoints in EPSG:3794
    for wfs_url in GURS_KN_WFS_URLS:
        for layer_name in GURS_KN_LAYER_NAMES:
            try:
                resp = requests.get(
                    wfs_url,
                    params={
                        "service": "WFS",
                        "version": "2.0.0",
                        "request": "GetFeature",
                        "typeNames": layer_name,
                        "outputFormat": "application/json",
                        "srsName": EPSG_D96TM,
                        "bbox": f"{min_e:.1f},{min_n:.1f},{max_e:.1f},{max_n:.1f},{EPSG_D96TM}",
                        "count": limit,
                    },
                    headers=headers,
                    timeout=timeout_s,
                )
                if resp.status_code == 200 and "json" in str(resp.headers.get("Content-Type", "")).lower():
                    js = resp.json()
                    feats = js.get("features") or []
                    if feats:
                        gdf_raw = gpd.GeoDataFrame.from_features(feats, crs=EPSG_D96TM)
                        gdf_norm = normalize_cadastral_gdf(gdf_raw, source_label="Uradni GURS KN (WFS)")
                        if not gdf_norm.empty:
                            return {
                                "status": "ok",
                                "gdf": gdf_norm,
                                "source_label": "Uradni GURS Kataster nepremičnin (WFS 2.0)",
                                "endpoint": wfs_url,
                                "count": len(gdf_norm),
                                "warning_sl": "",
                            }
            except Exception as exc:
                errors.append(f"{wfs_url} ({type(exc).__name__})")

    empty_gdf = normalize_cadastral_gdf(gpd.GeoDataFrame())
    return {
        "status": "unreachable",
        "gdf": empty_gdf,
        "source_label": "GURS KN vektorski servis ni dosegljiv",
        "endpoint": "",
        "count": 0,
        "warning_sl": (
            "Uradni GURS vektorski servis za Kataster nepremičnin (WFS / OGC API Features) trenutno ni dosegljiv ali je vrnil 0 parcel "
            f"({'; '.join(errors[:2])}). Prosimo, naložite dejanske katastrske parcele ročno v formatu GeoPackage (.gpkg), GeoJSON (.geojson) "
            "ali Shapefile (.zip) s portala eProstor — aplikacija nikoli ne ustvarja izmišljenih parcel."
        ),
    }


def fetch_gurs_cadastral_parcels(
    bbox_3794: tuple[float, float, float, float],
    *,
    max_features: int = 350,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Cached wrapper around official GURS KN vector fetching (falls back cleanly outside Streamlit)."""
    rounded_bbox = tuple(round(float(v), 0) for v in bbox_3794)
    try:
        import streamlit as st

        @st.cache_data(ttl=1800, show_spinner=False)
        def _cached_fetch(bb: tuple[float, float, float, float], mf: int, ts: float) -> dict[str, Any]:
            return _fetch_gurs_parcels_raw(bb, max_features=mf, timeout_s=ts)

        return _cached_fetch(rounded_bbox, int(max_features), float(timeout_s))
    except Exception:
        return _fetch_gurs_parcels_raw(rounded_bbox, max_features=max_features, timeout_s=timeout_s)


def load_uploaded_cadastral_parcels(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Load real cadastral parcels from uploaded GPKG, GeoJSON, or SHP (ZIP) with Slovenian diacritic handling."""
    fname = str(filename or "parcele.geojson").strip()
    ext = os.path.splitext(fname)[1].lower()
    gdf: gpd.GeoDataFrame | None = None
    last_err = ""

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            if ext == ".zip":
                zpath = os.path.join(tmpdir, "parcels.zip")
                with open(zpath, "wb") as f:
                    f.write(file_bytes)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(tmpdir)
                target_path = None
                for root, _dirs, files in os.walk(tmpdir):
                    for fn in files:
                        if fn.lower().endswith((".shp", ".gpkg", ".geojson", ".json")):
                            target_path = os.path.join(root, fn)
                            break
                    if target_path:
                        break
                if target_path is None:
                    return {
                        "status": "error",
                        "gdf": normalize_cadastral_gdf(gpd.GeoDataFrame()),
                        "warning_sl": "ZIP arhiv ne vsebuje veljavne datoteke .shp, .gpkg ali .geojson.",
                    }
            else:
                target_path = os.path.join(tmpdir, f"upload{ext or '.geojson'}")
                with open(target_path, "wb") as f:
                    f.write(file_bytes)

            for enc in ("utf-8", "cp1250", "latin2", None):
                try:
                    if enc is None:
                        gdf = gpd.read_file(target_path)
                    else:
                        gdf = gpd.read_file(target_path, encoding=enc)
                    break
                except Exception as exc:
                    last_err = str(exc)
                    gdf = None
    except Exception as exc:
        last_err = str(exc)
        gdf = None

    if gdf is None or gdf.empty:
        return {
            "status": "error",
            "gdf": normalize_cadastral_gdf(gpd.GeoDataFrame()),
            "warning_sl": f"Datoteke '{fname}' ni bilo mogoče prebrati ({last_err or 'prazna vsebina'}).",
        }

    norm_gdf = normalize_cadastral_gdf(gdf, source_label=f"Uvožena datoteka ({fname})")
    if norm_gdf.empty:
        return {
            "status": "empty",
            "gdf": norm_gdf,
            "warning_sl": f"Datoteka '{fname}' ne vsebuje veljavnih poligonskih parcel.",
        }
    return {
        "status": "ok",
        "gdf": norm_gdf,
        "count": len(norm_gdf),
        "source_label": f"Uvožena datoteka ({fname})",
        "warning_sl": "",
    }


# ---------------------------------------------------------------------------
# 5. Mode B Helpers: Select Parcel by Map Click or K.O. + Parcel Number
# ---------------------------------------------------------------------------
def select_parcel_by_click(gdf_d96: gpd.GeoDataFrame, lat: float, lon: float) -> dict[str, Any] | None:
    """Return the parcel row dict from ``gdf_d96`` containing (or closest within 25 m to) clicked WGS84 point."""
    if gdf_d96 is None or gdf_d96.empty:
        return None
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    px, py = to_d96(float(lon), float(lat))
    pt = Point(px, py)

    # Spatial index hit first
    try:
        cand_idx = list(gdf_d96.sindex.intersection(pt.buffer(25.0).bounds))
        sub = gdf_d96.iloc[cand_idx] if cand_idx else gdf_d96
    except Exception:
        sub = gdf_d96

    # Exact containment
    for idx, row in sub.iterrows():
        if row.geometry is not None and row.geometry.contains(pt):
            return dict(row)

    # Nearest within 25 m fallback
    best_row = None
    best_d = 25.0
    for idx, row in sub.iterrows():
        if row.geometry is not None:
            d = float(row.geometry.distance(pt))
            if d < best_d:
                best_d = d
                best_row = dict(row)
    return best_row


def filter_parcels_by_ko_and_number(
    gdf_d96: gpd.GeoDataFrame,
    *,
    ko_query: str = "",
    parcel_number_query: str = "",
) -> gpd.GeoDataFrame:
    """Filter loaded cadastral parcels by cadastral municipality (K.O. name/code) and/or parcel number."""
    if gdf_d96 is None or gdf_d96.empty:
        return gdf_d96
    mask = pd.Series(True, index=gdf_d96.index)
    ko_q = str(ko_query or "").strip().lower()
    pn_q = str(parcel_number_query or "").strip().lower()
    if ko_q:
        mask &= (
            gdf_d96["ko_name"].astype(str).str.lower().str.contains(ko_q, na=False)
            | gdf_d96["ko_code"].astype(str).str.lower().str.contains(ko_q, na=False)
        )
    if pn_q:
        mask &= gdf_d96["parcel_number"].astype(str).str.lower().str.contains(pn_q, na=False)
    return gdf_d96[mask].copy()


# ---------------------------------------------------------------------------
# 6. Zonal Spatial Analysis, OSM Service Distances & OPN Compliance Engine
# ---------------------------------------------------------------------------
def _aspect_deg_to_sl(deg: float | None) -> str:
    if deg is None or not np.isfinite(deg):
        return "Neznano"
    d = float(deg) % 360.0
    sectors = [
        (22.5, "S"),
        (67.5, "SV"),
        (112.5, "V"),
        (157.5, "JV"),
        (202.5, "J"),
        (247.5, "JZ"),
        (292.5, "Z"),
        (337.5, "SZ"),
        (360.1, "S"),
    ]
    for lim, lbl in sectors:
        if d < lim:
            return lbl
    return "J"


def _zonal_stats_in_poly(
    arr: np.ndarray | None,
    poly_d96: Polygon | MultiPolygon,
    master_grid: dict[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """Return (mean, min, max) of finite raster values inside ``poly_d96`` with centroid fallback."""
    if arr is None:
        return None, None, None
    h, w = arr.shape[:2]
    try:
        mask = rio_rasterize(
            [(poly_d96, 1)],
            out_shape=(h, w),
            transform=master_grid["transform"],
            fill=0,
            dtype=np.uint8,
            all_touched=True,
        ) > 0
        vals = arr[mask]
        fin = vals[np.isfinite(vals)]
        if fin.size > 0:
            return float(np.mean(fin)), float(np.min(fin)), float(np.max(fin))
    except Exception:
        pass
    try:
        xs = np.asarray(master_grid["x_coords"], dtype=np.float64)
        ys = np.asarray(master_grid["y_coords"], dtype=np.float64)
        rp = poly_d96.representative_point()
        ci = int(np.argmin(np.abs(xs - float(rp.x))))
        ri = int(np.argmin(np.abs(ys - float(rp.y))))
        val = float(arr[ri, ci])
        if np.isfinite(val):
            return val, val, val
    except Exception:
        pass
    return None, None, None


def _compute_osm_service_category_distances(
    parcel_pt: Point,
    spatial_bundle: dict[str, Any],
) -> dict[str, float | None]:
    """Compute metric D96/TM distance to kindergarten, school, shop, healthcare, and public transit from OSM."""
    out: dict[str, float | None] = {
        "kindergarten_m": None,
        "school_m": None,
        "shop_m": None,
        "healthcare_m": None,
        "transit_m": None,
    }
    stats = spatial_bundle.get("stats") or {}
    osm_ok = (
        spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
        and stats.get("osm_services", stats.get("services_count", 0)) > 0
    )
    if not osm_ok:
        return out

    svcs = (spatial_bundle.get("vectors") or {}).get("services") or []
    if not svcs:
        return out

    cat_map = {
        "kindergarten_m": ("kindergarten", "childcare", "vrtec"),
        "school_m": ("school", "college", "university", "sola"),
        "shop_m": ("supermarket", "convenience", "bakery", "shop", "trgovina", "marketplace"),
        "healthcare_m": ("clinic", "hospital", "doctors", "pharmacy", "dentist", "zdrav"),
        "transit_m": ("bus_station", "bus_stop", "station", "halt", "public_transport", "postaj"),
    }
    px, py = float(parcel_pt.x), float(parcel_pt.y)
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform

    for s in svcs:
        if not isinstance(s, dict):
            continue
        cat_txt = f"{s.get('category', '')} {s.get('name', '')}".lower()
        se, sn = s.get("e"), s.get("n")
        if se is None or sn is None:
            if s.get("lon") is not None and s.get("lat") is not None:
                try:
                    se, sn = to_d96(float(s["lon"]), float(s["lat"]))
                except Exception:
                    continue
            else:
                continue
        d_m = math.hypot(px - float(se), py - float(sn))
        for key_out, kws in cat_map.items():
            if any(kw in cat_txt for kw in kws):
                if out[key_out] is None or d_m < float(out[key_out]):
                    out[key_out] = round(d_m, 0)
    return out


def analyze_cadastral_parcels(
    parcels_gdf: gpd.GeoDataFrame,
    spatial_bundle: dict[str, Any],
    *,
    mcda_result: dict[str, Any] | None = None,
    requirements: ParcelSearchRequirements | dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
    app_mode: str = "compliant",
    building_typology: str = "A",
    opn_gdf: Any = None,
    max_parcels: int = 120,
) -> dict[str, Any]:
    """Run zonal spatial, OSM, OPN/legal compliance, and requirements analysis on real cadastral parcels in EPSG:3794.

    In Mode 1 (``compliant``), ONLY ``ZELENA`` parcels enter ``recommended_records``.
    Never treats missing protection-regime layers as absence of restriction.
    """
    req = _coerce_requirements(requirements)
    norm_w = normalize_parcel_weights(weights or DEFAULT_PARCEL_WEIGHTS)
    mg = spatial_bundle["master_grid"]
    res_m = float(mg.get("resolution_m", 20.0))
    rasters = spatial_bundle.get("rasters") or {}
    stats = spatial_bundle.get("stats") or {}

    osm_roads_ok = (
        spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
        and stats.get("osm_roads", stats.get("roads_count", 1)) > 0
    )
    osm_svc_ok = (
        spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
        and stats.get("osm_services", stats.get("services_count", 1)) > 0
    )

    # Pre-extract raster NumPy arrays once (fast zonal statistics)
    arr_elev = np.asarray(rasters["elevation_m"].values, dtype=np.float32) if rasters.get("elevation_m") is not None else None
    arr_slope = np.asarray(rasters["slope_deg"].values, dtype=np.float32) if rasters.get("slope_deg") is not None else None
    arr_aspect = np.asarray(rasters["aspect_deg"].values, dtype=np.float32) if rasters.get("aspect_deg") is not None else None
    arr_solar = np.asarray(rasters["solar_index"].values, dtype=np.float32) if rasters.get("solar_index") is not None else None
    arr_roads = np.asarray(rasters["dist_roads_m"].values, dtype=np.float32) if (osm_roads_ok and rasters.get("dist_roads_m") is not None) else None
    arr_svc = np.asarray(rasters["dist_services_m"].values, dtype=np.float32) if (osm_svc_ok and rasters.get("dist_services_m") is not None) else None
    arr_builtup = np.asarray(rasters["dist_builtup_m"].values, dtype=np.float32) if rasters.get("dist_builtup_m") is not None else None
    arr_mcda = None
    if mcda_result is not None and mcda_result.get("suitability_score") is not None:
        arr_mcda = np.asarray(mcda_result["suitability_score"].values, dtype=np.float32)

    # Spatial index for existing OSM buildings (to compute exact existing built footprint on each parcel)
    ex_bldg_polys: list[Polygon] = []
    raw_bldgs = (spatial_bundle.get("vectors") or {}).get("buildings") or []
    to_d96_b = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    for eb in raw_bldgs:
        ep = eb.get("poly_d96") if isinstance(eb, dict) else None
        if ep is None and isinstance(eb, dict) and eb.get("polygon"):
            try:
                ep = Polygon([to_d96_b(pt[0], pt[1]) for pt in eb["polygon"]])
            except Exception:
                ep = None
        clean_ep = _clean_polygon(ep)
        if clean_ep is not None:
            if clean_ep.geom_type == "MultiPolygon":
                ex_bldg_polys.extend(list(clean_ep.geoms))
            else:
                ex_bldg_polys.append(clean_ep)
    bldg_gdf = gpd.GeoDataFrame(geometry=ex_bldg_polys, crs=EPSG_D96TM) if ex_bldg_polys else None

    # Track missing official protection regimes globally (NEVER treat missing data as absence of restriction!)
    missing_regimes_global: list[str] = []
    if not (bool(spatial_bundle.get("flood_is_official")) or "uradni" in str(spatial_bundle.get("flood_provenance") or "").lower()):
        missing_regimes_global.append("Uradna poplavna karta (DRSV)")
    if not (bool(spatial_bundle.get("landslide_is_official")) or "uradni" in str(spatial_bundle.get("landslide_provenance") or "").lower()):
        missing_regimes_global.append("Uradna karta plazljivosti (GeoZS)")
    legal_regs = spatial_bundle.get("legal_regimes") or {}
    for reg_k, reg_lbl in (
        ("vvo", "Vodovarstvena območja (VVO)"),
        ("cultural_heritage", "Kulturna dediščina (RKD)"),
        ("nature_protection", "Varstvo narave / Natura 2000"),
        ("gji", "Gospodarska javna infrastruktura (GJI)"),
    ):
        if not legal_regs.get(reg_k):
            missing_regimes_global.append(reg_lbl)

    work_gdf = normalize_cadastral_gdf(parcels_gdf)
    if len(work_gdf) > max_parcels:
        work_gdf = work_gdf.head(max_parcels).copy()

    records: list[dict[str, Any]] = []
    for _idx, row in work_gdf.iterrows():
        poly: Polygon | MultiPolygon = row.geometry
        total_m2 = round(float(poly.area), 1)
        rp = poly.representative_point()

        # 1. Exact vector OPN & legal constraint intersection in EPSG:3794
        isect = intersect_polygon_with_permissibility(
            poly,
            spatial_bundle,
            building_typology=building_typology,
            opn_gdf=opn_gdf,
            min_setback_m=req.min_setback_m,
        )
        has_off_opn = bool(isect.get("has_official_opn"))
        zelena_m2 = float(isect.get("zelena_area_m2", 0.0))
        rumena_m2 = float(isect.get("rumena_area_m2", 0.0))
        rdeca_m2 = float(isect.get("rdeca_area_m2", 0.0))
        siva_m2 = float(isect.get("siva_area_m2", 0.0))

        # 4-class legal status: ZELENA / RUMENA / RDEČA / SIVA
        if not has_off_opn or (siva_m2 >= total_m2 * 0.5 and zelena_m2 < 150.0):
            legal_class = "SIVA"
        elif bool(isect.get("can_generate_mode1", False)) and zelena_m2 >= 150.0:
            legal_class = "ZELENA"
        elif rumena_m2 >= 150.0 and zelena_m2 < 150.0:
            legal_class = "RUMENA"
        else:
            legal_class = "RDEČA"

        # Usable polygon & area (in Mode 1 strictly buildable ZELENA part; in Mode 2 full parcel minus existing buildings)
        if app_mode == "compliant":
            usable_poly = isect.get("buildable_zelena_poly_d96") or isect.get("zelena_geom_d96")
            usable_m2 = round(float(usable_poly.area), 1) if usable_poly is not None else 0.0
        else:
            usable_poly = poly
            usable_m2 = total_m2

        buildable_share_pct = round(min(100.0, (usable_m2 / max(1.0, total_m2)) * 100.0), 1)
        is_partial_usable = (usable_m2 > 0.0) and (buildable_share_pct < 92.0)

        # 2. Existing built-up footprint on parcel via GeoPandas sindex
        existing_built_m2 = 0.0
        if bldg_gdf is not None and not bldg_gdf.empty:
            try:
                hits = list(bldg_gdf.sindex.intersection(poly.bounds))
                if hits:
                    inter_polys = [bldg_gdf.iloc[h].geometry.intersection(poly) for h in hits]
                    inter_polys = [g for g in inter_polys if not g.is_empty]
                    if inter_polys:
                        existing_built_m2 = round(float(unary_union(inter_polys).area), 1)
            except Exception:
                existing_built_m2 = 0.0
        existing_built_pct = round(min(100.0, (existing_built_m2 / max(1.0, total_m2)) * 100.0), 1)

        # 3. Full-parcel zonal statistics in EPSG:3794
        elev_mean, elev_min, elev_max = _zonal_stats_in_poly(arr_elev, poly, mg)
        elev_diff_m = round(float(elev_max - elev_min), 2) if (elev_min is not None and elev_max is not None) else None
        slope_mean, _slope_min, slope_max = _zonal_stats_in_poly(arr_slope, poly, mg)
        aspect_mean, _, _ = _zonal_stats_in_poly(arr_aspect, poly, mg)
        solar_mean, _, _ = _zonal_stats_in_poly(arr_solar, poly, mg)
        mcda_mean, mcda_min, _ = _zonal_stats_in_poly(arr_mcda, poly, mg)
        dist_roads_m, _, _ = _zonal_stats_in_poly(arr_roads, poly, mg)
        dist_svc_m, _, _ = _zonal_stats_in_poly(arr_svc, poly, mg)
        dist_bu_m, _, _ = _zonal_stats_in_poly(arr_builtup, poly, mg)

        # Separately evaluate usable part for partially suitable parcels!
        if is_partial_usable and usable_poly is not None:
            u_slope_mean, _, _ = _zonal_stats_in_poly(arr_slope, usable_poly, mg)
            u_mcda_mean, _, _ = _zonal_stats_in_poly(arr_mcda, usable_poly, mg)
            u_solar_mean, _, _ = _zonal_stats_in_poly(arr_solar, usable_poly, mg)
        else:
            u_slope_mean = slope_mean
            u_mcda_mean = mcda_mean
            u_solar_mean = solar_mean

        shape_sc, compactness_pp, min_width_m = _shape_score_2d(usable_poly if usable_poly is not None else poly, usable_m2)
        svc_cats = _compute_osm_service_category_distances(rp, spatial_bundle)

        # Utilities status (honest — never invents GJI!)
        if dist_bu_m is not None:
            utilities_sl = f"Bližina pozidave ~{dist_bu_m:.0f} m (uradni GJI ni naložen — potrebna preveritev)"
        else:
            utilities_sl = "Ni podatka (uradni GJI ni naložen)"

        # Coarse raster resolution warning for small parcels
        raster_warn = ""
        if total_m2 < 4.0 * (res_m ** 2) or min_width_m < 1.5 * res_m:
            raster_warn = (
                f"Opozorilo ločljivosti: parcela ({total_m2:.0f} m², širina ~{min_width_m:.0f} m) je majhna glede na "
                f"ločljivost vhodnega rastra ({res_m:.0f} m) — naklon in osončenost sta zgolj groba ocena."
            )

        # 4. Evaluate user requirements
        req_failures: list[str] = []
        if total_m2 < req.min_area_m2:
            req_failures.append(f"Površina ({total_m2:.0f} m²) < min. {req.min_area_m2:.0f} m²")
        if req.max_area_m2 > 0 and total_m2 > req.max_area_m2:
            req_failures.append(f"Površina ({total_m2:.0f} m²) > maks. {req.max_area_m2:.0f} m²")
        if usable_m2 < req.min_usable_area_m2:
            req_failures.append(f"Uporabna površina ({usable_m2:.0f} m²) < min. {req.min_usable_area_m2:.0f} m²")
        eff_slope = u_slope_mean if u_slope_mean is not None else slope_mean
        if eff_slope is not None and eff_slope > req.max_slope_deg:
            req_failures.append(f"Naklon ({eff_slope:.1f}°) > maks. {req.max_slope_deg:.0f}°")
        eff_solar = u_solar_mean if u_solar_mean is not None else solar_mean
        if eff_solar is not None and eff_solar < req.min_solar_index:
            req_failures.append(f"Osončenost ({eff_solar:.0f}) < min. {req.min_solar_index:.0f}")
        if dist_roads_m is not None and dist_roads_m > req.max_road_dist_m:
            req_failures.append(f"Oddaljenost od ceste ({dist_roads_m:.0f} m) > maks. {req.max_road_dist_m:.0f} m")
        if dist_svc_m is not None and dist_svc_m > req.max_services_dist_m:
            req_failures.append(f"Oddaljenost od storitev ({dist_svc_m:.0f} m) > maks. {req.max_services_dist_m:.0f} m")

        ask_price = row.get("asking_price_eur")
        if ask_price is not None and pd.notna(ask_price) and req.max_budget_eur is not None and float(ask_price) > float(req.max_budget_eur):
            req_failures.append(f"Cena ({float(ask_price):,.0f} €) > proračun {float(req.max_budget_eur):,.0f} €")

        # Mode 1 strict compliance: ONLY ZELENA parcels may be recommended!
        is_mode1_eligible = (legal_class == "ZELENA") if app_mode == "compliant" else True
        meets_all_reqs = is_mode1_eligible and (len(req_failures) == 0)

        # Composite ranking score [0..100]
        base_mcda = float(u_mcda_mean) if u_mcda_mean is not None else (float(mcda_mean) if mcda_mean is not None else 55.0)
        slope_sc = max(0.0, min(100.0, 100.0 - max(0.0, float(eff_slope or 0.0) - 4.0) * 4.5))
        solar_sc = max(0.0, min(100.0, float(eff_solar if eff_solar is not None else 60.0)))
        rank_score = round(0.45 * base_mcda + 0.25 * shape_sc + 0.15 * slope_sc + 0.15 * solar_sc, 1)

        records.append(
            {
                "parcel_id": str(row["parcel_id"]),
                "parcel_number": str(row["parcel_number"]),
                "ko_code": str(row["ko_code"]),
                "ko_name": str(row["ko_name"]),
                "name": f"Parc. {row['parcel_number']} (K.O. {row['ko_name']})" if row["ko_name"] != "Ni podatka" else f"Parc. {row['parcel_number']}",
                "polygon_d96": poly,
                "usable_poly_d96": usable_poly,
                "total_area_m2": total_m2,
                "usable_area_m2": usable_m2,
                "buildable_share_pct": buildable_share_pct,
                "is_partial_usable": is_partial_usable,
                "legal_class": legal_class,
                "legal_status_sl": PARCEL_LEGAL_STATUS_SL[legal_class]["short_sl"],
                "legal_status_full_sl": PARCEL_LEGAL_STATUS_SL[legal_class]["label_sl"],
                "is_mode1_eligible": is_mode1_eligible,
                "meets_requirements": meets_all_reqs,
                "requirement_failures_sl": req_failures,
                "mcda_mean": round(float(mcda_mean), 1) if mcda_mean is not None else None,
                "mcda_min": round(float(mcda_min), 1) if mcda_min is not None else None,
                "usable_mcda_mean": round(float(u_mcda_mean), 1) if u_mcda_mean is not None else None,
                "mean_slope_deg": round(float(slope_mean), 1) if slope_mean is not None else None,
                "max_slope_deg": round(float(slope_max), 1) if slope_max is not None else None,
                "usable_slope_deg": round(float(u_slope_mean), 1) if u_slope_mean is not None else None,
                "elev_diff_m": elev_diff_m,
                "aspect_dir_sl": _aspect_deg_to_sl(aspect_mean),
                "mean_solar_index": round(float(solar_mean), 1) if solar_mean is not None else None,
                "dist_roads_m": round(float(dist_roads_m), 0) if dist_roads_m is not None else None,
                "dist_services_m": round(float(dist_svc_m), 0) if dist_svc_m is not None else None,
                "service_distances_m": svc_cats,
                "compactness_pp": compactness_pp,
                "min_width_m": min_width_m,
                "shape_score": shape_sc,
                "existing_built_m2": existing_built_m2,
                "existing_built_pct": existing_built_pct,
                "utilities_status_sl": utilities_sl,
                "raster_res_warning_sl": raster_warn,
                "missing_regimes_sl": list(missing_regimes_global),
                "asking_price_eur": float(ask_price) if (ask_price is not None and pd.notna(ask_price)) else None,
                "rank_score": rank_score,
                "intersection": isect,
            }
        )

    # Sort: Mode 1 eligible first, then requirements met, then highest rank_score
    records.sort(
        key=lambda r: (
            0 if r["is_mode1_eligible"] else 1,
            0 if r["meets_requirements"] else 1,
            -r["rank_score"],
            -r["usable_area_m2"],
        )
    )

    recommended = [r for r in records if r["is_mode1_eligible"] and r["meets_requirements"]]
    if not recommended and app_mode == "compliant":
        # Still keep strictly ZELENA parcels as fallback candidates if requirements were slightly tight
        recommended_relaxed = [r for r in records if r["legal_class"] == "ZELENA"]
    else:
        recommended_relaxed = recommended

    # Build clean summary DataFrame
    df_rows = []
    for rk, r in enumerate(records, start=1):
        df_rows.append(
            {
                "Rang": rk if r["is_mode1_eligible"] else None,
                "Parcela": r["parcel_number"],
                "K.O.": f"{r['ko_name']} ({r['ko_code']})" if r["ko_code"] != "Ni podatka" else r["ko_name"],
                "Status OPN": r["legal_status_sl"],
                "Površina [m²]": r["total_area_m2"],
                "Uporabna [m²]": r["usable_area_m2"],
                "Delež grad. [%]": r["buildable_share_pct"],
                "MCDA (povp./min)": (
                    f"{r['mcda_mean']:.1f} / {r['mcda_min']:.1f}"
                    if (r["mcda_mean"] is not None and r["mcda_min"] is not None)
                    else "Ni podatka"
                ),
                "Naklon (povp./maks.)": (
                    f"{r['mean_slope_deg']:.1f}° / {r['max_slope_deg']:.1f}°"
                    if (r["mean_slope_deg"] is not None and r["max_slope_deg"] is not None)
                    else "Ni podatka"
                ),
                "Δ višina [m]": r["elev_diff_m"],
                "Lega / Sonce": f"{r['aspect_dir_sl']} ({r['mean_solar_index']:.0f})" if r["mean_solar_index"] is not None else r["aspect_dir_sl"],
                "Cesta [m]": r["dist_roads_m"],
                "Storitve [m]": r["dist_services_m"],
                "Pozidanost [%]": r["existing_built_pct"],
                "Ocena": r["rank_score"],
                "Ustreza zahtevam": "✅ Da" if r["meets_requirements"] else ("🚫 " + "; ".join(r["requirement_failures_sl"][:2]) if r["requirement_failures_sl"] else "🚫 OPN izključitev"),
                "Opozorilo rastra": r["raster_res_warning_sl"] or "—",
            }
        )

    counts_by_status = {
        k: sum(1 for r in records if r["legal_class"] == k)
        for k in ("ZELENA", "RUMENA", "RDEČA", "SIVA")
    }

    return {
        "records": records,
        "recommended_records": recommended,
        "recommended_relaxed_records": recommended_relaxed,
        "summary_df": pd.DataFrame(df_rows),
        "counts_by_status": counts_by_status,
        "missing_regimes_sl": missing_regimes_global,
        "requirements": req.to_dict(),
        "app_mode": app_mode,
        "raster_resolution_m": res_m,
    }
