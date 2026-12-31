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
from shapely.affinity import rotate as shapely_rotate, translate as shapely_translate
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping as shapely_mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform, unary_union

from geodezija_crs import EPSG_D96TM, EPSG_WGS84
from model_3d import (
    _build_dem_interpolator,
    build_site_info_from_polygon,
    evaluate_settlement_concepts,
    generate_settlement_concepts,
)
from opn_primerjava import intersect_polygon_with_permissibility
from parcelna_analiza import (
    DEFAULT_PARCEL_WEIGHTS,
    PARCEL_CRITERIA_KEYS,
    HouseSpec,
    _clean_polygon,
    _compute_pad_earthworks,
    _shape_score_2d,
    compare_parcels_2d_vs_3d,
    compute_driveway_route,
    estimate_parcel_costs,
    fmt_eur,
    normalize_parcel_weights,
)

SETTLEMENT_CLUSTERING_LEGAL_NOTE_SL: str = (
    "Pravno opozorilo: združevanje sosednjih katastrskih parcel v razvojni sklop predstavlja zgolj "
    "prostorsko-urbanistično analizo in NE predpostavlja, da so parcele naprodaj, da imajo istega lastnika "
    "ali da jih je mogoče združiti oziroma pridobiti brez ustreznih pravnih, lastniških in geodetskih postopkov "
    "(nakup, parcelacija, služnosti, OPPN in gradbeno dovoljenje)."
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
    check_buildability: bool = True,
) -> dict[str, Any]:
    """Run zonal spatial, OSM, OPN/legal compliance, geometric buildability, and requirements analysis in EPSG:3794.

    In Mode 1 (``compliant``), ONLY ``ZELENA`` parcels enter ``recommended_records``.
    Never treats missing protection-regime layers as absence of restriction, and never marks a parcel
    suitable purely by total area if the requested house cannot geometrically fit.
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
    arr_mcda_raw = None
    if mcda_result is not None:
        _sc_obj = mcda_result.get("suitability_score")
        if _sc_obj is None:
            _sc_obj = mcda_result.get("suitability")
        if _sc_obj is not None:
            arr_mcda = np.asarray(_sc_obj.values if hasattr(_sc_obj, "values") else _sc_obj, dtype=np.float32)
        _raw_obj = mcda_result.get("suitability_raw_score") or mcda_result.get("suitability_unmasked")
        if _raw_obj is not None:
            arr_mcda_raw = np.asarray(_raw_obj.values if hasattr(_raw_obj, "values") else _raw_obj, dtype=np.float32)
    cand_pockets = list((mcda_result or {}).get("candidate_sites") or (mcda_result or {}).get("candidates") or [])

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
        if mcda_mean is None and arr_mcda_raw is not None:
            mcda_mean, mcda_min, _ = _zonal_stats_in_poly(arr_mcda_raw, poly, mg)
        if mcda_mean is None and cand_pockets:
            for _cp in cand_pockets:
                _cg = _cp.get("geometry") or _cp.get("polygon_d96")
                _cs = _cp.get("mean_score")
                if _cg is not None and _cs is not None:
                    try:
                        if poly.intersects(_cg):
                            mcda_mean = float(_cs)
                            mcda_min = float(_cp.get("min_score", _cs))
                            break
                    except Exception:
                        pass
        dist_roads_m, _, _ = _zonal_stats_in_poly(arr_roads, poly, mg)
        dist_svc_m, _, _ = _zonal_stats_in_poly(arr_svc, poly, mg)
        dist_bu_m, _, _ = _zonal_stats_in_poly(arr_builtup, poly, mg)

        # Separately evaluate usable part for partially suitable parcels!
        if is_partial_usable and usable_poly is not None:
            u_slope_mean, _, _ = _zonal_stats_in_poly(arr_slope, usable_poly, mg)
            u_mcda_mean, _, _ = _zonal_stats_in_poly(arr_mcda, usable_poly, mg)
            if u_mcda_mean is None and arr_mcda_raw is not None:
                u_mcda_mean, _, _ = _zonal_stats_in_poly(arr_mcda_raw, usable_poly, mg)
            if u_mcda_mean is None:
                u_mcda_mean = mcda_mean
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

        # 4b. Geometric buildability check (NEVER mark a parcel suitable purely by area!)
        buildability_res: dict[str, Any] | None = None
        is_buildable_geom = True
        if check_buildability and req.building_purpose == "enostanovanjska_hisa" and is_mode1_eligible:
            buildability_res = check_parcel_buildability(
                poly,
                spatial_bundle,
                house_width_m=req.house_width_m,
                house_length_m=req.house_length_m,
                house_floors=req.house_floors,
                min_setback_m=req.min_setback_m,
                min_garden_m2=req.min_garden_m2,
                app_mode=app_mode,
                building_typology=building_typology,
                opn_gdf=opn_gdf,
                precomputed_isect=isect,
                angle_step_deg=15,
            )
            is_buildable_geom = bool(buildability_res.get("is_buildable", False))
            if not is_buildable_geom:
                for rej in buildability_res.get("rejection_reasons_sl") or []:
                    req_failures.append(rej)

        meets_all_reqs = is_mode1_eligible and is_buildable_geom and (len(req_failures) == 0)

        # Composite ranking score [0..100]
        base_mcda = float(u_mcda_mean) if u_mcda_mean is not None else (float(mcda_mean) if mcda_mean is not None else 55.0)
        slope_sc = max(0.0, min(100.0, 100.0 - max(0.0, float(eff_slope or 0.0) - 4.0) * 4.5))
        solar_sc = max(0.0, min(100.0, float(eff_solar if eff_solar is not None else 60.0)))
        rank_score = round(0.45 * base_mcda + 0.25 * shape_sc + 0.15 * slope_sc + 0.15 * solar_sc, 1)

        _ko_n_s = str(row["ko_name"] or "").strip()
        _ko_c_s = str(row["ko_code"] or "").strip()
        _has_ko_n = bool(_ko_n_s) and _ko_n_s != "Ni podatka"
        _has_ko_c = bool(_ko_c_s) and _ko_c_s != "Ni podatka"
        if _has_ko_n and _has_ko_c and _ko_n_s != _ko_c_s:
            _ko_disp = f"{_ko_n_s} ({_ko_c_s})"
        elif _has_ko_n:
            _ko_disp = _ko_n_s
        elif _has_ko_c:
            _ko_disp = f"K.O. {_ko_c_s}"
        else:
            _ko_disp = "Ni podatka"
        _p_disp_name = (
            f"Parc. {row['parcel_number']} ({_ko_disp if _ko_disp.startswith('K.O.') else 'K.O. ' + _ko_disp})"
            if _ko_disp != "Ni podatka"
            else f"Parc. {row['parcel_number']}"
        )

        records.append(
            {
                "parcel_id": str(row["parcel_id"]),
                "parcel_number": str(row["parcel_number"]),
                "ko_code": _ko_c_s or "Ni podatka",
                "ko_name": _ko_n_s if _has_ko_n else (f"K.O. {_ko_c_s}" if _has_ko_c else "Ni podatka"),
                "ko_display": _ko_disp,
                "name": _p_disp_name,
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
                "is_buildable_geom": is_buildable_geom,
                "buildability": buildability_res,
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

    # Sort: Mode 1 eligible first, then geometrically buildable, then requirements met, then highest rank_score
    records.sort(
        key=lambda r: (
            0 if r["is_mode1_eligible"] else 1,
            0 if r["is_buildable_geom"] else 1,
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
        bld_r = r.get("buildability")
        if bld_r is not None:
            bld_txt = bld_r.get("status_sl", "—")
        elif not r["is_mode1_eligible"]:
            bld_txt = "🚫 Izključeno (OPN)"
        else:
            bld_txt = "—"
        df_rows.append(
            {
                "Rang": rk if r["is_mode1_eligible"] else None,
                "Parcela": r["parcel_number"],
                "K.O.": r.get("ko_display") or (f"K.O. {r['ko_code']}" if (r["ko_name"] == "Ni podatka" and r["ko_code"] != "Ni podatka") else r["ko_name"]),
                "Status OPN": r["legal_status_sl"],
                "Površina [m²]": r["total_area_m2"],
                "Uporabna [m²]": r["usable_area_m2"],
                "Delež grad. [%]": r["buildable_share_pct"],
                "Umestitev hiše": bld_txt,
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


# ---------------------------------------------------------------------------
# 6. Geometric Buildability Check (EPSG:3794 Setback + Exclusions + Fit)
# ---------------------------------------------------------------------------
def _extract_pip_setback_m(isect: dict[str, Any] | None) -> float:
    """Extract strictest setback [m] from OPN/PIP intersection rule if available."""
    if not isinstance(isect, dict):
        return 0.0
    candidates: list[float] = []
    for src in (
        isect.get("pip"),
        (isect.get("primary_zone_rule") or {}).get("pip") if isinstance(isect.get("primary_zone_rule"), dict) else None,
        isect.get("primary_zone_rule"),
    ):
        if isinstance(src, dict):
            for k in ("odmik_meja_m", "min_setback_m", "odmik_od_meje_m", "setback_m"):
                v = src.get(k)
                if v is not None:
                    try:
                        candidates.append(float(v))
                    except Exception:
                        pass
    return max(candidates) if candidates else 0.0


def _extract_pip_fz_fzp(isect: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Extract PIP max FZ and min FZP if available."""
    max_fz: float | None = None
    min_fzp: float | None = None
    if not isinstance(isect, dict):
        return None, None
    for src in (
        isect.get("pip"),
        (isect.get("primary_zone_rule") or {}).get("pip") if isinstance(isect.get("primary_zone_rule"), dict) else None,
    ):
        if isinstance(src, dict):
            for k in ("max_fz", "fz_max", "faktor_zazidanosti"):
                if src.get(k) is not None and max_fz is None:
                    try:
                        max_fz = float(src[k])
                    except Exception:
                        pass
            for k in ("min_fzp", "fzp_min", "faktor_zelenih_povrsin"):
                if src.get(k) is not None and min_fzp is None:
                    try:
                        min_fzp = float(src[k])
                    except Exception:
                        pass
    return max_fz, min_fzp


def check_parcel_buildability(
    parcel_poly_d96: Polygon | MultiPolygon,
    spatial_bundle: dict[str, Any],
    *,
    house_width_m: float = 12.0,
    house_length_m: float = 10.0,
    house_floors: int = 2,
    min_setback_m: float = 4.0,
    min_garden_m2: float = 150.0,
    required_parking_spaces: int = 2,
    app_mode: str = "compliant",
    building_typology: str = "A",
    opn_gdf: Any = None,
    precomputed_isect: dict[str, Any] | None = None,
    angle_step_deg: int = 10,
) -> dict[str, Any]:
    """Perform strict geometric buildability verification on a real parcel polygon in EPSG:3794.

    Steps:
    1. Apply inward negative buffer (``max(min_setback_m, pip_setback_m)``) to the actual parcel boundary.
    2. Subtract all non-buildable / excluded intersection zones (OPN, existing buildings, roads, hazards).
    3. Test whether the exact requested house rectangle (``house_width_m × house_length_m``) fits
       completely inside the remaining buildable polygon across multiple positions and orientations
       (0°–170° in ``angle_step_deg`` steps).
    4. Check driveway access feasibility, required parking spaces (default 2 PM = 30 m²),
       and minimum garden/green area (``min_garden_m2``).
    5. Select the optimal position & orientation balancing terrain slope, solar orientation, and cut/fill.

    Never marks a parcel suitable purely by area — rejects narrow, irregular/L-shaped, or bisected parcels
    where the house cannot geometrically fit.
    """
    poly = _clean_polygon(parcel_poly_d96)
    hw = max(4.0, float(house_width_m))
    hl = max(4.0, float(house_length_m))
    footprint_m2 = round(hw * hl, 1)
    parking_spaces = max(1, int(required_parking_spaces))
    parking_area_m2 = round(parking_spaces * 15.0, 1)

    if poly is None:
        return {
            "is_buildable": False,
            "house_fits_geometrically": False,
            "status_sl": "🚫 Neveljavna geometrija",
            "rejection_reasons_sl": ["Neveljavna ali prazna geometrija parcele."],
            "warnings_sl": [],
            "effective_setback_m": float(min_setback_m),
            "pip_setback_m": 0.0,
            "parcel_area_m2": 0.0,
            "usable_area_m2": 0.0,
            "buildable_envelope_d96": None,
            "buildable_envelope_area_m2": 0.0,
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "mean_pad_slope_deg": None,
            "solar_orient_score": None,
            "driveway_route": None,
            "driveway_feasible": False,
            "driveway_status_sl": "Ni relevantno",
            "parking_spaces": parking_spaces,
            "parking_area_m2": parking_area_m2,
            "parking_feasible": False,
            "remaining_garden_m2": 0.0,
            "garden_feasible": False,
            "remaining_usable_area_m2": 0.0,
        }

    total_area_m2 = round(float(poly.area), 1)
    isect = precomputed_isect
    if isect is None:
        isect = intersect_polygon_with_permissibility(
            poly,
            spatial_bundle,
            building_typology=building_typology,
            opn_gdf=opn_gdf,
            min_setback_m=float(min_setback_m),
        )

    pip_sb = _extract_pip_setback_m(isect)
    eff_setback = round(max(float(min_setback_m), pip_sb), 2)
    pip_max_fz, pip_min_fzp = _extract_pip_fz_fzp(isect)

    # 1. Determine usable base polygon after subtracting non-buildable / excluded zones
    if app_mode == "compliant":
        if not bool(isect.get("can_generate_mode1", False)):
            reason = str(isect.get("block_reason_sl") or "Parcela v Načinu 1 ni v dopustni zeleni coni OPN.")
            return {
                "is_buildable": False,
                "house_fits_geometrically": False,
                "status_sl": "🚫 Pravna / OPN izključitev",
                "rejection_reasons_sl": [reason],
                "warnings_sl": [],
                "effective_setback_m": eff_setback,
                "pip_setback_m": pip_sb,
                "parcel_area_m2": total_area_m2,
                "usable_area_m2": 0.0,
                "buildable_envelope_d96": None,
                "buildable_envelope_area_m2": 0.0,
                "house_poly_d96": None,
                "house_poly_wgs84": None,
                "orientation_deg": None,
                "pad_z_m": None,
                "cut_m3": None,
                "fill_m3": None,
                "total_earthworks_m3": None,
                "max_cut_depth_m": None,
                "mean_pad_slope_deg": None,
                "solar_orient_score": None,
                "driveway_route": None,
                "driveway_feasible": False,
                "driveway_status_sl": "Ni relevantno",
                "parking_spaces": parking_spaces,
                "parking_area_m2": parking_area_m2,
                "parking_feasible": False,
                "remaining_garden_m2": 0.0,
                "garden_feasible": False,
                "remaining_usable_area_m2": 0.0,
            }
        usable_base = _clean_polygon(isect.get("buildable_zelena_poly_d96") or isect.get("zelena_geom_d96"))
        # Explicitly subtract any non-buildable intersection polygons (RDEČA / RUMENA / SIVA)
        excl_parts = [
            _clean_polygon(isect.get(k))
            for k in ("rdeca_geom_d96", "rumena_geom_d96", "siva_geom_d96")
        ]
        excl_parts = [g for g in excl_parts if g is not None]
        if usable_base is not None and excl_parts:
            usable_base = _clean_polygon(usable_base.difference(unary_union(excl_parts)))
    else:
        usable_base = poly

    if usable_base is None:
        return {
            "is_buildable": False,
            "house_fits_geometrically": False,
            "status_sl": "🚫 Ni uporabnega poligona",
            "rejection_reasons_sl": ["Po odštetju omejitev in izključitev na parceli ne ostane uporabno gradbeno zemljišče."],
            "warnings_sl": [],
            "effective_setback_m": eff_setback,
            "pip_setback_m": pip_sb,
            "parcel_area_m2": total_area_m2,
            "usable_area_m2": 0.0,
            "buildable_envelope_d96": None,
            "buildable_envelope_area_m2": 0.0,
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "mean_pad_slope_deg": None,
            "solar_orient_score": None,
            "driveway_route": None,
            "driveway_feasible": False,
            "driveway_status_sl": "Ni relevantno",
            "parking_spaces": parking_spaces,
            "parking_area_m2": parking_area_m2,
            "parking_feasible": False,
            "remaining_garden_m2": 0.0,
            "garden_feasible": False,
            "remaining_usable_area_m2": 0.0,
        }

    usable_area_m2 = round(float(usable_base.area), 1)

    # 2. Apply inward negative buffer to actual parcel boundary, then intersect with usable_base
    # (respects setbacks from parcel boundaries AND removes excluded zones cleanly!)
    parcel_inset = _clean_polygon(poly.buffer(-eff_setback))
    if parcel_inset is not None:
        envelope = _clean_polygon(parcel_inset.intersection(usable_base))
    else:
        envelope = None

    envelope_area_m2 = round(float(envelope.area), 1) if envelope is not None else 0.0
    if envelope is None or envelope_area_m2 < footprint_m2 * 0.98:
        sb_note = f"{eff_setback:.1f} m (PIP {pip_sb:.1f} m)" if pip_sb > float(min_setback_m) else f"{eff_setback:.1f} m"
        return {
            "is_buildable": False,
            "house_fits_geometrically": False,
            "status_sl": "🚫 Preozko / premajhno gradbeno polje",
            "rejection_reasons_sl": [
                f"Po odmiku {sb_note} in odštetju izključitev je preostalo gradbeno polje "
                f"({envelope_area_m2:.0f} m²) premajhno ali preozko za hišo {hw:.0f} × {hl:.0f} m ({footprint_m2:.0f} m²)."
            ],
            "warnings_sl": [],
            "effective_setback_m": eff_setback,
            "pip_setback_m": pip_sb,
            "parcel_area_m2": total_area_m2,
            "usable_area_m2": usable_area_m2,
            "buildable_envelope_d96": envelope,
            "buildable_envelope_area_m2": envelope_area_m2,
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "mean_pad_slope_deg": None,
            "solar_orient_score": None,
            "driveway_route": None,
            "driveway_feasible": False,
            "driveway_status_sl": "Ni relevantno",
            "parking_spaces": parking_spaces,
            "parking_area_m2": parking_area_m2,
            "parking_feasible": False,
            "remaining_garden_m2": round(max(0.0, usable_area_m2), 1),
            "garden_feasible": False,
            "remaining_usable_area_m2": usable_area_m2,
        }

    # 3. Search optimal placement & orientation (0°–170° in angle_step_deg steps) inside buildable envelope
    mg = spatial_bundle["master_grid"]
    rasters = spatial_bundle.get("rasters") or {}
    elev_arr = np.asarray(rasters["elevation_m"].values, dtype=np.float32) if rasters.get("elevation_m") is not None else np.zeros((2, 2), dtype=np.float32)
    slope_arr = np.asarray(rasters["slope_deg"].values, dtype=np.float32) if rasters.get("slope_deg") is not None else None
    interp, fallback_z = _build_dem_interpolator(elev_arr, mg)

    candidate_pts: list[tuple[float, float]] = []
    sub_polys = list(envelope.geoms) if envelope.geom_type == "MultiPolygon" else [envelope]
    sub_polys.sort(key=lambda g: g.area, reverse=True)
    for sp in sub_polys[:4]:
        if float(sp.area) < footprint_m2 * 0.98:
            continue
        for pt in (sp.centroid, sp.representative_point()):
            if sp.contains(pt):
                candidate_pts.append((float(pt.x), float(pt.y)))
        # Inner core centers (crucial for L-shaped and irregular polygons!)
        for frac in (0.25, 0.42):
            core = _clean_polygon(sp.buffer(-min(hw, hl) * frac))
            if core is not None:
                c_parts = list(core.geoms) if core.geom_type == "MultiPolygon" else [core]
                for cp in c_parts[:3]:
                    rp = cp.representative_point()
                    candidate_pts.append((float(rp.x), float(rp.y)))
                    cc = cp.centroid
                    if cp.contains(cc):
                        candidate_pts.append((float(cc.x), float(cc.y)))
        minx, miny, maxx, maxy = sp.bounds
        nx = max(4, min(9, int((maxx - minx) / 3.5) + 1))
        ny = max(4, min(9, int((maxy - miny) / 3.5) + 1))
        for gx in np.linspace(minx + 0.5, maxx - 0.5, nx):
            for gy in np.linspace(miny + 0.5, maxy - 0.5, ny):
                if sp.contains(Point(float(gx), float(gy))):
                    candidate_pts.append((float(gx), float(gy)))

    dedup_pts: list[tuple[float, float]] = []
    for px, py in candidate_pts:
        if all(math.hypot(px - qx, py - qy) >= 1.5 for qx, qy in dedup_pts):
            dedup_pts.append((px, py))

    step = max(5, min(30, int(angle_step_deg)))
    angles = list(range(0, 180, step))
    base_rect = box(-0.5 * hw, -0.5 * hl, 0.5 * hw, 0.5 * hl)
    env_tol = envelope.buffer(0.05)

    best_choice: dict[str, Any] | None = None
    best_obj = -1e12

    for px, py in dedup_pts:
        for ang in angles:
            rot_rect = shapely_rotate(base_rect, float(ang), origin=(0.0, 0.0), use_radians=False)
            cand_poly = shapely_translate(rot_rect, xoff=px, yoff=py)
            if not env_tol.contains(cand_poly):
                continue

            ew = _compute_pad_earthworks(cand_poly, interp, fallback_z, pad_strategy="balanced")
            # Local slope under footprint
            pad_sl = _zonal_stats_in_poly(slope_arr, cand_poly, mg)[0] if slope_arr is not None else 0.0
            pad_sl_v = float(pad_sl) if pad_sl is not None else 0.0
            # Solar orientation: 0° = long edge E-W (South main facade = 100)
            dev_ew = min(ang, 180 - ang)
            orient_sc = 100.0 - (dev_ew / 90.0) * 30.0
            # Objective balances solar gain, cut/fill earthworks, retaining wall depth, and terrain slope
            ew_pen = ew["total_earthworks_m3"] * 0.35 + max(0.0, ew["max_cut_depth_m"] - 1.0) * 80.0
            sl_pen = max(0.0, pad_sl_v - 4.0) * 2.5
            obj = orient_sc - ew_pen - sl_pen
            if obj > best_obj:
                best_obj = obj
                best_choice = {
                    "poly_d96": cand_poly,
                    "orientation_deg": float(ang),
                    "orient_score": round(orient_sc, 1),
                    "mean_pad_slope_deg": round(pad_sl_v, 1),
                    **ew,
                }

    if best_choice is None:
        return {
            "is_buildable": False,
            "house_fits_geometrically": False,
            "status_sl": "🚫 Hiša se geometrijsko ne prilega",
            "rejection_reasons_sl": [
                f"Zaradi oblike parcele (ozka, L-oblika ali razdeljena z omejitvami) hiše "
                f"{hw:.0f} × {hl:.0f} m pri odmiku {eff_setback:.1f} m ni mogoče v celoti umestiti v gradbeno polje."
            ],
            "warnings_sl": [],
            "effective_setback_m": eff_setback,
            "pip_setback_m": pip_sb,
            "parcel_area_m2": total_area_m2,
            "usable_area_m2": usable_area_m2,
            "buildable_envelope_d96": envelope,
            "buildable_envelope_area_m2": envelope_area_m2,
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "mean_pad_slope_deg": None,
            "solar_orient_score": None,
            "driveway_route": None,
            "driveway_feasible": False,
            "driveway_status_sl": "Ni relevantno",
            "parking_spaces": parking_spaces,
            "parking_area_m2": parking_area_m2,
            "parking_feasible": False,
            "remaining_garden_m2": round(max(0.0, usable_area_m2), 1),
            "garden_feasible": False,
            "remaining_usable_area_m2": usable_area_m2,
        }

    # 4. Check driveway access, parking spaces (PM), minimum garden area, and PIP FZ/FZP
    house_poly: Polygon = best_choice["poly_d96"]
    hc = house_poly.centroid
    warnings_sl: list[str] = []
    rejection_reasons_sl: list[str] = []

    driveway_route = compute_driveway_route((float(hc.x), float(hc.y)), spatial_bundle)
    if driveway_route.get("status") == "ok":
        max_dr_sl = float(driveway_route.get("max_slope_pct") or 0.0)
        dr_len = float(driveway_route.get("route_length_m") or 0.0)
        driveway_feasible = max_dr_sl <= 18.0
        if max_dr_sl > 18.0:
            driveway_status_sl = f"Neugoden dovoz ({dr_len:.0f} m, naklon {max_dr_sl:.1f} % > 18 %)"
            warnings_sl.append(f"Zelo strm dovoz ({max_dr_sl:.1f} %) — potrebna prilagoditev trase ali vkop.")
        elif max_dr_sl > 12.0:
            driveway_status_sl = f"Pogojno strm dovoz ({dr_len:.0f} m, maks. {max_dr_sl:.1f} %)"
            warnings_sl.append(f"Strm zimski dovoz ({max_dr_sl:.1f} % > 12 %).")
        else:
            driveway_status_sl = f"Izvedljiv ({dr_len:.0f} m, maks. {max_dr_sl:.1f} %)"
    else:
        driveway_feasible = True  # Unknown OSM is not a geometric rejection, but clearly noted!
        driveway_status_sl = "Ni podatka (OSM cestno omrežje ni dosegljivo)"
        warnings_sl.append("Dostopa do javne ceste ni bilo mogoče preveriti (OSM nedosegljiv).")

    # On-parcel driveway apron area (~3.5 m wide from house edge to nearest parcel boundary)
    try:
        dist_to_boundary = max(eff_setback, float(house_poly.distance(poly.boundary)))
    except Exception:
        dist_to_boundary = eff_setback
    apron_area_m2 = round(min(70.0, max(16.0, dist_to_boundary * 3.2)), 1)

    remaining_usable_after_house = max(0.0, usable_area_m2 - footprint_m2)
    parking_feasible = (remaining_usable_after_house >= parking_area_m2 + 12.0) and (
        (total_area_m2 - footprint_m2) >= parking_area_m2 + apron_area_m2
    )
    if not parking_feasible:
        rejection_reasons_sl.append(
            f"Premalo prostora za {parking_spaces} PM ({parking_area_m2:.0f} m²) in dovozni plato ({apron_area_m2:.0f} m²)."
        )

    remaining_garden_m2 = round(max(0.0, remaining_usable_after_house - parking_area_m2 - apron_area_m2), 1)
    garden_feasible = remaining_garden_m2 >= float(min_garden_m2)
    if not garden_feasible:
        rejection_reasons_sl.append(
            f"Preostali vrt / zelena površina ({remaining_garden_m2:.0f} m²) je manjša od zahtevane ({float(min_garden_m2):.0f} m²)."
        )

    achieved_fz = round(footprint_m2 / max(1.0, total_area_m2), 3)
    achieved_fzp = round(remaining_garden_m2 / max(1.0, total_area_m2), 3)
    if pip_max_fz is not None and achieved_fz > pip_max_fz:
        warnings_sl.append(f"Faktor zazidanosti FZ ({achieved_fz:.2f}) presega omejitev PIP ({pip_max_fz:.2f}).")
    if pip_min_fzp is not None and achieved_fzp < pip_min_fzp:
        warnings_sl.append(f"Delež zelenih površin FZP ({achieved_fzp:.2f}) je pod mejo PIP ({pip_min_fzp:.2f}).")

    is_buildable = bool(parking_feasible and garden_feasible and len(rejection_reasons_sl) == 0)

    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    house_wgs = shapely_mapping(shapely_transform(to_wgs, house_poly))

    if is_buildable:
        status_sl = f"✅ Izvedljivo ({hw:.0f}×{hl:.0f} m, {best_choice['orientation_deg']:.0f}°, vrt {remaining_garden_m2:.0f} m²)"
    else:
        status_sl = "⚠️ Hiša se prilega, a manjka vrt/PM"

    return {
        "is_buildable": is_buildable,
        "house_fits_geometrically": True,
        "status_sl": status_sl,
        "rejection_reasons_sl": rejection_reasons_sl,
        "warnings_sl": warnings_sl,
        "effective_setback_m": eff_setback,
        "pip_setback_m": pip_sb,
        "parcel_area_m2": total_area_m2,
        "usable_area_m2": usable_area_m2,
        "buildable_envelope_d96": envelope,
        "buildable_envelope_area_m2": envelope_area_m2,
        "house_poly_d96": house_poly,
        "house_poly_wgs84": house_wgs,
        "orientation_deg": best_choice["orientation_deg"],
        "pad_z_m": best_choice["pad_z_m"],
        "cut_m3": best_choice["cut_m3"],
        "fill_m3": best_choice["fill_m3"],
        "total_earthworks_m3": best_choice["total_earthworks_m3"],
        "max_cut_depth_m": best_choice["max_cut_depth_m"],
        "mean_pad_slope_deg": best_choice["mean_pad_slope_deg"],
        "solar_orient_score": best_choice["orient_score"],
        "driveway_route": driveway_route,
        "driveway_feasible": driveway_feasible,
        "driveway_status_sl": driveway_status_sl,
        "parking_spaces": parking_spaces,
        "parking_area_m2": parking_area_m2,
        "parking_feasible": parking_feasible,
        "apron_area_m2": apron_area_m2,
        "remaining_garden_m2": remaining_garden_m2,
        "garden_feasible": garden_feasible,
        "remaining_usable_area_m2": round(remaining_usable_after_house, 1),
        "achieved_fz": achieved_fz,
        "achieved_fzp": achieved_fzp,
    }


# ---------------------------------------------------------------------------
# 7. 3D Analysis & Re-Ranking of Top 5 Real Cadastral Parcels + Financial Link
# ---------------------------------------------------------------------------
def rerank_top_cadastral_parcels_3d(
    cadastral_analysis: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    top_n: int = 5,
    weights: dict[str, float] | None = None,
    preset_key: str = "uravnotezena_izbira",
    house_spec: HouseSpec | dict[str, Any] | None = None,
    parcel_prices: dict[str, dict[str, Any]] | None = None,
    unit_assumptions: dict[str, Any] | None = None,
    app_mode: str = "compliant",
    building_typology: str = "A",
    opn_gdf: Any = None,
) -> dict[str, Any]:
    """Run identical-house 3D placement, solstice solar, shading, driveway & cost re-ranking on Top N real parcels.

    CRITICAL: Unknown purchase prices are NEVER invented or treated as 0 € — they remain ``None``
    (displayed as ``"Ni podatka"``) and are excluded from total purchase cost comparisons unless entered by the user.
    """
    reqs = cadastral_analysis.get("requirements") or {}
    if house_spec is None:
        hs = HouseSpec(
            width_m=float(reqs.get("house_width_m", 12.0)),
            length_m=float(reqs.get("house_length_m", 10.0)),
            floors=int(reqs.get("house_floors", 2)),
            setback_m=float(reqs.get("min_setback_m", 4.0)),
        ).sanitized()
    elif isinstance(house_spec, HouseSpec):
        hs = house_spec.sanitized()
    else:
        hs = HouseSpec(**{k: v for k, v in house_spec.items() if k in HouseSpec.__dataclass_fields__}).sanitized()

    # Select top_n real parcels (strictly ZELENA in Mode 1)
    recs_primary = list(cadastral_analysis.get("recommended_records") or [])
    recs_fallback = list(cadastral_analysis.get("recommended_relaxed_records") or [])
    recs_all = list(cadastral_analysis.get("records") or [])

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    pool = recs_primary + recs_fallback if app_mode == "compliant" else recs_primary + recs_all
    for r in pool:
        pid = str(r.get("parcel_id") or r.get("parcel_number"))
        if pid in seen_ids:
            continue
        if app_mode == "compliant" and r.get("legal_class") != "ZELENA":
            continue
        seen_ids.add(pid)
        selected.append(r)
        if len(selected) >= max(1, int(top_n)):
            break

    if not selected:
        return {
            "status": "empty",
            "message_sl": (
                "V Načinu 1 ni nobene dopustne (ZELENE) katastrske parcele za 3D prerazvrstitev."
                if app_mode == "compliant"
                else "Ni naloženih parcel za 3D prerazvrstitev."
            ),
            "top_count": 0,
            "comparison_result": None,
            "summary_2d_vs_3d_df": pd.DataFrame(),
            "financial_df": pd.DataFrame(),
            "selected_parcels": [],
        }

    price_map = parcel_prices or {}
    parcels_payload: list[dict[str, Any]] = []
    meta_by_name: dict[str, dict[str, Any]] = {}
    for r in selected:
        pid = str(r["parcel_id"])
        pnum = str(r["parcel_number"])
        pname = str(r["name"])
        p_cfg = price_map.get(pid) or price_map.get(pnum) or price_map.get(pname) or {}
        ask_tot = p_cfg.get("asking_price_eur")
        if ask_tot is None:
            ask_tot = r.get("asking_price_eur")
        ask_m2 = p_cfg.get("price_per_m2_eur")
        p_mode = str(p_cfg.get("price_mode") or ("per_m2" if (ask_m2 is not None and ask_tot is None) else "total"))

        parcels_payload.append(
            {
                "id": pid,
                "parcel_id": pid,
                "parcel_number": pnum,
                "ko_name": r.get("ko_name", "Ni podatka"),
                "name": pname,
                "polygon_d96": r["polygon_d96"],
                "asking_price_eur": float(ask_tot) if (ask_tot is not None and float(ask_tot) > 0) else None,
                "price_per_m2_eur": float(ask_m2) if (ask_m2 is not None and float(ask_m2) > 0) else None,
                "price_mode": p_mode,
                "manual_road_distance_m": p_cfg.get("manual_road_distance_m"),
                "manual_driveway_eur": p_cfg.get("manual_driveway_eur"),
                "manual_utilities_eur": p_cfg.get("manual_utilities_eur"),
            }
        )
        meta_by_name[pname] = r

    comp = compare_parcels_2d_vs_3d(
        parcels_payload,
        spatial_bundle,
        weights=weights,
        preset_key=preset_key,
        house_spec=hs,
        unit_assumptions=unit_assumptions,
        app_mode=app_mode,
        building_typology=building_typology,
        opn_gdf=opn_gdf,
    )

    # Enrich every parcel with strict buildability + explicit Slovenian 2D vs 3D summary & financial breakdown
    rows_2d3d: list[dict[str, Any]] = []
    rows_fin: list[dict[str, Any]] = []
    min_garden = float(reqs.get("min_garden_m2", 150.0))

    seen_r2: set[int] = set()
    seq_r2_fallback = 0
    for rec in comp["parcels_ordered_3d"]:
        meta = meta_by_name.get(rec["name"]) or {}
        p3 = rec["placement_3d"]
        c3 = rec["cost_3d"]["base"]
        sol = p3.get("solstice") or {}
        dr = rec.get("driveway_route") or {}
        bld = meta.get("buildability") or check_parcel_buildability(
            rec["polygon_d96"],
            spatial_bundle,
            house_width_m=hs.width_m,
            house_length_m=hs.length_m,
            house_floors=hs.floors,
            min_setback_m=hs.setback_m,
            min_garden_m2=min_garden,
            app_mode=app_mode,
            building_typology=building_typology,
            opn_gdf=opn_gdf,
            precomputed_isect=rec.get("intersection"),
            angle_step_deg=15,
        )
        rec["parcel_id"] = meta.get("parcel_id", rec["name"])
        rec["parcel_number"] = meta.get("parcel_number", rec["name"])
        rec["ko_name"] = meta.get("ko_name", "Ni podatka")
        rec["buildability"] = bld

        r2 = rec.get("rank_2d")
        if r2 is not None:
            r2_int = int(r2)
            if r2_int in seen_r2:
                seq_r2_fallback = max(seq_r2_fallback + 1, max(seen_r2) + 1)
                r2_int = seq_r2_fallback
            seen_r2.add(r2_int)
            r2_txt = f"#{r2_int}"
        else:
            r2_txt = "—"
        r3 = rec.get("rank_3d")
        delta = rec.get("rank_delta")
        delta_txt = (f"+{delta}" if delta > 0 else str(delta)) if delta is not None else "—"

        sc2_v = rec.get("score_2d")
        sc3_v = rec.get("score_3d") if rec.get("eligible_3d") else None
        sc2_txt = f"{float(sc2_v):.1f}" if (sc2_v is not None and np.isfinite(float(sc2_v))) else "—"
        sc3_txt = f"{float(sc3_v):.1f}" if (sc3_v is not None and np.isfinite(float(sc3_v))) else "—"

        dr_txt = (
            f"{dr['route_length_m']:.0f} m (maks. {dr['max_slope_pct']:.1f} %)"
            if (dr.get("status") == "ok" and dr.get("route_length_m") is not None)
            else "Ni podatka (OSM)"
        )
        rows_2d3d.append(
            {
                "Parcela": rec["name"],
                "Rang 2D": r2_txt,
                "Rang 3D": f"#{r3}" if r3 is not None else "Ni mogoče umestiti",
                "Δ rang": delta_txt,
                "Ocena 2D": sc2_txt,
                "Ocena 3D": sc3_txt,
                "Zazidljivost": p3["fit_status_sl"],
                "Izkop / nasip [m³]": (
                    f"{p3['cut_m3']:.0f} / {p3['fill_m3']:.0f}" if p3["fits"] else "—"
                ),
                "Podporni zid": p3.get("retaining_wall_risk_sl", "—"),
                "Dovoz (dolž. / naklon)": dr_txt,
                "Sonce 21.12. / 21.6. [h]": (
                    f"{sol['winter_sun_hours']:.1f} / {sol['summer_sun_hours']:.1f}"
                    if (p3["fits"] and sol.get("winter_sun_hours") is not None)
                    else "—"
                ),
                "Nezasenčenost [%]": f"{float(p3['daily_unshaded_pct']):.0f} %" if (p3["fits"] and p3.get("daily_unshaded_pct") is not None) else "—",
                "Uporabni vrt [m²]": p3.get("usable_garden_m2") if p3["fits"] else 0.0,
                "Priprava zemljišča [€]": fmt_eur(c3["prep_cost_eur"]) if c3["prep_cost_eur"] is not None else "Ni podatka",
                "Razlaga spremembe": rec["change_reason_sl"],
            }
        )

        # Financial table — NEVER show 0 € for unknown asking price!
        ask_p = c3.get("purchase_price_eur")
        tot_p = c3.get("total_cost_eur") if ask_p is not None else None
        ew_sum = (
            (float(c3["earthworks_cut_fill_eur"] or 0.0) + float(c3["soil_balance_haulage_eur"] or 0.0))
            if c3.get("earthworks_cut_fill_eur") is not None
            else None
        )
        rows_fin.append(
            {
                "Parcela": rec["name"],
                "Nakupna cena": fmt_eur(ask_p) if ask_p is not None else "Ni podatka",
                "Izkop in nasip (+ odvoz)": fmt_eur(ew_sum) if ew_sum is not None else "Ni podatka",
                "Podporni zid": fmt_eur(c3["retaining_wall_eur"]) if c3.get("retaining_wall_eur") is not None else "Ni podatka",
                "Dovoz": fmt_eur(c3["driveway_eur"]) if c3.get("driveway_eur") is not None else "Ni podatka",
                "Komunalni priključki": fmt_eur(c3["utilities_eur"]) if c3.get("utilities_eur") is not None else "Ni podatka",
                "Skupaj priprava": fmt_eur(c3["prep_cost_eur"]) if c3.get("prep_cost_eur") is not None else "Ni podatka",
                "Skupni stroški (nakup + priprava)": fmt_eur(tot_p) if tot_p is not None else "Ni podatka (manjka nakupna cena)",
                "Vključeno v primerjavo nakupne cene": "✅ Da" if ask_p is not None else "⚪ Ne (cena ni vnesena)",
            }
        )

    return {
        "status": "ok",
        "message_sl": f"Izvedena 3D analiza in prerazvrstitev za {len(selected)} dejanskih katastrskih parcel z enako hišo ({hs.width_m:.0f} × {hs.length_m:.0f} m).",
        "top_count": len(selected),
        "comparison_result": comp,
        "summary_2d_vs_3d_df": pd.DataFrame(rows_2d3d),
        "financial_df": pd.DataFrame(rows_fin),
        "cost_basis_sl": comp.get("cost_basis_sl", ""),
        "selected_parcels": selected,
    }


# ---------------------------------------------------------------------------
# 8. Adjacent Parcel Clustering for Residential Settlements (Concepts A/B/C)
# ---------------------------------------------------------------------------
def cluster_adjacent_parcels_for_settlement(
    cadastral_analysis: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    app_mode: str = "compliant",
    mcda_result: dict[str, Any] | None = None,
    adjacency_tolerance_m: float = 2.0,
    min_cluster_area_m2: float = 2000.0,
    min_parcels_in_cluster: int = 2,
    max_clusters: int = 5,
    run_abc_concepts: bool = True,
) -> dict[str, Any]:
    """Group adjacent/touching buildable cadastral parcels into residential settlement development clusters.

    For each cluster computes: total area, number of parcels, buildable share, spatial compactness &
    connectivity, internal road network feasibility, and (when ``run_abc_concepts=True``) full 3D
    evaluation of settlement concepts **A (Enodružinske hiše)**, **B (Vrstne hiše)**, and
    **C (Vila bloki)** via ``model_3d.generate_settlement_concepts`` + ``evaluate_settlement_concepts``.

    Always includes an explicit Slovenian legal notice that clustering does NOT assume parcels are for
    sale or can be merged/acquired without formal procedures.
    """
    records = list(cadastral_analysis.get("records") or [])
    if app_mode == "compliant":
        eligible = [r for r in records if r.get("legal_class") == "ZELENA" and float(r.get("usable_area_m2", 0.0)) > 100.0]
    else:
        eligible = [r for r in records if float(r.get("total_area_m2", 0.0)) > 100.0]

    if not eligible:
        return {
            "status": "empty",
            "clusters": [],
            "summary_df": pd.DataFrame(),
            "concepts_comparison_df": pd.DataFrame(),
            "legal_note_sl": SETTLEMENT_CLUSTERING_LEGAL_NOTE_SL,
            "message_sl": (
                "V Načinu 1 ni dovolj zazidljivih (ZELENIH) katastrskih parcel za združevanje v stanovanjsko naselje."
                if app_mode == "compliant"
                else "Ni naloženih parcel za združevanje v razvojne sklope."
            ),
        }

    # Build adjacency graph using GeoPandas sindex + tiny tolerance buffer for cadastral touching edges
    tol = max(0.25, float(adjacency_tolerance_m))
    buf_geoms = [r["polygon_d96"].buffer(tol * 0.5) for r in eligible]
    gdf_tmp = gpd.GeoDataFrame({"idx": list(range(len(eligible)))}, geometry=buf_geoms, crs=EPSG_D96TM)
    sidx = gdf_tmp.sindex

    adj: dict[int, set[int]] = {i: set() for i in range(len(eligible))}
    for i, bg in enumerate(buf_geoms):
        for j in sidx.intersection(bg.bounds):
            if j <= i:
                continue
            try:
                if bg.intersects(buf_geoms[j]):
                    adj[i].add(j)
                    adj[j].add(i)
            except Exception:
                continue

    # Connected components (BFS)
    visited: set[int] = set()
    components: list[list[int]] = []
    for i in range(len(eligible)):
        if i in visited:
            continue
        comp_nodes: list[int] = []
        queue = [i]
        visited.add(i)
        while queue:
            u = queue.pop(0)
            comp_nodes.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        components.append(comp_nodes)

    # Filter components meeting parcel count & area thresholds (fallback to single large parcels if none have >= min_parcels)
    qual_comps = [
        c for c in components
        if len(c) >= int(min_parcels_in_cluster)
        and sum(float(eligible[idx]["total_area_m2"]) for idx in c) >= float(min_cluster_area_m2)
    ]
    if not qual_comps:
        qual_comps = [
            c for c in components
            if sum(float(eligible[idx]["total_area_m2"]) for idx in c) >= float(min_cluster_area_m2)
        ]

    # Sort by usable area descending
    qual_comps.sort(
        key=lambda c: sum(float(eligible[idx]["usable_area_m2"]) for idx in c),
        reverse=True,
    )
    qual_comps = qual_comps[: max(1, int(max_clusters))]

    if not qual_comps:
        return {
            "status": "no_clusters",
            "clusters": [],
            "summary_df": pd.DataFrame(),
            "concepts_comparison_df": pd.DataFrame(),
            "legal_note_sl": SETTLEMENT_CLUSTERING_LEGAL_NOTE_SL,
            "message_sl": (
                f"Nobena skupina sosednjih zazidljivih parcel ne dosega minimalne površine sklopa "
                f"({float(min_cluster_area_m2):,.0f} m²)."
            ),
        }

    clusters_out: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    concept_rows: list[dict[str, Any]] = []
    typology_names = {
        "A": "Zasnova A (Enodružinske hiše)",
        "B": "Zasnova B (Vrstne hiše)",
        "C": "Zasnova C (Vila bloki)",
    }

    for c_i, comp_nodes in enumerate(qual_comps, start=1):
        members = [eligible[idx] for idx in comp_nodes]
        total_area_m2 = round(sum(float(m["total_area_m2"]) for m in members), 1)
        usable_area_m2 = round(sum(float(m["usable_area_m2"]) for m in members), 1)
        buildable_share_pct = round(min(100.0, (usable_area_m2 / max(1.0, total_area_m2)) * 100.0), 1)

        raw_union = unary_union([m["polygon_d96"] for m in members])
        # Close sub-meter digitization slivers between adjacent parcels cleanly
        union_poly = _clean_polygon(raw_union.buffer(0.4).buffer(-0.4)) or _clean_polygon(raw_union)
        usable_parts = [m["usable_poly_d96"] for m in members if m.get("usable_poly_d96") is not None]
        usable_union = _clean_polygon(unary_union(usable_parts)) if usable_parts else union_poly
        if union_poly is None:
            continue

        # Main polygon for shape/road feasibility metrics
        main_poly = max(union_poly.geoms, key=lambda g: g.area) if union_poly.geom_type == "MultiPolygon" else union_poly
        shape_sc, compactness_pp, min_width_m = _shape_score_2d(main_poly, usable_area_m2)

        # Graph connectivity: average shared-border neighbors per parcel
        n_nodes = len(comp_nodes)
        edge_count = sum(len(adj[u].intersection(comp_nodes)) for u in comp_nodes) // 2
        avg_degree = round((2.0 * edge_count) / max(1, n_nodes), 2)
        connectivity_score = round(min(100.0, 45.0 + avg_degree * 22.0 + compactness_pp * 35.0), 1)

        slopes = [float(m["mean_slope_deg"]) for m in members if m.get("mean_slope_deg") is not None]
        mean_slope_deg = round(float(np.mean(slopes)), 1) if slopes else None

        # Road network feasibility: internal access width >= 26 m + external road connection via DEM
        rp = main_poly.representative_point()
        driveway_route = compute_driveway_route((float(rp.x), float(rp.y)), spatial_bundle)
        road_width_ok = min_width_m >= 26.0
        slope_road_ok = (mean_slope_deg is None) or (mean_slope_deg <= 14.0)
        if driveway_route.get("status") == "ok":
            ext_sl = float(driveway_route.get("max_slope_pct") or 0.0)
            ext_len = float(driveway_route.get("route_length_m") or 0.0)
            road_feasible = road_width_ok and slope_road_ok and ext_sl <= 14.0
            road_sl = (
                f"✅ Izvedljivo (širina ~{min_width_m:.0f} m, priključek {ext_len:.0f} m, maks. {ext_sl:.1f} %)"
                if road_feasible
                else f"⚠️ Zahtevnejše (širina ~{min_width_m:.0f} m, priključek {ext_len:.0f} m, naklon {ext_sl:.1f} %)"
            )
        else:
            road_feasible = road_width_ok and slope_road_ok
            road_sl = (
                f"⚠️ Notranja geometrija OK (~{min_width_m:.0f} m), zunanji priključek neznan (OSM nedosegljiv)"
                if road_feasible
                else f"🚫 Preozek/prestrm sklop za interno cestno mrežo (širina ~{min_width_m:.0f} m)"
            )

        # Build site_info & run real 3D Concepts A, B, C via model_3d
        site_info = build_site_info_from_polygon(
            main_poly,
            label=f"Sklop {c_i} ({n_nodes} parcel)",
            is_d96=True,
            rank=c_i,
        )
        # Extract primary PIP rule from first member if available
        primary_pip = None
        for m in members:
            isect_m = m.get("intersection") or {}
            if isinstance(isect_m.get("primary_zone_rule"), dict):
                primary_pip = isect_m["primary_zone_rule"]
                break

        concepts_summary: dict[str, dict[str, Any]] = {}
        gen_bundle = None
        eval_bundle = None
        best_typology: str | None = None

        if run_abc_concepts and site_info is not None:
            try:
                gen_bundle = generate_settlement_concepts(
                    site_info,
                    spatial_bundle,
                    mcda_result=mcda_result,
                    app_mode=app_mode,
                    pip_rule=primary_pip,
                )
                eval_bundle = evaluate_settlement_concepts(gen_bundle, spatial_bundle)
                scores_tbl = eval_bundle.get("evaluations") or {}
                best_sc = -1.0
                for ck in ("A", "B", "C"):
                    c_gen = (gen_bundle.get("concepts") or {}).get(ck) or {}
                    c_ev = scores_tbl.get(ck) or {}
                    is_perm = bool(c_ev.get("is_permissible", not bool(c_gen.get("is_disallowed", False))))
                    bldgs = c_gen.get("buildings") or []
                    n_bldgs = int(c_ev.get("n_buildings", len(bldgs)))
                    units = int(c_ev.get("n_units", sum(int(b.get("units", 1)) for b in bldgs)))
                    fzp = round(float(c_ev.get("fzp_pct", 0.0)), 1)
                    fz_ratio = float(c_ev.get("fz", 0.0))
                    fz_pct = round(fz_ratio * 100.0 if fz_ratio <= 1.05 else fz_ratio, 1)
                    fi = round(float(c_ev.get("fi", 0.0)), 2)
                    ew_m3 = round(float(c_ev.get("total_earthwork_m3", c_ev.get("total_cut_fill_m3", 0.0))), 0)
                    sun_h = round(float(c_ev.get("daily_sun_hours", c_ev.get("direct_sun_hours", 0.0))), 2)
                    ov_sc = round(float(c_ev.get("composite_score", 0.0)), 1)
                    feasible_c = is_perm and (units > 0)
                    if not is_perm:
                        suit_sl = "🚫 Nedopustno (OPN/PIP)"
                    elif units <= 0:
                        suit_sl = "🚫 Premajhen / neustrezen sklop"
                    elif ov_sc >= 60.0:
                        suit_sl = "✅ Primerno"
                    else:
                        suit_sl = "⚠️ Pogojno primerno"

                    concepts_summary[ck] = {
                        "typology_name_sl": typology_names[ck],
                        "suitability_sl": suit_sl,
                        "is_feasible": feasible_c,
                        "housing_units": units,
                        "buildings_count": n_bldgs,
                        "fz_pct": fz_pct,
                        "fi": fi,
                        "fzp_pct": fzp,
                        "earthworks_m3": ew_m3,
                        "daily_sun_hours": sun_h,
                        "overall_score": ov_sc,
                    }
                    if feasible_c and ov_sc > best_sc:
                        best_sc = ov_sc
                        best_typology = ck
            except Exception:
                concepts_summary = {}

        if not concepts_summary:
            # Lightweight geometric fallback when run_abc_concepts=False
            for ck, unit_area_req, fzp_est in (("A", 550.0, 52.0), ("B", 280.0, 38.0), ("C", 140.0, 44.0)):
                est_u = int(usable_area_m2 // unit_area_req)
                concepts_summary[ck] = {
                    "typology_name_sl": typology_names[ck],
                    "suitability_sl": "✅ Primerno (ocena)" if est_u >= 2 else "🚫 Premajhen sklop",
                    "is_feasible": est_u >= 2,
                    "housing_units": est_u,
                    "buildings_count": est_u if ck != "C" else max(1, est_u // 6),
                    "fz_pct": round(100.0 - fzp_est - 18.0, 1),
                    "fi": 0.45 if ck == "A" else (0.75 if ck == "B" else 1.1),
                    "fzp_pct": fzp_est,
                    "earthworks_m3": round(usable_area_m2 * math.tan(math.radians(mean_slope_deg or 2.0)) * 0.25, 0),
                    "daily_sun_hours": 0.0,
                    "overall_score": round(min(95.0, 50.0 + est_u * 2.0), 1) if est_u >= 2 else 0.0,
                }
                if est_u >= 2 and best_typology is None:
                    best_typology = ck

        parcel_nums = [str(m["parcel_number"]) for m in members]
        ko_names = sorted({str(m["ko_name"]) for m in members if str(m.get("ko_name")) != "Ni podatka"})
        cluster_rec = {
            "cluster_id": f"Sklop {c_i}",
            "label_sl": f"Sklop {c_i} ({n_nodes} parcel · {total_area_m2 / 10000.0:.2f} ha)",
            "parcel_ids": [str(m["parcel_id"]) for m in members],
            "parcel_numbers": parcel_nums,
            "ko_names": ko_names,
            "parcel_count": n_nodes,
            "union_poly_d96": union_poly,
            "usable_poly_d96": usable_union,
            "total_area_m2": total_area_m2,
            "total_area_ha": round(total_area_m2 / 10000.0, 3),
            "usable_area_m2": usable_area_m2,
            "buildable_share_pct": buildable_share_pct,
            "compactness_pp": compactness_pp,
            "connectivity_score": connectivity_score,
            "avg_neighbor_degree": avg_degree,
            "min_width_m": min_width_m,
            "mean_slope_deg": mean_slope_deg,
            "road_network_feasible": road_feasible,
            "road_feasibility_sl": road_sl,
            "driveway_route": driveway_route,
            "concepts": concepts_summary,
            "best_typology": best_typology,
            "site_info": site_info,
            "gen_bundle": gen_bundle,
            "eval_bundle": eval_bundle,
        }
        clusters_out.append(cluster_rec)

        best_c = concepts_summary.get(best_typology or "A") or {}
        summary_rows.append(
            {
                "Sklop": cluster_rec["cluster_id"],
                "Št. parcel": n_nodes,
                "Parcele": ", ".join(parcel_nums[:6]) + (" …" if len(parcel_nums) > 6 else ""),
                "Skupna površina [m²]": total_area_m2,
                "Skupna površina [ha]": cluster_rec["total_area_ha"],
                "Delež zazidljivosti [%]": buildable_share_pct,
                "Kompaktnost / Povezanost": f"{compactness_pp:.2f} / {connectivity_score:.0f}",
                "Cestna mreža": road_sl,
                "Najprimernejša tipologija": typology_names.get(best_typology or "", "Nobena"),
                "Enot (A / B / C)": (
                    f"{concepts_summary['A']['housing_units']} / "
                    f"{concepts_summary['B']['housing_units']} / "
                    f"{concepts_summary['C']['housing_units']}"
                ),
                "Zelene pov. FZP (najb.) [%]": best_c.get("fzp_pct"),
                "Zemeljska dela (najb.) [m³]": best_c.get("earthworks_m3"),
            }
        )

        for ck in ("A", "B", "C"):
            cd = concepts_summary[ck]
            concept_rows.append(
                {
                    "Sklop": cluster_rec["cluster_id"],
                    "Zasnova": cd["typology_name_sl"],
                    "Primernost": cd["suitability_sl"],
                    "Stanovanjske enote": cd["housing_units"],
                    "Št. stavb": cd["buildings_count"],
                    "FZ [%]": cd["fz_pct"],
                    "FI": cd["fi"],
                    "Zelene površine FZP [%]": cd["fzp_pct"],
                    "Zemeljska dela [m³]": cd["earthworks_m3"],
                    "Osončenost [h/dan]": cd["daily_sun_hours"],
                    "Skupna ocena": cd["overall_score"],
                }
            )

    return {
        "status": "ok",
        "clusters": clusters_out,
        "summary_df": pd.DataFrame(summary_rows),
        "concepts_comparison_df": pd.DataFrame(concept_rows),
        "legal_note_sl": SETTLEMENT_CLUSTERING_LEGAL_NOTE_SL,
        "message_sl": f"Najdenih {len(clusters_out)} razvojnih sklopov sosednjih zazidljivih parcel.",
    }


# ---------------------------------------------------------------------------
# 9. Final Top-5 Comparison Report (13 Columns) & Full Exports (CSV / GeoJSON / CityJSON v2.0)
# ---------------------------------------------------------------------------
CADASTRAL_DECISION_DISCLAIMER_SL: str = (
    "Opozorilo: rezultati predstavljajo izključno informativno prostorsko podporo odločanju. "
    "Oznaka primernosti ali dopustnosti NE zagotavlja pridobitve gradbenega dovoljenja, NE nadomešča "
    "uradne lokacijske informacije, geodetskega načrta, projektne dokumentacije ali cenitve ter "
    "NE pomeni, da je parcela naprodaj ali prosta stvarnih bremen."
)


def build_final_top5_cadastral_report(
    cadastral_analysis: dict[str, Any],
    *,
    top5_3d_res: dict[str, Any] | None = None,
    max_items: int = 5,
) -> dict[str, Any]:
    """Build the final Top-5 comparison table (exact 13 columns) showing ONLY truly suitable real parcels.

    If fewer than 5 parcels are truly suitable, includes ONLY the truly suitable ones and explains
    explicitly why other parcels were excluded.
    """
    records = list(cadastral_analysis.get("records") or [])
    rec_by_name = {str(r["name"]): r for r in records}
    rec_by_pid = {str(r["parcel_id"]): r for r in records}

    selected_pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    excluded_summary: list[dict[str, str]] = []
    used_ids: set[str] = set()

    if top5_3d_res and top5_3d_res.get("status") == "ok" and top5_3d_res.get("comparison_result"):
        for r3 in top5_3d_res["comparison_result"].get("parcels_ordered_3d") or []:
            pid = str(r3.get("parcel_id") or r3.get("name"))
            base_r = rec_by_pid.get(pid) or rec_by_name.get(str(r3["name"])) or r3
            if r3.get("eligible_3d") and r3.get("rank_3d") is not None and len(selected_pairs) < max_items:
                selected_pairs.append((base_r, r3))
                used_ids.add(str(base_r.get("parcel_id") or base_r.get("name")))
            else:
                reason = (
                    (r3.get("placement_3d") or {}).get("non_fit_reason_sl")
                    or r3.get("legal_block_reason_sl")
                    or "Parcela ne izpolnjuje pravnih ali geometrijskih pogojev umestitve."
                )
                excluded_summary.append(
                    {
                        "parcel_label": str(base_r.get("name") or r3.get("name")),
                        "legal_class": str(base_r.get("legal_class") or "—"),
                        "reason_sl": str(reason),
                    }
                )
    else:
        for r in cadastral_analysis.get("recommended_records") or []:
            if len(selected_pairs) >= max_items:
                break
            if r.get("is_mode1_eligible") and r.get("is_buildable_geom", True) and r.get("meets_requirements"):
                selected_pairs.append((r, None))
                used_ids.add(str(r["parcel_id"]))

    # Record why other analyzed parcels were excluded (for transparent explanation when < 5 pass)
    for r in records:
        pid = str(r.get("parcel_id") or r.get("name"))
        if pid in used_ids:
            continue
        if any(e["parcel_label"] == str(r.get("name")) for e in excluded_summary):
            continue
        if not r.get("is_mode1_eligible"):
            isect = r.get("intersection") or {}
            rsn = str(isect.get("block_reason_sl") or r.get("legal_status_full_sl") or "Izključeno v Načinu 1 (OPN)")
        elif r.get("requirement_failures_sl"):
            rsn = "; ".join(str(x) for x in r["requirement_failures_sl"][:3])
        else:
            rsn = "Ni uvrščena med Top 5 (nižja skupna ocena od izbranih parcel)."
        excluded_summary.append(
            {
                "parcel_label": str(r.get("name")),
                "legal_class": str(r.get("legal_class") or "—"),
                "reason_sl": rsn,
            }
        )

    rows: list[dict[str, Any]] = []
    justifications: list[dict[str, Any]] = []

    for idx_u, (base_r, r3) in enumerate(selected_pairs, start=1):
        pnum = str(base_r.get("parcel_number") or "—")
        ko_n = str(base_r.get("ko_name") or "").strip()
        ko_c = str(base_r.get("ko_code") or "").strip()
        ko_disp = str(base_r.get("ko_display") or "").strip()
        if not ko_disp:
            if ko_n and ko_n != "Ni podatka":
                ko_disp = f"{ko_n} ({ko_c})" if (ko_c and ko_c != "Ni podatka" and ko_c not in ko_n) else ko_n
            elif ko_c and ko_c != "Ni podatka":
                ko_disp = f"K.O. {ko_c}"
            else:
                ko_disp = "Ni podatka"
        ko_full = f"{pnum} · {ko_disp if ko_disp.startswith('K.O.') else 'K.O. ' + ko_disp}" if ko_disp != "Ni podatka" else pnum

        tot_m2 = float(base_r.get("total_area_m2") or 0.0)
        us_m2 = float(base_r.get("usable_area_m2") or 0.0)
        sl_v = base_r.get("mean_slope_deg")
        sl_txt = f"{float(sl_v):.1f}°" if sl_v is not None else "Ni podatka"

        p3 = (r3.get("placement_3d") or {}) if r3 else {}
        sol_d = p3.get("solstice") or {}
        if r3 and p3.get("fits") and sol_d.get("winter_sun_hours") is not None:
            sun_txt = f"{sol_d['winter_sun_hours']:.1f} h zima / {sol_d['summer_sun_hours']:.1f} h poletje"
        elif base_r.get("mean_solar_index") is not None:
            sun_txt = f"{float(base_r['mean_solar_index']):.0f}/100 ({base_r.get('aspect_dir_sl', '—')})"
        else:
            sun_txt = "Ni podatka"

        dr_m = (r3.get("dist_roads_m") if r3 else None) or base_r.get("dist_roads_m")
        ds_m = (r3.get("dist_services_m") if r3 else None) or base_r.get("dist_services_m")
        dr_route = (r3.get("driveway_route") or {}) if r3 else {}
        if dr_route.get("status") == "ok" and dr_route.get("route_length_m") is not None:
            acc_txt = f"Cesta {dr_route['route_length_m']:.0f} m (maks. {dr_route.get('max_slope_pct', 0.0):.1f} %)"
        elif dr_m is not None:
            acc_txt = f"Cesta ~{float(dr_m):.0f} m"
        else:
            acc_txt = "Cesta: Ni podatka (OSM)"
        if ds_m is not None:
            acc_txt += f" · Storitve ~{float(ds_m):.0f} m"

        bld = (r3.get("buildability") if r3 else None) or base_r.get("buildability") or {}
        if r3 and p3.get("fits"):
            fit_txt = str(p3.get("fit_status_sl") or "Da")
        elif bld:
            fit_txt = str(bld.get("status_sl") or "—")
        else:
            fit_txt = "Ni preverjeno"

        if r3 and r3.get("cost_3d"):
            c3 = r3["cost_3d"]["base"]
            if c3.get("purchase_price_eur") is not None and c3.get("total_cost_eur") is not None:
                cost_txt = f"{fmt_eur(c3['total_cost_eur'])} (nakup + priprava)"
            elif c3.get("prep_cost_eur") is not None:
                cost_txt = f"Priprava {fmt_eur(c3['prep_cost_eur'])} (nakupna cena: Ni podatka)"
            else:
                cost_txt = "Ni podatka"
        else:
            ask_p = base_r.get("asking_price_eur")
            cost_txt = f"Nakup {fmt_eur(ask_p)} (priprava po 3D)" if ask_p is not None else "Ni podatka"

        sc2d = float(r3["score_2d"]) if r3 else float(base_r.get("rank_score") or 0.0)
        sc3d: float | None = float(r3["score_3d"]) if (r3 and r3.get("eligible_3d")) else None
        if r3 and r3.get("rank_2d") is not None and r3.get("rank_3d") is not None:
            d_rk = int(r3["rank_2d"]) - int(r3["rank_3d"])
            sgn = f"+{d_rk}" if d_rk > 0 else str(d_rk)
            chg_txt = f"#{r3['rank_2d']} → #{r3['rank_3d']} ({sgn})"
        else:
            chg_txt = "—"

        rows.append(
            {
                "Uvrstitev": idx_u,
                "Parcelna št. in K.O.": ko_full,
                "Površina": f"{tot_m2:,.0f} m²",
                "Uporabna površina": f"{us_m2:,.0f} m² ({float(base_r.get('buildable_share_pct') or 0.0):.0f} %)",
                "Skladnost z OPN": str(base_r.get("legal_status_sl") or "—"),
                "Naklon": sl_txt,
                "Osončenost": sun_txt,
                "Dostopnost": acc_txt,
                "Možnost umestitve hiše": fit_txt,
                "Ocenjeni stroški": cost_txt,
                "2D-ocena": round(sc2d, 1),
                "3D-ocena": round(sc3d, 1) if sc3d is not None else None,
                "Sprememba uvrstitve": chg_txt,
            }
        )

        # Concise Slovenian justification strictly from actual values
        j_parts = [
            f"Parcela **{ko_full}** ({tot_m2:,.0f} m², uporabna {us_m2:,.0f} m²) je skladna z OPN ({base_r.get('legal_status_sl')})",
            f"ima povprečni naklon {sl_txt} ter osončenost {sun_txt}",
        ]
        if r3 and p3.get("fits"):
            j_parts.append(
                f"3D umestitev hiše ({p3['fit_status_sl']}) zahteva ~{p3['total_earthworks_m3']:.0f} m³ zemeljskih del in ohranja ~{p3['usable_garden_m2']:.0f} m² uporabnega vrta"
            )
            if chg_txt != "—":
                j_parts.append(f"uvrstitev 2D→3D: {chg_txt}")
        elif bld.get("is_buildable"):
            j_parts.append(
                f"želena hiša se geometrijsko prilega ob odmiku {bld['effective_setback_m']:.1f} m (preostali vrt ~{bld['remaining_garden_m2']:.0f} m²)"
            )
        justifications.append(
            {
                "rank": idx_u,
                "parcel_label": ko_full,
                "text_sl": "; ".join(j_parts) + ".",
            }
        )

    fewer_note = ""
    if len(selected_pairs) == 0:
        fewer_note = (
            "Nobena izmed analiziranih dejanskih parcel ne izpolnjuje vseh pravnih (OPN) in geometrijskih pogojev. "
            "Spodaj so navedeni konkretni razlogi izključitve po parcelah."
        )
    elif len(selected_pairs) < max_items:
        fewer_note = (
            f"Prikazanih je le **{len(selected_pairs)}** resnično primernih parcel (namesto {max_items}), "
            f"saj preostale parcele niso prestale OPN skladnosti, geometrijske zazidljivosti ali uporabniških zahtev."
        )

    return {
        "suitable_count": len(selected_pairs),
        "table_df": pd.DataFrame(rows),
        "justifications": justifications,
        "excluded_summary": excluded_summary,
        "fewer_than_5_note_sl": fewer_note,
        "disclaimer_sl": CADASTRAL_DECISION_DISCLAIMER_SL,
        "selected_pairs": selected_pairs,
    }


def export_cadastral_results_csv(final_report: dict[str, Any]) -> bytes:
    """Export the Top-5 real parcels comparison table to UTF-8-SIG CSV bytes (Excel-ready Slovenian diacritics)."""
    df = final_report.get("table_df")
    if df is None or not isinstance(df, pd.DataFrame):
        df = pd.DataFrame()
    return df.to_csv(index=False).encode("utf-8-sig")


def export_cadastral_results_geojson(
    cadastral_analysis: dict[str, Any],
    *,
    top5_3d_res: dict[str, Any] | None = None,
) -> bytes:
    """Export analyzed real cadastral parcels, buildable envelopes, and proposed house footprints as WGS84 GeoJSON."""
    import json

    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    rec3d_map: dict[str, dict[str, Any]] = {}
    if top5_3d_res and top5_3d_res.get("status") == "ok" and top5_3d_res.get("comparison_result"):
        for r3 in top5_3d_res["comparison_result"].get("parcels_ordered_3d") or []:
            rec3d_map[str(r3.get("parcel_id") or r3.get("name"))] = r3
            rec3d_map[str(r3.get("name"))] = r3

    features: list[dict[str, Any]] = []
    for rec in cadastral_analysis.get("records") or []:
        poly = rec.get("polygon_d96")
        if poly is None or poly.is_empty:
            continue
        pid = str(rec.get("parcel_id") or rec.get("parcel_number"))
        r3 = rec3d_map.get(pid) or rec3d_map.get(str(rec.get("name")))
        c3 = (r3.get("cost_3d") or {}).get("base") if r3 else {}
        p3 = (r3.get("placement_3d") or {}) if r3 else {}
        bld = (r3.get("buildability") if r3 else None) or rec.get("buildability") or {}

        features.append(
            {
                "type": "Feature",
                "geometry": shapely_mapping(shapely_transform(to_wgs, poly)),
                "properties": {
                    "feature_type": "parcel",
                    "parcel_id": pid,
                    "parcel_number": str(rec.get("parcel_number") or ""),
                    "ko_code": str(rec.get("ko_code") or ""),
                    "ko_name": str(rec.get("ko_name") or ""),
                    "legal_class": str(rec.get("legal_class") or ""),
                    "total_area_m2": rec.get("total_area_m2"),
                    "usable_area_m2": rec.get("usable_area_m2"),
                    "buildable_share_pct": rec.get("buildable_share_pct"),
                    "mean_slope_deg": rec.get("mean_slope_deg"),
                    "mean_solar_index": rec.get("mean_solar_index"),
                    "dist_roads_m": rec.get("dist_roads_m"),
                    "dist_services_m": rec.get("dist_services_m"),
                    "score_2d": r3.get("score_2d") if r3 else rec.get("rank_score"),
                    "score_3d": r3.get("score_3d") if (r3 and r3.get("eligible_3d")) else None,
                    "rank_2d": r3.get("rank_2d") if r3 else None,
                    "rank_3d": r3.get("rank_3d") if r3 else None,
                    "fits_house": bool(p3.get("fits")) if r3 else bool(bld.get("house_fits_geometrically", False)),
                    "asking_price_eur": c3.get("purchase_price_eur") if c3 else rec.get("asking_price_eur"),
                    "prep_cost_eur": c3.get("prep_cost_eur") if c3 else None,
                    "total_cost_eur": c3.get("total_cost_eur") if c3 else None,
                },
            }
        )

        env_poly = bld.get("buildable_envelope_d96")
        if env_poly is not None and not env_poly.is_empty:
            features.append(
                {
                    "type": "Feature",
                    "geometry": shapely_mapping(shapely_transform(to_wgs, env_poly)),
                    "properties": {
                        "feature_type": "buildable_envelope",
                        "parcel_id": pid,
                        "parcel_number": str(rec.get("parcel_number") or ""),
                        "envelope_area_m2": round(float(env_poly.area), 1),
                        "effective_setback_m": bld.get("effective_setback_m"),
                    },
                }
            )

        h_poly = p3.get("house_poly_d96") if p3.get("fits") else (bld.get("house_poly_d96") if bld.get("house_fits_geometrically") else None)
        if h_poly is not None and not h_poly.is_empty:
            features.append(
                {
                    "type": "Feature",
                    "geometry": shapely_mapping(shapely_transform(to_wgs, h_poly)),
                    "properties": {
                        "feature_type": "proposed_house",
                        "parcel_id": pid,
                        "parcel_number": str(rec.get("parcel_number") or ""),
                        "orientation_deg": p3.get("orientation_deg") if p3.get("fits") else bld.get("orientation_deg"),
                        "total_earthworks_m3": p3.get("total_earthworks_m3") if p3.get("fits") else bld.get("total_earthworks_m3"),
                    },
                }
            )

    fc = {
        "type": "FeatureCollection",
        "name": "geonaselje_3d_katastrske_parcele",
        "metadata": {
            "disclaimer_sl": CADASTRAL_DECISION_DISCLAIMER_SL,
            "source_crs": EPSG_D96TM,
            "export_crs": EPSG_WGS84,
        },
        "features": features,
    }
    return json.dumps(fc, ensure_ascii=False, indent=2).encode("utf-8")


def export_cadastral_results_cityjson(
    cadastral_analysis: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    top5_3d_res: dict[str, Any] | None = None,
    lod_level: str = "LoD 2",
) -> tuple[bytes, dict[str, Any]]:
    """Export placed 3D residential houses on real cadastral parcels to strictly valid CityJSON v2.0 (EPSG:3794)."""
    from model_3d import export_settlement_to_cityjson

    reqs = cadastral_analysis.get("requirements") or {}
    hw = float(reqs.get("house_width_m", 12.0))
    hl = float(reqs.get("house_length_m", 10.0))
    floors = int(reqs.get("house_floors", 2))
    eave_h = round(floors * 3.1 + 0.6, 2)
    ridge_h = round(eave_h + 2.4, 2)

    proposed_buildings: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if top5_3d_res and top5_3d_res.get("status") == "ok" and top5_3d_res.get("comparison_result"):
        for idx_b, r3 in enumerate(top5_3d_res["comparison_result"].get("parcels_ordered_3d") or [], start=1):
            p3 = r3.get("placement_3d") or {}
            if not p3.get("fits") or p3.get("house_poly_d96") is None:
                continue
            hpoly = p3["house_poly_d96"]
            pnum = str(r3.get("parcel_number") or r3.get("name") or f"P{idx_b}")
            bid = f"PARC-{pnum.replace('/', '_')}"
            if bid in seen_ids:
                bid = f"{bid}_{idx_b}"
            seen_ids.add(bid)
            fp_m2 = round(float(hpoly.area), 1)
            proposed_buildings.append(
                {
                    "id": bid,
                    "concept_key": "A",
                    "typology_sl": f"Enostanovanjska hiša (Parc. {pnum})",
                    "poly_d96": hpoly,
                    "width_m": hw,
                    "length_m": hl,
                    "angle_deg": float(p3.get("orientation_deg") or 0.0),
                    "floors": floors,
                    "height_m": eave_h,
                    "eave_height_m": eave_h,
                    "ridge_height_m": ridge_h,
                    "roof_type": "gable",
                    "z_pad_m": float(p3.get("pad_z_m") or 0.0),
                    "base_elev_m": float(p3.get("pad_z_m") or 0.0),
                    "footprint_m2": fp_m2,
                    "btp_m2": round(fp_m2 * floors, 1),
                    "units": 1,
                    "parking_spaces": 2,
                    "daily_sun_hours": float(p3.get("actual_solar_hours") or 0.0),
                    "solar_unshaded_pct": float(p3.get("daily_unshaded_pct") or 100.0),
                    "slope_deg": float(r3.get("mean_slope_deg") or 0.0),
                    "cut_m3": float(p3.get("cut_m3") or 0.0),
                    "fill_m3": float(p3.get("fill_m3") or 0.0),
                    "net_balance_m3": round(float(p3.get("cut_m3") or 0.0) - float(p3.get("fill_m3") or 0.0), 1),
                }
            )
    else:
        for idx_b, rec in enumerate((cadastral_analysis.get("recommended_records") or [])[:5], start=1):
            bld = rec.get("buildability") or {}
            if not bld.get("house_fits_geometrically") or bld.get("house_poly_d96") is None:
                continue
            hpoly = bld["house_poly_d96"]
            pnum = str(rec.get("parcel_number") or f"P{idx_b}")
            bid = f"PARC-{pnum.replace('/', '_')}"
            if bid in seen_ids:
                bid = f"{bid}_{idx_b}"
            seen_ids.add(bid)
            fp_m2 = round(float(hpoly.area), 1)
            proposed_buildings.append(
                {
                    "id": bid,
                    "concept_key": "A",
                    "typology_sl": f"Enostanovanjska hiša (Parc. {pnum})",
                    "poly_d96": hpoly,
                    "width_m": hw,
                    "length_m": hl,
                    "angle_deg": float(bld.get("orientation_deg") or 0.0),
                    "floors": floors,
                    "height_m": eave_h,
                    "eave_height_m": eave_h,
                    "ridge_height_m": ridge_h,
                    "roof_type": "gable",
                    "z_pad_m": float(bld.get("pad_z_m") or 0.0),
                    "base_elev_m": float(bld.get("pad_z_m") or 0.0),
                    "footprint_m2": fp_m2,
                    "btp_m2": round(fp_m2 * floors, 1),
                    "units": 1,
                    "parking_spaces": 2,
                    "daily_sun_hours": 0.0,
                    "solar_unshaded_pct": 100.0,
                    "slope_deg": float(rec.get("mean_slope_deg") or 0.0),
                    "cut_m3": float(bld.get("cut_m3") or 0.0),
                    "fill_m3": float(bld.get("fill_m3") or 0.0),
                    "net_balance_m3": round(float(bld.get("cut_m3") or 0.0) - float(bld.get("fill_m3") or 0.0), 1),
                }
            )

    concept_stub = {
        "key": "A",
        "spec": {
            "name_sl": "Katastrske parcele — predlagane stanovanjske stavbe",
            "short_sl": "Katastrske parcele",
        },
        "proposed_buildings": proposed_buildings,
        "roads_d96": [],
        "green_polygons_d96": [],
    }
    _cj_dict, cj_bytes, val_rep = export_settlement_to_cityjson(
        concept_stub,
        None,
        spatial_bundle,
        lod_level=lod_level,
        include_roads=False,
        include_green=False,
    )
    return cj_bytes, val_rep


