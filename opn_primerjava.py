"""
opn_primerjava.py — Municipal Spatial Plan (OPN / NRP) Concordance & Deviation Engine + 300 DPI Print Maps.

Operates strictly on the unified Slovenian D96/TM (EPSG:3794) master grid:
1. Classifies official Slovenian OPN / Namenska raba prostora (NRP) vector layers
   (SS, SB, SK, SP, CU, CD, IG, K1, K2, G, V, ...) and rasterizes them onto the master grid.
2. Provides a clearly labeled informative proxy OPN layer when no official municipal OPN
   has been uploaded yet.
3. Computes the exact 4-class concordance matrix (Skladno, Neizkoriščen potencial, Konflikt, Ostalo),
   key indicators (opn_validated_pct, model_covered_by_opn_pct, jaccard_iou_pct), conflict cause
   breakdown, per-NRP-code statistics, and Top-5 Potential & Conflict zones.
4. Renders publication-ready 300 DPI D96/TM cartographic maps (PNG & PDF) for both MCDA Suitability
   and OPN Concordance with coordinate grid, north arrow, scale bar, and metric area legend.
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import tempfile
import zipfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pyogrio
import requests
import xarray as xr
from pyproj import CRS, Transformer
from rasterio.features import rasterize
from scipy.ndimage import label as ndimage_label
from shapely.geometry import mapping
from shapely.ops import transform as shapely_transform

from geodezija_crs import EPSG_D96TM, EPSG_WGS84
from mcda_primernost import SUITABILITY_CLASSES
from prostorski_podatki import make_master_dataarray

# ---------------------------------------------------------------------------
# Constants: Slovenian NRP Classification & 4-Class Concordance Palette
# ---------------------------------------------------------------------------
NRP_COLUMN_CANDIDATES: tuple[str, ...] = (
    "ONRP",
    "PNRP",
    "NRP_ID",
    "OZNAKA_NRP",
    "PODROBNA_NRP",
    "OSNOVNA_NRP",
    "NRP",
    "NAMENSKA_RABA",
    "OZNAKA",
    "OPN_KODA",
    "KODA",
    "RABA",
    "LANDUSE",
    "TIP",
)

GITHUB_OPN_RELEASES_API: str = "https://api.github.com/repos/zanlesnik13-cpu/Geonaselje-3D/releases"
GITHUB_OPN_CACHE_PATH: Path = Path("/tmp/geonaselje_opn_slovenija.gpkg")
GITHUB_OPN_META_PATH: Path = Path("/tmp/geonaselje_opn_slovenija.meta.json")
_GITHUB_RELEASE_CHECKED: bool = False
_GITHUB_RELEASE_OPN_META_CACHE: dict[str, Any] | None = None

RESIDENTIAL_PREFIXES: tuple[str, ...] = ("SS", "SB", "SK", "SP")
MIXED_CU_PREFIXES: tuple[str, ...] = ("CU",)
OTHER_BUILDABLE_PREFIXES: tuple[str, ...] = (
    "CD", "IG", "IK", "IP", "BC", "BT", "PC", "ZS", "ZP", "ZD", "ZK", "A", "BD", "BS",
)
NON_BUILDABLE_PREFIXES: tuple[str, ...] = ("K1", "K2", "G", "V", "VC", "LN", "O", "E", "P")

NRP_GROUP_LABELS_SL: dict[str, str] = {
    "residential": "Stanovanjske površine (OPN)",
    "other_buildable": "Druga stavbna zemljišča",
    "non_buildable": "Kmetijska, gozdna in druga nestavbna",
}

CONCORDANCE_CLASSES: dict[int, dict[str, Any]] = {
    1: {
        "label_sl": "1 — Skladno (OPN stanovanjsko + Model primerno)",
        "short_sl": "Skladno (OPN + Model)",
        "hex": "#0F766E",
        "rgba": (15, 118, 110, 225),
    },
    2: {
        "label_sl": "2 — Neizkoriščen potencial (Ni v OPN + Model primerno)",
        "short_sl": "Neizkoriščen potencial",
        "hex": "#2563EB",
        "rgba": (37, 99, 235, 215),
    },
    3: {
        "label_sl": "3 — Konflikt / Odstopanje (OPN stanovanjsko + Model neprimerno)",
        "short_sl": "Konflikt / Odstopanje",
        "hex": "#E11D48",
        "rgba": (225, 29, 72, 225),
    },
    4: {
        "label_sl": "4 — Ostalo nestavbno (Ni v OPN + Model neprimerno)",
        "short_sl": "Ostalo nestavbno",
        "hex": "#CBD5E1",
        "rgba": (203, 213, 225, 45),
    },
}

CONCORDANCE_RGBA_MAP: dict[int, tuple[int, int, int, int]] = {
    0: (0, 0, 0, 0),
    **{k: v["rgba"] for k, v in CONCORDANCE_CLASSES.items()},
}


# ---------------------------------------------------------------------------
# 0. Whole-Slovenia PIS OPN via GitHub Releases + RAM-Safe BBOX Loader
# ---------------------------------------------------------------------------
def _format_slovenian_date_from_iso(iso_str: str | None, fallback: str = "22. 12. 2026") -> str:
    if not iso_str:
        return fallback
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt.strftime("%d. %m. %Y")
    except Exception:
        return fallback


def fetch_github_release_opn_path(force_refresh: bool = False) -> dict[str, Any] | None:
    """Auto-discover and stream-cache the whole-Slovenia PIS OPN asset from GitHub Releases.

    Downloads in 4 MB chunks directly to ``/tmp/geonaselje_opn_slovenija.gpkg`` (<15 MB RAM).
    If the release asset is a ``.zip``, extracts the contained ``.gpkg``/``.geojson`` and deletes
    the zip immediately. Checked once per server boot unless ``force_refresh=True``.
    """
    global _GITHUB_RELEASE_CHECKED, _GITHUB_RELEASE_OPN_META_CACHE
    import json

    if not force_refresh and _GITHUB_RELEASE_CHECKED:
        if _GITHUB_RELEASE_OPN_META_CACHE is not None and Path(_GITHUB_RELEASE_OPN_META_CACHE["path"]).exists():
            return dict(_GITHUB_RELEASE_OPN_META_CACHE)
        return None

    # Reuse existing disk cache + metadata if already downloaded on this container
    if not force_refresh and GITHUB_OPN_CACHE_PATH.exists() and GITHUB_OPN_CACHE_PATH.stat().st_size > 1024:
        if GITHUB_OPN_META_PATH.exists():
            try:
                meta = json.loads(GITHUB_OPN_META_PATH.read_text(encoding="utf-8"))
                if meta.get("path") and Path(meta["path"]).exists():
                    _GITHUB_RELEASE_CHECKED = True
                    _GITHUB_RELEASE_OPN_META_CACHE = meta
                    return dict(meta)
            except Exception:
                pass

    _GITHUB_RELEASE_CHECKED = True
    try:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "GeoNaselje3D/1.0 (geodesy-research)",
        }
        resp = requests.get(GITHUB_OPN_RELEASES_API, headers=headers, timeout=8)
        if resp.status_code != 200:
            return None
        releases = resp.json()
        if not isinstance(releases, list) or not releases:
            return None

        best_asset: dict[str, Any] | None = None
        best_release: dict[str, Any] | None = None
        best_score = -1

        for rel in releases:
            if not isinstance(rel, dict) or rel.get("draft"):
                continue
            for asset in rel.get("assets") or []:
                aname = str(asset.get("name") or "")
                low = aname.lower()
                if not low.endswith((".gpkg", ".zip", ".geojson")):
                    continue
                score = 10
                if "nrp" in low or "opn" in low:
                    score += 20
                if low.endswith(".gpkg"):
                    score += 5
                elif low.endswith(".zip"):
                    score += 3
                if score > best_score:
                    best_score = score
                    best_asset = asset
                    best_release = rel
            if best_asset is not None:
                # Newest release containing an OPN asset wins
                break

        if best_asset is None or best_release is None:
            return None

        dl_url = str(best_asset.get("browser_download_url") or "")
        asset_name = str(best_asset.get("name") or "opn_slovenija.gpkg")
        release_tag = str(best_release.get("tag_name") or "latest")
        downloaded_date = _format_slovenian_date_from_iso(
            best_release.get("published_at") or best_release.get("created_at"),
            fallback="22. 12. 2026",
        )
        if not dl_url:
            return None

        # Stream download in 4 MB chunks to disk
        tmp_dl = Path(f"/tmp/geonaselje_opn_dl_{os.getpid()}{Path(asset_name).suffix.lower()}")
        with requests.get(dl_url, headers={"User-Agent": "GeoNaselje3D/1.0"}, stream=True, timeout=(10, 180)) as r:
            r.raise_for_status()
            with open(tmp_dl, "wb") as f_out:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f_out.write(chunk)

        final_path = GITHUB_OPN_CACHE_PATH
        if tmp_dl.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(tmp_dl, "r") as zf:
                    members = [m for m in zf.namelist() if not m.endswith("/") and "__MACOSX" not in m]
                    gpkg_members = [m for m in members if m.lower().endswith(".gpkg")]
                    gj_members = [m for m in members if m.lower().endswith(".geojson")]
                    pick = gpkg_members[0] if gpkg_members else (gj_members[0] if gj_members else None)
                    if pick is None:
                        tmp_dl.unlink(missing_ok=True)
                        return None
                    if pick.lower().endswith(".geojson"):
                        final_path = Path("/tmp/geonaselje_opn_slovenija.geojson")
                    with zf.open(pick) as src_f, open(final_path, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=4 * 1024 * 1024)
            finally:
                tmp_dl.unlink(missing_ok=True)
        else:
            if tmp_dl.suffix.lower() == ".geojson":
                final_path = Path("/tmp/geonaselje_opn_slovenija.geojson")
            shutil.move(str(tmp_dl), str(final_path))

        meta = {
            "path": str(final_path),
            "source_name": "PIS — Prostorski informacijski sistem (pis.eprostor.gov.si)",
            "downloaded_date": downloaded_date,
            "release_tag": release_tag,
            "asset_name": asset_name,
            "is_github_release": True,
        }
        try:
            GITHUB_OPN_META_PATH.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        _GITHUB_RELEASE_OPN_META_CACHE = meta
        return dict(meta)
    except Exception:
        return None


def _select_opn_layer(file_path: Path) -> tuple[str | None, list[tuple[str, str]]]:
    """Select the polygon NRP layer inside a GeoPackage/vector file via pyogrio."""
    try:
        layers = pyogrio.list_layers(file_path)
    except Exception:
        return None, []
    if layers is None or len(layers) == 0:
        return None, []

    layer_list: list[tuple[str, str]] = [(str(row[0]), str(row[1] or "")) for row in layers]
    best_name: str | None = None
    best_score = -100
    for lname, gtype_raw in layer_list:
        gtype = gtype_raw.lower()
        low = lname.lower()
        # Penalize pure attribute tables / metadata layers
        if gtype in ("none", "null") or low.startswith(("gpkg_", "sqlite_", "layer_styles")):
            score = -50
        else:
            score = 0
            if "polygon" in gtype or "surface" in gtype:
                score += 25
            elif "unknown" in gtype or gtype == "":
                score += 8
            if any(tok in low for tok in ("nrp", "namenska", "pas", "opn", "raba")):
                score += 30
        if score > best_score:
            best_score = score
            best_name = lname
    return best_name, layer_list


def export_clipped_opn_gpkg_bytes(
    opn_gdf: gpd.GeoDataFrame,
    *,
    layer_name: str = "opn_nrp",
) -> bytes:
    """Serialize the clipped EPSG:3794 OPN GeoDataFrame to compact GeoPackage (.gpkg) bytes for QGIS/download."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="gn_opn_exp_"))
    try:
        out_path = tmp_dir / "clipped_opn.gpkg"
        export_gdf = opn_gdf.copy()
        if export_gdf.crs is None:
            export_gdf = export_gdf.set_crs(EPSG_D96TM)
        elif not CRS.from_user_input(export_gdf.crs).equals(CRS.from_epsg(3794)):
            export_gdf = export_gdf.to_crs(EPSG_D96TM)
        export_gdf.to_file(out_path, layer=layer_name, driver="GPKG", engine="pyogrio")
        return out_path.read_bytes()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def load_opn_for_aoi(
    path_or_bytes: str | Path | bytes | Any,
    bbox_d96: tuple[float, float, float, float] | list[float],
    *,
    filename: str = "",
) -> tuple[gpd.GeoDataFrame | None, str | None]:
    """RAM-safe spatial bbox loader for OPN/NRP files (supports 666 MB PIS ``nrp_nrp_pas.gpkg``).

    Never reads the entire national GeoPackage into memory: streams uploads to disk, inspects
    layers and CRS via ``pyogrio``, transforms ``bbox_d96`` into the file CRS, and reads ONLY
    the polygons intersecting the active AOI bounding box.

    Returns ``(gdf_epsg3794, error_message)``.
    """
    tmp_dir: Path | None = None
    try:
        src_path: Path
        if isinstance(path_or_bytes, (str, Path)):
            src_path = Path(path_or_bytes)
            if not src_path.exists():
                return None, f"Datoteka OPN ne obstaja: {src_path.name}"
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="gn_opn_"))
            ext = Path(filename or "opn.gpkg").suffix.lower() or ".gpkg"
            src_path = tmp_dir / f"uploaded_opn{ext}"
            if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
                src_path.write_bytes(bytes(path_or_bytes))
            elif hasattr(path_or_bytes, "read"):
                if hasattr(path_or_bytes, "seek"):
                    try:
                        path_or_bytes.seek(0)
                    except Exception:
                        pass
                with open(src_path, "wb") as f_out:
                    shutil.copyfileobj(path_or_bytes, f_out, length=4 * 1024 * 1024)
            else:
                return None, "Nepodprt vhodni tip za datoteko OPN."

        # Unpack ZIP archives cleanly to disk (handles zipped .gpkg, .geojson, or Shapefile)
        read_path = src_path
        if src_path.suffix.lower() == ".zip":
            if tmp_dir is None:
                tmp_dir = Path(tempfile.mkdtemp(prefix="gn_opn_zip_"))
            extract_dir = tmp_dir / "unzipped"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(src_path, "r") as zf:
                zf.extractall(extract_dir)
            found = None
            for ext_pref in (".gpkg", ".shp", ".geojson"):
                matches = [p for p in extract_dir.rglob(f"*{ext_pref}") if "__MACOSX" not in str(p)]
                if matches:
                    found = matches[0]
                    break
            if found is None:
                return None, "ZIP arhiv ne vsebuje veljavne datoteke .gpkg, .shp ali .geojson."
            read_path = found

        layer_name, detected_layers = _select_opn_layer(read_path)
        read_kw: dict[str, Any] = {"engine": "pyogrio"}
        if layer_name:
            read_kw["layer"] = layer_name

        # Detect file CRS without loading any features
        file_crs_obj = None
        file_crs_str = "neznan (privzeto EPSG:3794)"
        try:
            info = pyogrio.read_info(read_path, layer=layer_name) if layer_name else pyogrio.read_info(read_path)
            if info.get("crs"):
                file_crs_obj = CRS.from_user_input(info["crs"])
                file_crs_str = file_crs_obj.to_string()
        except Exception:
            file_crs_obj = None

        minx, miny, maxx, maxy = (float(v) for v in bbox_d96)
        bbox_query: tuple[float, float, float, float] = (minx, miny, maxx, maxy)
        if file_crs_obj is not None:
            try:
                crs_d96 = CRS.from_epsg(3794)
                if not file_crs_obj.equals(crs_d96):
                    tr = Transformer.from_crs(crs_d96, file_crs_obj, always_xy=True)
                    xs, ys = tr.transform([minx, maxx, minx, maxx], [miny, miny, maxy, maxy])
                    bbox_query = (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))
            except Exception:
                pass

        gdf = gpd.read_file(read_path, bbox=bbox_query, **read_kw)
        if gdf is None or gdf.empty:
            layers_desc = ", ".join(f"{ln} ({gt})" for ln, gt in detected_layers[:6]) or "brez"
            return None, (
                f"Naložena datoteka OPN ne vsebuje nobenega poligona znotraj aktivnega območja (občine). "
                f"Diagnostika: izbran sloj=`{layer_name or 'privzeti'}` (zaznani sloji: {layers_desc}), "
                f"CRS datoteke=`{file_crs_str}`, bbox AOI (D96/TM)=({minx:.0f}, {miny:.0f}, {maxx:.0f}, {maxy:.0f})."
            )

        if gdf.crs is None:
            gdf = gdf.set_crs(EPSG_D96TM)
        else:
            try:
                if not CRS.from_user_input(gdf.crs).equals(CRS.from_epsg(3794)):
                    gdf = gdf.to_crs(EPSG_D96TM)
            except Exception:
                gdf = gdf.to_crs(EPSG_D96TM)

        gdf = gdf[gdf.geometry.notnull() & (~gdf.geometry.is_empty)].copy()
        if gdf.empty:
            return None, "Datoteka OPN ne vsebuje veljavnih geometrij znotraj aktivnega območja."

        return gdf, None
    except Exception as exc:
        return None, f"Napaka pri branju datoteke OPN ({type(exc).__name__}: {exc})."
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Slovenian OPN / NRP Classifier & Rasterizer
# ---------------------------------------------------------------------------
def _detect_nrp_column(gdf: gpd.GeoDataFrame) -> str | None:
    cols_upper = {str(c).upper(): str(c) for c in gdf.columns if str(c).lower() != "geometry"}
    for cand in NRP_COLUMN_CANDIDATES:
        if cand in cols_upper:
            return cols_upper[cand]
    # Substring fallback
    for up, orig in cols_upper.items():
        if any(tok in up for tok in ("NRP", "RABA", "OZNAKA", "KODA")):
            return orig
    return None


def classify_nrp_code(code: Any, *, include_mixed_cu: bool = True) -> tuple[str, str]:
    """Return ``(clean_code, group_key)`` for a Slovenian NRP zoning code."""
    raw = re.sub(r"\s+", "", str(code or "").strip().upper())
    if not raw or raw in {"NONE", "NAN", "NULL"}:
        return "NEZNANO", "non_buildable"

    if any(raw.startswith(p) for p in RESIDENTIAL_PREFIXES):
        return raw, "residential"
    if any(raw.startswith(p) for p in MIXED_CU_PREFIXES):
        return raw, ("residential" if include_mixed_cu else "other_buildable")
    if any(raw.startswith(p) for p in OTHER_BUILDABLE_PREFIXES):
        return raw, "other_buildable"
    if any(raw.startswith(p) for p in NON_BUILDABLE_PREFIXES):
        return raw, "non_buildable"
    return raw, "non_buildable"


def classify_opn_gdf(
    gdf: gpd.GeoDataFrame,
    master_grid: dict[str, Any],
    *,
    include_mixed_cu: bool = True,
) -> dict[str, Any]:
    """Classify an official Slovenian OPN GeoDataFrame and rasterize onto the EPSG:3794 master grid."""
    h, w = int(master_grid["height"]), int(master_grid["width"])
    tf = master_grid["transform"]

    work = gdf.copy()
    if work.crs is None:
        work = work.set_crs(epsg=EPSG_D96TM)
    elif work.crs.to_epsg() != EPSG_D96TM:
        work = work.to_crs(epsg=EPSG_D96TM)

    nrp_col = _detect_nrp_column(work)
    group_to_int = {"residential": 1, "other_buildable": 2, "non_buildable": 3}

    res_shapes: list[tuple[Any, int]] = []
    grp_shapes: list[tuple[Any, int]] = []
    code_shapes: list[tuple[Any, int]] = []
    code_to_id: dict[str, int] = {}
    id_to_code: dict[int, tuple[str, str]] = {}
    res_geoms_d96: list[Any] = []

    for _, row in work.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        raw_code = row[nrp_col] if nrp_col is not None else "SS"
        clean_code, grp = classify_nrp_code(raw_code, include_mixed_cu=include_mixed_cu)
        g_int = group_to_int[grp]
        grp_shapes.append((geom, g_int))

        if clean_code not in code_to_id:
            cid = len(code_to_id) + 1
            code_to_id[clean_code] = cid
            id_to_code[cid] = (clean_code, grp)
        code_shapes.append((geom, code_to_id[clean_code]))

        if grp == "residential":
            res_shapes.append((geom, 1))
            res_geoms_d96.append(geom)

    opn_res_mask = (
        rasterize(res_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8, all_touched=False) > 0
        if res_shapes
        else np.zeros((h, w), dtype=bool)
    )
    opn_group_grid = (
        rasterize(grp_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8, all_touched=False)
        if grp_shapes
        else np.zeros((h, w), dtype=np.uint8)
    )
    opn_code_grid = (
        rasterize(code_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.int32, all_touched=False)
        if code_shapes
        else np.zeros((h, w), dtype=np.int32)
    )

    # Simplified WGS84 residential polygon GeoJSON for Leaflet overlay
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    res_features: list[dict[str, Any]] = []
    for g in res_geoms_d96[:400]:
        try:
            g_simp = g.simplify(max(float(master_grid["resolution_m"]) * 0.5, 4.0), preserve_topology=True)
            res_features.append({"type": "Feature", "geometry": mapping(shapely_transform(to_wgs, g_simp)), "properties": {}})
        except Exception:
            continue

    return {
        "opn_source_mode": "official",
        "opn_source_label": "Uradni sloj OPN (PIS / GURS NRP)",
        "nrp_column": nrp_col or "(privzeto SS)",
        "opn_residential_mask": opn_res_mask,
        "opn_group_grid": opn_group_grid,
        "opn_code_grid": opn_code_grid,
        "id_to_code": id_to_code,
        "residential_geojson": {"type": "FeatureCollection", "features": res_features},
        "polygon_count": int(len(work)),
    }


# ---------------------------------------------------------------------------
# 2. Transparent Informative Proxy OPN (When Official OPN Not Uploaded Yet)
# ---------------------------------------------------------------------------
def build_opn_proxy_layer(spatial_bundle: dict[str, Any]) -> dict[str, Any]:
    """Build a clearly labeled informative proxy OPN residential envelope from OSM/WorldCover built-up + 50 m infill."""
    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    rasters = spatial_bundle.get("rasters") or {}

    def _arr(key: str, default: float = 0.0) -> np.ndarray:
        da = rasters.get(key)
        if da is None:
            return np.full((h, w), default, dtype=np.float32)
        return np.asarray(da.values, dtype=np.float32)

    b_osm = _arr("existing_buildings_mask", 0.0) > 0.5
    b_wc = _arr("builtup_mask", 0.0) > 0.5
    dist_bu = _arr("dist_builtup_m", np.nan)
    infill_50m = np.isfinite(dist_bu) & (dist_bu <= 50.0)

    w_wc = _arr("water_mask", 0.0) > 0.5
    dist_w = _arr("dist_water_m", np.nan)
    water_excl = w_wc | (np.isfinite(dist_w) & (dist_w < 15.0))
    slope = _arr("slope_deg", 0.0)
    steep_excl = np.isfinite(slope) & (slope > 25.0)

    proxy_res = (b_osm | b_wc | infill_50m) & (~water_excl) & (~steep_excl)
    group_grid = np.where(proxy_res, 1, 3).astype(np.uint8)

    return {
        "opn_source_mode": "proxy",
        "opn_source_label": "Informativni proxy OPN (obstoječa pozidava + 50 m pas)",
        "nrp_column": None,
        "opn_residential_mask": proxy_res,
        "opn_group_grid": group_grid,
        "opn_code_grid": None,
        "id_to_code": {},
        "residential_geojson": {"type": "FeatureCollection", "features": []},
        "polygon_count": 0,
    }


# ---------------------------------------------------------------------------
# 3. 4-Class Concordance Matrix, Conflict Causes & Top Potential/Conflict Zones
# ---------------------------------------------------------------------------
def _extract_top_zones(
    mask: np.ndarray,
    score_arr: np.ndarray,
    master_grid: dict[str, Any],
    *,
    label_prefix: str,
    min_area_ha: float = 0.5,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    res_m = float(master_grid["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    min_px = max(1, int(math.ceil(float(min_area_ha) / cell_area_ha)))

    labeled, nfeat = ndimage_label(np.asarray(mask, dtype=bool), structure=np.ones((3, 3), dtype=np.int32))
    if nfeat == 0:
        return []

    counts = np.bincount(labeled.ravel())
    qual = np.where(counts[1:] >= min_px)[0] + 1
    if qual.size == 0:
        return []

    x_coords = np.asarray(master_grid["x_coords"], dtype=np.float64)
    y_coords = np.asarray(master_grid["y_coords"], dtype=np.float64)
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True)

    zones: list[dict[str, Any]] = []
    for zid in qual:
        zm = labeled == zid
        area_ha = float(np.sum(zm)) * cell_area_ha
        sc = score_arr[zm]
        sc_fin = sc[np.isfinite(sc)]
        mean_sc = float(np.mean(sc_fin)) if sc_fin.size else 0.0
        rows, cols = np.where(zm)
        ce = float(np.mean(x_coords[cols]))
        cn = float(np.mean(y_coords[rows]))
        clon, clat = to_wgs.transform(ce, cn)
        zones.append(
            {
                "area_ha": round(area_ha, 2),
                "mean_score": round(mean_sc, 1),
                "centroid_d96": (round(ce, 1), round(cn, 1)),
                "centroid_wgs84": (round(float(clat), 5), round(float(clon), 5)),
                "sort_key": area_ha * (1.0 + mean_sc / 100.0),
            }
        )

    zones.sort(key=lambda z: z["sort_key"], reverse=True)
    out: list[dict[str, Any]] = []
    for idx, z in enumerate(zones[:top_n], start=1):
        out.append(
            {
                "rank": idx,
                "label": f"{label_prefix} #{idx}",
                "area_ha": z["area_ha"],
                "mean_score": z["mean_score"],
                "centroid_d96": z["centroid_d96"],
                "centroid_wgs84": z["centroid_wgs84"],
            }
        )
    return out


def run_opn_comparison(
    spatial_bundle: dict[str, Any],
    mcda_result: dict[str, Any],
    opn_gdf: gpd.GeoDataFrame | None = None,
    *,
    suitability_threshold: float = 65.0,
    include_mixed_cu: bool = True,
) -> dict[str, Any]:
    """Compare MCDA suitability against official OPN (or informative proxy) on the unified EPSG:3794 grid."""
    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    aoi_mask_raw = spatial_bundle.get("aoi_mask")
    aoi_mask = np.asarray(aoi_mask_raw, dtype=bool) if aoi_mask_raw is not None else np.ones((h, w), dtype=bool)
    total_aoi_ha = max(1e-6, float(np.sum(aoi_mask)) * cell_area_ha)

    # 3-Tier OPN Priority Chain:
    # 1. Explicit user-uploaded OPN in current session
    # 2. Local municipality OPN from data/<obcina>/opn_nrp.* (already in spatial_bundle)
    # 3. Auto-discovered Whole-Slovenia PIS OPN from GitHub Releases (bbox-clipped)
    # 4. Informative proxy fallback ONLY if none of 1-3 exist
    eff_gdf = opn_gdf
    opn_provenance: dict[str, Any] = {
        "tier": "proxy",
        "is_github_release": False,
        "source_name": "Informativni proxy OPN (obstoječa pozidava + 50 m pas)",
        "downloaded_date": "",
        "release_tag": "",
        "asset_name": "",
    }
    if eff_gdf is not None and not eff_gdf.empty:
        opn_provenance = {
            "tier": "upload",
            "is_github_release": False,
            "source_name": "Ročno naložen uradni OPN (NRP)",
            "downloaded_date": "",
            "release_tag": "",
            "asset_name": "",
        }
    else:
        bundle_opn = (spatial_bundle.get("vectors") or {}).get("opn_gdf")
        if bundle_opn is not None and not bundle_opn.empty:
            eff_gdf = bundle_opn
            gh_meta = spatial_bundle.get("opn_github_meta")
            if isinstance(gh_meta, dict) and gh_meta.get("is_github_release"):
                opn_provenance = dict(gh_meta)
                opn_provenance["tier"] = "github_release"
            else:
                opn_provenance = {
                    "tier": "local",
                    "is_github_release": False,
                    "source_name": str(spatial_bundle.get("opn_provenance") or "Lokalni uradni občinski OPN (data/)"),
                    "downloaded_date": "",
                    "release_tag": "",
                    "asset_name": "",
                }
        else:
            gh_meta = fetch_github_release_opn_path()
            if gh_meta is not None and gh_meta.get("path"):
                gh_gdf, _gh_err = load_opn_for_aoi(gh_meta["path"], mg["bbox_3794"])
                if gh_gdf is not None and not gh_gdf.empty:
                    eff_gdf = gh_gdf
                    opn_provenance = dict(gh_meta)
                    opn_provenance["tier"] = "github_release"

    if eff_gdf is not None and not eff_gdf.empty:
        opn_layer = classify_opn_gdf(eff_gdf, mg, include_mixed_cu=include_mixed_cu)
        if opn_provenance.get("is_github_release"):
            opn_layer["opn_source_label"] = (
                f"Uradni OPN ({opn_provenance['source_name']} · "
                f"Datum prenosa: {opn_provenance.get('downloaded_date', '22. 12. 2026')})"
            )
    else:
        opn_layer = build_opn_proxy_layer(spatial_bundle)

    opn_res = np.asarray(opn_layer["opn_residential_mask"], dtype=bool) & aoi_mask
    excl_mask = np.asarray(mcda_result["exclusion_mask"], dtype=bool)
    score_arr = np.asarray(mcda_result["suitability_score"].values, dtype=np.float32)

    thresh = float(suitability_threshold)
    model_suitable = aoi_mask & (~excl_mask) & np.isfinite(score_arr) & (score_arr >= thresh)

    # 4-Class Concordance Grid (uint8 1..4 inside aoi_mask, 0 = transparent outside)
    conc = np.where(aoi_mask, 4, 0).astype(np.uint8)
    conc[aoi_mask & opn_res & model_suitable] = 1        # Skladno
    conc[aoi_mask & (~opn_res) & model_suitable] = 2     # Neizkoriščen potencial
    conc[aoi_mask & opn_res & (~model_suitable)] = 3     # Konflikt / Odstopanje

    c1_px = int(np.sum(conc == 1))
    c2_px = int(np.sum(conc == 2))
    c3_px = int(np.sum(conc == 3))
    c4_px = int(np.sum(conc == 4))

    concordant_ha = c1_px * cell_area_ha
    potential_ha = c2_px * cell_area_ha
    conflict_ha = c3_px * cell_area_ha
    other_ha = c4_px * cell_area_ha

    opn_residential_ha = concordant_ha + conflict_ha
    model_suitable_ha = concordant_ha + potential_ha
    union_ha = concordant_ha + potential_ha + conflict_ha

    opn_validated_pct = (concordant_ha / opn_residential_ha * 100.0) if opn_residential_ha > 0 else 0.0
    model_covered_by_opn_pct = (concordant_ha / model_suitable_ha * 100.0) if model_suitable_ha > 0 else 0.0
    jaccard_iou_pct = (concordant_ha / union_ha * 100.0) if union_ha > 0 else 0.0

    class_rows: list[dict[str, Any]] = []
    for cid, px, a_ha in (
        (1, c1_px, concordant_ha),
        (2, c2_px, potential_ha),
        (3, c3_px, conflict_ha),
        (4, c4_px, other_ha),
    ):
        spec = CONCORDANCE_CLASSES[cid]
        class_rows.append(
            {
                "class_id": cid,
                "label_sl": spec["label_sl"],
                "short_sl": spec["short_sl"],
                "hex": spec["hex"],
                "pixels": px,
                "area_ha": round(a_ha, 2),
                "area_km2": round(a_ha / 100.0, 4),
                "pct_aoi": round((a_ha / max(1e-6, total_aoi_ha)) * 100.0, 2),
            }
        )

    # Conflict Cause Breakdown (for Class 3 pixels)
    conflict_mask = conc == 3
    rasters = spatial_bundle.get("rasters") or {}

    def _r(key: str, default: float = 0.0) -> np.ndarray:
        da = rasters.get(key)
        return np.asarray(da.values, dtype=np.float32) if da is not None else np.full((h, w), default, dtype=np.float32)

    m_bldg = (_r("existing_buildings_mask", 0.0) > 0.5) | (_r("builtup_mask", 0.0) > 0.5)
    fl = _r("flood_hazard_score", 0.0)
    if fl.size and float(np.nanmax(fl)) <= 1.05:
        fl = fl * 100.0
    m_flood = np.nan_to_num(fl, nan=0.0) >= 55.0
    ls = _r("landslide_hazard_score", 0.0)
    if ls.size and float(np.nanmax(ls)) <= 1.05:
        ls = ls * 100.0
    m_land = np.nan_to_num(ls, nan=0.0) >= 55.0
    max_slp = float((mcda_result.get("constraints_used") or {}).get("max_slope_deg", 20.0))
    m_steep = np.isfinite(_r("slope_deg", 0.0)) & (_r("slope_deg", 0.0) > max_slp)
    m_low_score = (~excl_mask) & np.isfinite(score_arr) & (score_arr < thresh)

    conflict_causes: list[dict[str, Any]] = []
    denom_c = max(1, c3_px)
    for cname, cmask in (
        ("Obstoječe stavbe in pozidava", conflict_mask & m_bldg),
        ("Poplavna nevarnost", conflict_mask & m_flood),
        (f"Strma pobočja (> {max_slp:.0f}°)", conflict_mask & m_steep),
        ("Plazljivost terena", conflict_mask & m_land),
        (f"Nižja MCDA ocena (< {thresh:.0f}, brez trde omejitve)", conflict_mask & m_low_score),
    ):
        px_c = int(np.sum(cmask))
        conflict_causes.append(
            {
                "vzrok": cname,
                "area_ha": round(px_c * cell_area_ha, 2),
                "pct_conflict": round((px_c / denom_c) * 100.0, 1) if c3_px > 0 else 0.0,
            }
        )

    # Per-NRP-Code Breakdown (when official OPN is present)
    nrp_breakdown: list[dict[str, Any]] = []
    if opn_layer["opn_code_grid"] is not None and opn_layer["id_to_code"]:
        cgrid = opn_layer["opn_code_grid"]
        score_zeroed = mcda_result.get("suitability_score_zeroed", np.nan_to_num(score_arr, nan=0.0))
        for cid, (code_str, grp_key) in opn_layer["id_to_code"].items():
            cm = cgrid == cid
            px_n = int(np.sum(cm))
            if px_n == 0:
                continue
            sc_v = score_arr[cm]
            sc_fin = sc_v[np.isfinite(sc_v)]
            mean_mcda = round(float(np.mean(sc_fin)), 1) if sc_fin.size else round(float(np.mean(score_zeroed[cm])), 1)
            a_ha = px_n * cell_area_ha
            nrp_breakdown.append(
                {
                    "Oznaka NRP": code_str,
                    "Skupina": NRP_GROUP_LABELS_SL.get(grp_key, grp_key),
                    "Površina [ha]": round(a_ha, 2),
                    "Delež AOI [%]": round((a_ha / max(1e-6, total_aoi_ha)) * 100.0, 2),
                    "Povpr. MCDA ocena": mean_mcda,
                }
            )
        nrp_breakdown.sort(key=lambda r: r["Površina [ha]"], reverse=True)

    # Top-5 Potential & Conflict Zones
    top_potential = _extract_top_zones(conc == 2, score_arr, mg, label_prefix="Potencial", min_area_ha=0.5, top_n=5)
    top_conflicts = _extract_top_zones(conc == 3, score_arr, mg, label_prefix="Konflikt", min_area_ha=0.5, top_n=5)

    conc_da = xr.DataArray(
        conc,
        coords={"y": mg["y_coords"], "x": mg["x_coords"]},
        dims=("y", "x"),
        name="opn_concordance_class",
    )
    conc_da = conc_da.rio.write_crs("EPSG:3794", inplace=False)
    conc_da = conc_da.rio.write_transform(mg["transform"], inplace=False)

    return {
        "concordance_class": conc_da,
        "opn_residential_mask": opn_res,
        "opn_source_mode": opn_layer["opn_source_mode"],
        "opn_source_label": opn_layer["opn_source_label"],
        "opn_provenance": opn_provenance,
        "opn_gdf_clipped": eff_gdf if (eff_gdf is not None and not eff_gdf.empty) else None,
        "nrp_column": opn_layer["nrp_column"],
        "residential_geojson": opn_layer["residential_geojson"],
        "suitability_threshold": thresh,
        "include_mixed_cu": bool(include_mixed_cu),
        "class_rows": class_rows,
        "conflict_causes": conflict_causes,
        "nrp_breakdown": nrp_breakdown,
        "top_potential_zones": top_potential,
        "top_conflict_zones": top_conflicts,
        "metrics": {
            "total_aoi_ha": round(total_aoi_ha, 2),
            "opn_residential_ha": round(opn_residential_ha, 2),
            "model_suitable_ha": round(model_suitable_ha, 2),
            "concordant_ha": round(concordant_ha, 2),
            "potential_ha": round(potential_ha, 2),
            "conflict_ha": round(conflict_ha, 2),
            "other_ha": round(other_ha, 2),
            "opn_validated_pct": round(opn_validated_pct, 1),
            "model_covered_by_opn_pct": round(model_covered_by_opn_pct, 1),
            "jaccard_iou_pct": round(jaccard_iou_pct, 1),
        },
    }


# ---------------------------------------------------------------------------
# 4. 300 DPI Report-Ready Cartographic Export (PNG & PDF, D96/TM EPSG:3794)
# ---------------------------------------------------------------------------
def render_geonaselje_print_map(
    spatial_bundle: dict[str, Any],
    *,
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    map_type: str = "opn",
    fmt: str = "png",
    dpi: int = 300,
) -> bytes:
    """Render a 300 DPI publication-grade D96/TM (EPSG:3794) map as PNG or PDF bytes."""
    mg = spatial_bundle["master_grid"]
    min_e, min_n, max_e, max_n = [float(v) for v in mg["bbox_3794"]]
    place = mg["municipality_label"]
    res_m = float(mg["resolution_m"])

    if map_type == "opn" and opn_result is not None:
        grid = np.asarray(opn_result["concordance_class"].values, dtype=np.uint8)
        title = f"Karta skladnosti in odstopanj z OPN — {place}"
        subtitle = (
            f"Koordinatni sistem: D96/TM (EPSG:3794) · Mreža: {res_m:.0f} m · "
            f"Vir OPN: {opn_result['opn_source_label']} · Datum: {date.today().isoformat()}"
        )
        cmap = mcolors.ListedColormap(["#0F766E", "#2563EB", "#E11D48", "#E2E8F0"])
        norm = mcolors.BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
        legend_items = [
            (r["hex"], f"{r['short_sl']}\n{r['area_ha']:.1f} ha ({r['pct_aoi']:.1f} %)")
            for r in opn_result["class_rows"]
        ]
        m = opn_result["metrics"]
        footer_stats = (
            f"Skladnost OPN: {m['opn_validated_pct']:.1f} %  |  "
            f"Pokritost modela z OPN: {m['model_covered_by_opn_pct']:.1f} %  |  "
            f"Indeks prekrivanja (IoU): {m['jaccard_iou_pct']:.1f} %"
        )
        markers = opn_result.get("top_potential_zones") or []
        marker_color = "#1D4ED8"
    elif mcda_result is not None:
        grid = np.asarray(mcda_result["suitability_class"].values, dtype=np.uint8)
        title = f"Karta primernosti prostora za stanovanjsko gradnjo (MCDA) — {place}"
        subtitle = (
            f"Koordinatni sistem: D96/TM (EPSG:3794) · Mreža: {res_m:.0f} m · "
            f"DMR: {spatial_bundle.get('dem_source', 'DEM')} · Datum: {date.today().isoformat()}"
        )
        cmap = mcolors.ListedColormap([SUITABILITY_CLASSES[i]["hex"] for i in (1, 2, 3, 4, 5)])
        norm = mcolors.BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
        legend_items = [
            (r["hex"], f"{r['short_sl']}\n{r['area_ha']:.1f} ha ({r['pct_aoi']:.1f} %)")
            for r in reversed(mcda_result["class_areas"])
        ]
        s = mcda_result["summary"]
        footer_stats = (
            f"Najprimernejše (R5): {s['class5_ha']:.1f} ha ({s['class5_pct']:.1f} %)  |  "
            f"Zelo primerno (R4): {s['class4_ha']:.1f} ha ({s['class4_pct']:.1f} %)  |  "
            f"Izključeno: {s['excluded_ha']:.1f} ha ({s['excluded_pct']:.1f} %)"
        )
        markers = mcda_result.get("candidate_sites") or []
        marker_color = "#0F766E"
    else:
        raise ValueError("Provide either mcda_result (for map_type='mcda') or opn_result (for map_type='opn').")

    fig = plt.figure(figsize=(11.69, 8.27), dpi=dpi, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1.15], left=0.08, right=0.97, top=0.87, bottom=0.11, wspace=0.06)
    ax = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[0, 1])

    # Main map raster in exact D96/TM extent
    ax.imshow(
        grid,
        extent=[min_e, max_e, min_n, max_n],
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )

    # Top-5 Candidate / Potential markers
    for mk in markers[:5]:
        ce, cn = mk["centroid_d96"]
        ax.scatter([ce], [cn], s=140, c=marker_color, edgecolors="#FFFFFF", linewidths=1.8, zorder=6)
        ax.text(
            ce,
            cn,
            f"#{mk['rank']}",
            color="#FFFFFF",
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=7,
        )

    ax.set_xlim(min_e, max_e)
    ax.set_ylim(min_n, max_n)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#475569", alpha=0.45)
    ax.set_xlabel("D96/TM Easting E [m]", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_ylabel("D96/TM Northing N [m]", fontsize=9, fontweight="bold", color="#0F172A")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}".replace(",", " ")))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}".replace(",", " ")))
    ax.tick_params(labelsize=8, colors="#334155")

    # Crisp North Arrow (top-right inside map frame)
    ax.annotate(
        "S",
        xy=(0.95, 0.94),
        xytext=(0.95, 0.84),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#0F172A",
        arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
        zorder=8,
    )

    # Metric Scale Bar (bottom-left inside map frame)
    span_m = max_e - min_e
    bar_m = 1000.0 if span_m >= 4000 else (500.0 if span_m >= 1800 else 250.0)
    bar_x0 = min_e + span_m * 0.04
    bar_y0 = min_n + (max_n - min_n) * 0.045
    bar_h = (max_n - min_n) * 0.014
    ax.add_patch(
        mpatches.Rectangle(
            (bar_x0 - span_m * 0.012, bar_y0 - bar_h * 1.4),
            bar_m + span_m * 0.024,
            bar_h * 4.4,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            alpha=0.92,
            zorder=7,
        )
    )
    ax.add_patch(mpatches.Rectangle((bar_x0, bar_y0), bar_m / 2.0, bar_h, facecolor="#0F172A", edgecolor="#0F172A", zorder=8))
    ax.add_patch(mpatches.Rectangle((bar_x0 + bar_m / 2.0, bar_y0), bar_m / 2.0, bar_h, facecolor="#FFFFFF", edgecolor="#0F172A", zorder=8))
    ax.text(bar_x0, bar_y0 + bar_h * 1.5, "0", fontsize=7.5, fontweight="bold", color="#0F172A", ha="left", zorder=9)
    ax.text(bar_x0 + bar_m / 2.0, bar_y0 + bar_h * 1.5, f"{int(bar_m / 2)}", fontsize=7.5, color="#0F172A", ha="center", zorder=9)
    ax.text(bar_x0 + bar_m, bar_y0 + bar_h * 1.5, f"{int(bar_m)} m", fontsize=7.5, fontweight="bold", color="#0F172A", ha="right", zorder=9)

    # Right Legend & Metadata Panel
    ax_leg.axis("off")
    ax_leg.text(0.0, 0.97, "LEGENDA", fontsize=10.5, fontweight="bold", color="#0F172A", va="top")
    y_cur = 0.90
    for hex_c, lbl in legend_items:
        ax_leg.add_patch(mpatches.Rectangle((0.0, y_cur - 0.04), 0.12, 0.045, facecolor=hex_c, edgecolor="#64748B", lw=0.6))
        ax_leg.text(0.16, y_cur - 0.018, lbl, fontsize=8.3, color="#1E293B", va="center", linespacing=1.25)
        y_cur -= 0.11

    if markers:
        y_cur -= 0.03
        ax_leg.text(0.0, y_cur, "KLJUČNA OBMOČJA", fontsize=9.5, fontweight="bold", color="#0F172A", va="top")
        y_cur -= 0.055
        for mk in markers[:5]:
            ax_leg.text(
                0.0,
                y_cur,
                f"#{mk['rank']}  {mk['area_ha']:.2f} ha  (ocena {mk['mean_score']:.1f})",
                fontsize=8.0,
                color="#334155",
                va="top",
            )
            y_cur -= 0.05

    ax_leg.text(
        0.0,
        0.06,
        f"GeoNaselje 3D\nCRS: D96/TM (EPSG:3794)\nPovršina: {mg['area_ha']:.1f} ha\nLočljivost: {res_m:.0f} m",
        fontsize=7.8,
        color="#64748B",
        va="bottom",
        linespacing=1.35,
    )

    # Title, Subtitle & Footer
    fig.text(0.08, 0.945, title, fontsize=14, fontweight="bold", color="#0F172A")
    fig.text(0.08, 0.905, subtitle, fontsize=9, color="#475569")
    fig.text(0.08, 0.025, footer_stats, fontsize=8.8, fontweight="bold", color="#0F766E")

    buf = io.BytesIO()
    out_fmt = "pdf" if str(fmt).lower() == "pdf" else "png"
    fig.savefig(buf, format=out_fmt, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    return buf.getvalue()
