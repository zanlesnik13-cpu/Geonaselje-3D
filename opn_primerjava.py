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

APP_MODE_SPECS: dict[str, dict[str, str]] = {
    "compliant": {
        "key": "compliant",
        "label_sl": "🏗️ Načrtovanje v skladu s prostorskimi akti",
        "short_sl": "🏗️ Načrtovanje po prostorskih aktih",
        "badge_bg": "#ECFDF5",
        "badge_fg": "#065F46",
        "badge_border": "#6EE7B7",
        "desc_sl": (
            "Najprej se preverijo veljavni prostorski akti (OPN/OPPN/DPN), tipologija stavb (A/B/C) in pravni režimi "
            "(karta Dopustnost stanovanjske gradnje). V večkriterijsko izbiro (MCDA) in 3D zasnovo vstopajo IZKLJUČNO "
            "ZELENA (preverjeno dopustna) območja; RUMENA, RDEČA in SIVA območja so samodejno izključena."
        ),
    },
    "evaluate_opn": {
        "key": "evaluate_opn",
        "label_sl": "🔍 Vrednotenje smiselnosti OPN",
        "short_sl": "🔍 Vrednotenje OPN",
        "badge_bg": "#EFF6FF",
        "badge_fg": "#1E40AF",
        "badge_border": "#93C5FD",
        "desc_sl": (
            "OPN ni izključitveni pogoj in ni kriterij v MCDA. Model najprej neodvisno oceni naravno in infrastrukturno "
            "primernost prostora, nato pa rezultat primerja z uradnim OPN (ločeno za nepozidana razvojna zemljišča in "
            "že pozidana naselja), pri čemer se manjkajoči podatki izključijo iz izračuna skladnosti in IoU."
        ),
    },
}

BUILDING_TYPOLOGY_SPECS: dict[str, dict[str, str]] = {
    "A": {
        "key": "A",
        "label_sl": "🏠 Tip A — Individualne stanovanjske hiše",
        "short_sl": "Tip A (Individualne)",
    },
    "B": {
        "key": "B",
        "label_sl": "🏘️ Tip B — Vrstne hiše",
        "short_sl": "Tip B (Vrstne)",
    },
    "C": {
        "key": "C",
        "label_sl": "🏢 Tip C — Večstanovanjski objekti / vila bloki",
        "short_sl": "Tip C (Večstanovanjski)",
    },
}

LEGAL_STATUS_SPECS: dict[str, dict[str, str]] = {
    "absolute_prohibition": {
        "label_sl": "Absolutna prepoved gradnje",
        "short_sl": "Prepoved",
        "hex": "#DC2626",
        "badge": "🔴",
    },
    "conditional": {
        "label_sl": "Pogojno dopustna gradnja",
        "short_sl": "Pogojno dopustno",
        "hex": "#EAB308",
        "badge": "🟡",
    },
    "consent_required": {
        "label_sl": "Potrebne dodatne preveritve / soglasja",
        "short_sl": "Preveritev / soglasje",
        "hex": "#F59E0B",
        "badge": "🟠",
    },
    "no_restriction": {
        "label_sl": "Brez ugotovljenih omejitev",
        "short_sl": "Brez omejitev",
        "hex": "#16A34A",
        "badge": "🟢",
    },
    "missing_data": {
        "label_sl": "Manjkajoči podatki",
        "short_sl": "Manjkajoči podatki",
        "hex": "#94A3B8",
        "badge": "⚪",
    },
}

DOPUSTNOST_CLASSES: dict[int, dict[str, Any]] = {
    1: {
        "code": "ZELENA",
        "label_sl": "ZELENA — Potencialno dopustna gradnja glede na vse preverjene pogoje",
        "short_sl": "ZELENA (Dopustno)",
        "hex": "#16A34A",
        "rgba": (22, 163, 74, 220),
    },
    2: {
        "code": "RUMENA",
        "label_sl": "RUMENA — Pogojno dopustna gradnja oziroma potrebne dodatne preveritve",
        "short_sl": "RUMENA (Pogojno / preveritve)",
        "hex": "#EAB308",
        "rgba": (234, 179, 8, 215),
    },
    3: {
        "code": "RDEČA",
        "label_sl": "RDEČA — Ugotovljena prepoved oziroma nedopustnost načrtovane stanovanjske gradnje",
        "short_sl": "RDEČA (Nedopustno / prepoved)",
        "hex": "#DC2626",
        "rgba": (220, 38, 38, 195),
    },
    4: {
        "code": "SIVA",
        "label_sl": "SIVA — Ni dovolj podatkov za presojo",
        "short_sl": "SIVA (Manjkajoči podatki)",
        "hex": "#94A3B8",
        "rgba": (148, 163, 184, 165),
    },
}

DOPUSTNOST_RGBA_MAP: dict[int, tuple[int, int, int, int]] = {
    0: (0, 0, 0, 0),
    **{k: v["rgba"] for k, v in DOPUSTNOST_CLASSES.items()},
}

CONCORDANCE_CLASSES: dict[int, dict[str, Any]] = {
    1: {
        "label_sl": "ZELENA — Model primerno + OPN stanovanjsko (skladno)",
        "short_sl": "ZELENA: Skladno (OPN + Model)",
        "hex": "#16A34A",
        "rgba": (22, 163, 74, 225),
    },
    2: {
        "label_sl": "MODRA — Model primerno + OPN ni stanovanjsko (potencial zunaj OPN)",
        "short_sl": "MODRA: Potencial zunaj OPN",
        "hex": "#2563EB",
        "rgba": (37, 99, 235, 215),
    },
    3: {
        "label_sl": "ORANŽNA — OPN stanovanjsko + model manj primerno/neprimerno (nepozidano)",
        "short_sl": "ORANŽNA: Odstopanje OPN",
        "hex": "#F97316",
        "rgba": (249, 115, 22, 225),
    },
    4: {
        "label_sl": "SIVA — Model neprimerno + OPN ni stanovanjsko",
        "short_sl": "SIVA: Ostalo nestavbno",
        "hex": "#94A3B8",
        "rgba": (148, 163, 184, 60),
    },
    5: {
        "label_sl": "Manjkajoči podatki (izključeno iz odstotkov skladnosti in IoU)",
        "short_sl": "Manjkajoči podatki",
        "hex": "#E2E8F0",
        "rgba": (226, 232, 240, 150),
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


# ---------------------------------------------------------------------------
# 2b. Structured Spatial-Act Rules DB (data/pip_rules.json)
# ---------------------------------------------------------------------------
PIP_RULES_DEFAULT_PATH: Path = Path(__file__).resolve().parent / "data" / "pip_rules.json"
EUP_COLUMN_CANDIDATES: tuple[str, ...] = (
    "EUP",
    "OZNAKA_EUP",
    "EUP_OZNAKA",
    "EUP_ID",
    "ENOTA",
    "PODENOTA",
    "SIFRA_EUP",
)
OPPN_COLUMN_CANDIDATES: tuple[str, ...] = (
    "OPPN",
    "NACIN_UREJANJA",
    "AKT",
    "VRSTA_AKTA",
    "UREJANJE",
)


def _norm_txt(s: Any) -> str:
    txt = str(s or "").strip().lower()
    for src, dst in (("č", "c"), ("š", "s"), ("ž", "z"), ("–", "-"), ("—", "-")):
        txt = txt.replace(src, dst)
    return re.sub(r"\s+", " ", txt)


def load_pip_rules(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load structured spatial-act PIP rules from ``data/pip_rules.json``."""
    import json

    p = Path(path) if path is not None else PIP_RULES_DEFAULT_PATH
    if not p.exists():
        return []
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        rules = payload.get("rules") if isinstance(payload, dict) else payload
        return [r for r in (rules or []) if isinstance(r, dict)]
    except Exception:
        return []


def resolve_pip_rule(
    pnrp_code: str | None,
    *,
    municipality: str | None = None,
    eup_code: str | None = None,
    act_hint: str | None = None,
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve the best matching spatial-act rule for a (municipality, EUP, PNRP) tuple.

    Never fabricates verified municipal PIP: when only a generic national ``municipality == '*'``
    rule matches, ``verified`` remains ``False`` (unless it is a statutory nationwide ban like K1/V).
    """
    rule_list = rules if rules is not None else load_pip_rules()
    code_clean = re.sub(r"\s+", "", str(pnrp_code or "").strip().upper())
    muni_norm = _norm_txt(municipality)
    eup_clean = str(eup_code or "").strip().upper()
    act_u = str(act_hint or "").strip().upper()

    # Detect DPN / predviden OPPN directly from EUP or act_hint columns if present
    if "DPN" in act_u or eup_clean.startswith("DPN"):
        for r in rule_list:
            if str(r.get("act_type") or "").upper() == "DPN":
                return dict(r)
    if "OPPN" in act_u or "OPPN" in eup_clean:
        for r in rule_list:
            if bool(r.get("oppn_required")):
                if r.get("municipality") == "*" or (muni_norm and _norm_txt(r.get("municipality")) in muni_norm):
                    return dict(r)

    def _muni_matches(r_muni: Any) -> int:
        rm = _norm_txt(r_muni)
        if rm == "*":
            return 1
        if muni_norm and rm and (rm == muni_norm or rm in muni_norm or muni_norm in rm):
            return 2
        return 0

    best_rule: dict[str, Any] | None = None
    best_score = -1

    for r in rule_list:
        m_sc = _muni_matches(r.get("municipality"))
        if m_sc == 0:
            continue
        r_eup = str(r.get("eup_code") or "").strip().upper()
        r_pnrp = re.sub(r"\s+", "", str(r.get("pnrp_code") or "").strip().upper())
        r_act = str(r.get("act_type") or "").upper()

        # Skip generic OPPN/DPN sentinel rows unless EUP/act matched above
        if r_act in ("DPN", "PREDVIDEN OPPN") and not (r_eup and eup_clean and r_eup == eup_clean):
            continue

        eup_sc = 0
        if r_eup:
            if eup_clean and r_eup == eup_clean:
                eup_sc = 40
            else:
                continue

        pnrp_sc = 0
        if r_pnrp == "*":
            pnrp_sc = 5
        elif code_clean and r_pnrp == code_clean:
            pnrp_sc = 30
        elif code_clean and r_pnrp and code_clean.startswith(r_pnrp):
            pnrp_sc = 15 + len(r_pnrp)
        else:
            continue

        total_sc = (m_sc * 100) + eup_sc + pnrp_sc
        if total_sc > best_score:
            best_score = total_sc
            best_rule = r

    if best_rule is not None:
        return dict(best_rule)

    return {
        "municipality": municipality or "*",
        "act_type": "OPN",
        "act_name": "Nepreverjena / neznana namenska raba",
        "eup_code": eup_clean or None,
        "pnrp_code": code_clean or "NEZNANO",
        "allowed_typologies": [],
        "oppn_required": False,
        "conditions_before_oppn": None,
        "pip": None,
        "special_conditions": "Oznaka PNRP ni v bazi preverjenih pravil prostorskih aktov — potrebna je ročna preveritev občinskega odloka.",
        "source_url": "https://pis.eprostor.gov.si/pis/prenos-podatkov",
        "article_ref": "Nepreverjeno",
        "valid_from_date": "",
        "verified": False,
    }


def _detect_optional_col(gdf: gpd.GeoDataFrame, candidates: tuple[str, ...]) -> str | None:
    cols_upper = {str(c).upper(): str(c) for c in gdf.columns if str(c).lower() != "geometry"}
    for cand in candidates:
        if cand in cols_upper:
            return cols_upper[cand]
    return None


def _resolve_official_opn_only(
    spatial_bundle: dict[str, Any],
    opn_gdf: gpd.GeoDataFrame | None = None,
) -> tuple[gpd.GeoDataFrame | None, dict[str, Any]]:
    """Resolve ONLY official OPN sources (1: upload -> 2: local data/ -> 3: GitHub Release). Never returns proxy."""
    mg = spatial_bundle["master_grid"]
    if opn_gdf is not None and not opn_gdf.empty:
        return opn_gdf, {
            "tier": "upload",
            "is_official": True,
            "is_github_release": False,
            "source_name": "Ročno naložen uradni OPN (NRP)",
            "downloaded_date": date.today().strftime("%d. %m. %Y"),
            "release_tag": "",
            "asset_name": "",
        }
    bundle_opn = (spatial_bundle.get("vectors") or {}).get("opn_gdf")
    if bundle_opn is not None and not bundle_opn.empty:
        gh_meta = spatial_bundle.get("opn_github_meta")
        if isinstance(gh_meta, dict) and gh_meta.get("is_github_release"):
            prov = dict(gh_meta)
            prov["tier"] = "github_release"
            prov["is_official"] = True
            return bundle_opn, prov
        return bundle_opn, {
            "tier": "local",
            "is_official": True,
            "is_github_release": False,
            "source_name": str(spatial_bundle.get("opn_provenance") or "Lokalni uradni občinski OPN (data/)"),
            "downloaded_date": "",
            "release_tag": "",
            "asset_name": "",
        }
    gh_meta = fetch_github_release_opn_path()
    if gh_meta is not None and gh_meta.get("path"):
        gh_gdf, _err = load_opn_for_aoi(gh_meta["path"], mg["bbox_3794"])
        if gh_gdf is not None and not gh_gdf.empty:
            prov = dict(gh_meta)
            prov["tier"] = "github_release"
            prov["is_official"] = True
            return gh_gdf, prov
    return None, {
        "tier": "missing",
        "is_official": False,
        "is_github_release": False,
        "source_name": "Uradni OPN ni na voljo (manjkajoči podatki)",
        "downloaded_date": "",
        "release_tag": "",
        "asset_name": "",
    }


# ---------------------------------------------------------------------------
# 2c. 5-Status Legal Constraints Engine & 4-Category Permissibility Map
# ---------------------------------------------------------------------------
def evaluate_permissibility_map(
    spatial_bundle: dict[str, Any],
    opn_gdf: gpd.GeoDataFrame | None = None,
    *,
    building_typology: str = "A",
    pip_rules: list[dict[str, Any]] | None = None,
    include_mixed_cu: bool = True,
) -> dict[str, Any]:
    """Evaluate legal & spatial permissibility for residential building typology A/B/C on the EPSG:3794 grid.

    Produces the 4-category map ``Dopustnost stanovanjske gradnje``:
      1 = ZELENA  (potencialno dopustna gradnja glede na vse preverjene pogoje)
      2 = RUMENA  (pogojno dopustna gradnja oziroma potrebne dodatne preveritve)
      3 = RDEČA   (ugotovljena prepoved oziroma nedopustnost načrtovane stanovanjske gradnje)
      4 = SIVA    (ni dovolj podatkov za presojo)

    CRITICAL: In Mode 1, proxy OPN is NEVER substituted for official OPN verification.
    """
    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    tf = mg["transform"]
    aoi_mask_raw = spatial_bundle.get("aoi_mask")
    aoi_mask = np.asarray(aoi_mask_raw, dtype=bool) if aoi_mask_raw is not None else np.ones((h, w), dtype=bool)
    total_aoi_ha = max(1e-6, float(np.sum(aoi_mask)) * cell_area_ha)
    muni_name = str(mg.get("municipality_label") or "")
    typo = str(building_typology or "A").strip().upper()
    if typo not in ("A", "B", "C"):
        typo = "A"

    rules_db = pip_rules if pip_rules is not None else load_pip_rules()
    eff_opn_gdf, opn_prov = _resolve_official_opn_only(spatial_bundle, opn_gdf=opn_gdf)
    has_official_opn = eff_opn_gdf is not None and not eff_opn_gdf.empty

    rasters = spatial_bundle.get("rasters") or {}

    def _r(key: str, default: float = 0.0) -> np.ndarray:
        da = rasters.get(key)
        return np.asarray(da.values, dtype=np.float32) if da is not None else np.full((h, w), default, dtype=np.float32)

    # --- Base spatial/legal regime masks ---
    m_bldg = ((_r("existing_buildings_mask", 0.0) > 0.5) | (_r("builtup_mask", 0.0) > 0.5)) & aoi_mask
    m_water_body = (_r("water_mask", 0.0) > 0.5) & aoi_mask
    dist_water = _r("dist_water_m", 9999.0)
    # Riparian check: waterbody = prohibition; near-water belt = conditional/consent (explicitly NOT universal 15m statutory limit)
    m_riparian_cond = (~m_water_body) & np.isfinite(dist_water) & (dist_water <= 15.0) & aoi_mask

    has_corr_raster = "transport_corridor_mask" in rasters
    m_carriageway = (_r("roads_carriageway_mask", 0.0) > 0.5) & aoi_mask
    m_transport_corr = ((_r("transport_corridor_mask", 0.0) > 0.5) & (~m_carriageway)) & aoi_mask

    flood_is_off = bool(spatial_bundle.get("flood_is_official")) or (
        "uradni" in str(spatial_bundle.get("flood_provenance") or "").lower()
    )
    fl = _r("flood_hazard_score", 0.0)
    if fl.size and float(np.nanmax(np.nan_to_num(fl, nan=0.0))) <= 1.05:
        fl = fl * 100.0
    m_flood_high = (np.nan_to_num(fl, nan=0.0) >= 65.0) & aoi_mask
    m_flood_med = (np.nan_to_num(fl, nan=0.0) >= 35.0) & (~m_flood_high) & aoi_mask

    land_is_off = bool(spatial_bundle.get("landslide_is_official")) or (
        "uradni" in str(spatial_bundle.get("landslide_provenance") or "").lower()
    )
    ls = _r("landslide_hazard_score", 0.0)
    if ls.size and float(np.nanmax(np.nan_to_num(ls, nan=0.0))) <= 1.05:
        ls = ls * 100.0
    m_land_high = (np.nan_to_num(ls, nan=0.0) >= 65.0) & aoi_mask
    m_land_med = (np.nan_to_num(ls, nan=0.0) >= 35.0) & (~m_land_high) & aoi_mask

    m_forest_wc = (_r("forest_mask", 0.0) > 0.5) & aoi_mask

    # Optional official Slovenian legal regime layers from spatial_bundle["legal_regimes"]
    lr_dict = spatial_bundle.get("legal_regimes") or {}

    def _lr_mask(k: str) -> tuple[bool, np.ndarray, str]:
        ent = lr_dict.get(k) or {}
        if ent.get("available") and ent.get("mask") is not None:
            return True, np.asarray(ent["mask"], dtype=bool) & aoi_mask, str(ent.get("source") or "Uradni sloj")
        return False, np.zeros((h, w), dtype=bool), "Manjkajoči podatki (sloj ni naložen)"

    vvo_ok, m_vvo, vvo_src = _lr_mask("vvo")
    n2k_ok, m_n2k, n2k_src = _lr_mask("natura2000")
    nat_ok, m_nat, nat_src = _lr_mask("nature_protected")
    cul_ok, m_cul, cul_src = _lr_mask("cultural_heritage")
    uti_ok, m_uti, uti_src = _lr_mask("utility_corridors")
    dpn_ok, m_dpn, dpn_src = _lr_mask("dpn")
    oth_ok, m_oth, oth_src = _lr_mask("other_regimes")

    # --- Evaluate OPN polygons against PIP rules for typology A/B/C ---
    # Per-pixel OPN status codes: 0=no_opn_coverage(SIVA), 1=allowed(ZELENA), 2=conditional(RUMENA), 3=prohibited(RDEČA), 4=unverified_oppn(SIVA)
    opn_pixel_status = np.zeros((h, w), dtype=np.uint8)
    opn_k1_mask = np.zeros((h, w), dtype=bool)
    opn_k2_mask = np.zeros((h, w), dtype=bool)
    opn_g_mask = np.zeros((h, w), dtype=bool)
    opn_oppn_excl_mask = np.zeros((h, w), dtype=bool)
    opn_typology_excl_mask = np.zeros((h, w), dtype=bool)
    nrp_col_used: str | None = None
    zones_geojson: dict[str, Any] = {"type": "FeatureCollection", "features": []}

    if has_official_opn and eff_opn_gdf is not None:
        work = eff_opn_gdf.copy()
        if work.crs is None:
            work = work.set_crs(EPSG_D96TM)
        elif str(work.crs).upper() != EPSG_D96TM:
            work = work.to_crs(EPSG_D96TM)
        work = work[work.geometry.notnull() & (~work.geometry.is_empty)].copy()

        nrp_col_used = _detect_nrp_column(work)
        eup_col = _detect_optional_col(work, EUP_COLUMN_CANDIDATES)
        oppn_col = _detect_optional_col(work, OPPN_COLUMN_CANDIDATES)

        status_shapes: list[tuple[Any, int]] = []
        k1_shapes: list[tuple[Any, int]] = []
        k2_shapes: list[tuple[Any, int]] = []
        g_shapes: list[tuple[Any, int]] = []
        oppn_shapes: list[tuple[Any, int]] = []
        typo_excl_shapes: list[tuple[Any, int]] = []

        zone_records: list[tuple[float, Any, dict[str, Any]]] = []
        to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform

        for _, row in work.iterrows():
            geom = row.geometry
            raw_code = row[nrp_col_used] if nrp_col_used else ""
            clean_code, grp = classify_nrp_code(raw_code, include_mixed_cu=include_mixed_cu)
            eup_val = str(row[eup_col]).strip() if (eup_col and row[eup_col] is not None and str(row[eup_col]).strip().lower() not in ("", "nan", "none")) else None
            act_val = str(row[oppn_col]).strip() if (oppn_col and row[oppn_col] is not None and str(row[oppn_col]).strip().lower() not in ("", "nan", "none")) else None

            rule = resolve_pip_rule(
                clean_code,
                municipality=muni_name,
                eup_code=eup_val,
                act_hint=act_val,
                rules=rules_db,
            )
            allowed_t = [str(t).upper() for t in (rule.get("allowed_typologies") or [])]
            oppn_req = bool(rule.get("oppn_required"))
            cond_before = rule.get("conditions_before_oppn")
            act_type = str(rule.get("act_type") or "OPN")

            if clean_code.startswith("K1"):
                k1_shapes.append((geom, 1))
            elif clean_code.startswith("K2"):
                k2_shapes.append((geom, 1))
            elif clean_code.startswith("G"):
                g_shapes.append((geom, 1))

            excl_reasons: list[str] = []
            cond_notes: list[str] = []

            if act_type.upper() == "DPN":
                z_stat = 3
                excl_reasons.append("Območje DPN — stanovanjska gradnja ni dopustna brez skladnosti z DPN.")
            elif oppn_req:
                if cond_before and any(tok in str(cond_before).lower() for tok in ("ni dopust", "prepoved", "ne dopušča")):
                    z_stat = 3
                    oppn_shapes.append((geom, 1))
                    excl_reasons.append(f"Predviden OPPN: {cond_before}")
                elif not cond_before:
                    z_stat = 4
                    excl_reasons.append("Predviden OPPN — pogoji gradnje pred sprejetjem OPPN niso preverjeni (nepreverjeno).")
                else:
                    z_stat = 2
                    cond_notes.append(f"Predviden OPPN: {cond_before}")
            elif not allowed_t:
                z_stat = 3
                excl_reasons.append(f"Namenska raba {clean_code} ne dopušča načrtovane stanovanjske gradnje.")
            elif typo not in allowed_t:
                z_stat = 3
                typo_excl_shapes.append((geom, 1))
                excl_reasons.append(
                    f"Tipologija {typo} ({BUILDING_TYPOLOGY_SPECS[typo]['short_sl']}) na območju {clean_code} ni dopustna "
                    f"(dopustni tipi: {', '.join(allowed_t)})."
                )
            elif clean_code.startswith("CU") and not include_mixed_cu:
                z_stat = 3
                excl_reasons.append("Centralne dejavnosti (CU) so izključene iz stanovanjske rabe.")
            elif clean_code.startswith("CU"):
                z_stat = 2
                cond_notes.append("Mešana raba CU — potrebna preveritev obveznega deleža centralnih dejavnosti.")
            else:
                z_stat = 1

            status_shapes.append((geom, z_stat))
            if not rule.get("verified"):
                cond_notes.append("Občinsko specifični PIP niso verificirani (uporabljena splošna državna pravila PNRP).")

            zone_records.append(
                (
                    float(geom.area),
                    geom,
                    {
                        "pnrp": clean_code,
                        "eup": eup_val or "Ni podatka (ni v sloju)",
                        "act_type": act_type,
                        "act_name": str(rule.get("act_name") or "OPN"),
                        "allowed_typologies": ", ".join(allowed_t) if allowed_t else "Brez (nedopustno)",
                        "opn_status": z_stat,
                        "excl_reasons": excl_reasons,
                        "cond_notes": cond_notes,
                        "special_conditions": str(rule.get("special_conditions") or ""),
                        "verified": bool(rule.get("verified")),
                        "source": opn_prov.get("source_name", "Uradni OPN"),
                        "valid_date": str(opn_prov.get("downloaded_date") or rule.get("valid_from_date") or "Ni podatka"),
                        "article_ref": str(rule.get("article_ref") or "Ni podatka"),
                        "source_url": str(rule.get("source_url") or ""),
                    },
                )
            )

        if status_shapes:
            opn_pixel_status = rasterize(status_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8)
        if k1_shapes:
            opn_k1_mask = rasterize(k1_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8) > 0
        if k2_shapes:
            opn_k2_mask = rasterize(k2_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8) > 0
        if g_shapes:
            opn_g_mask = rasterize(g_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8) > 0
        if oppn_shapes:
            opn_oppn_excl_mask = rasterize(oppn_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8) > 0
        if typo_excl_shapes:
            opn_typology_excl_mask = rasterize(typo_excl_shapes, out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8) > 0

    # --- Combine into 4 strict Permissibility categories (1=ZELENA, 2=RUMENA, 3=RDEČA, 4=SIVA) ---
    # Absolute non-OPN prohibitions
    abs_prohib_non_opn = (
        m_bldg
        | m_water_body
        | m_carriageway
        | (m_flood_high if flood_is_off else np.zeros((h, w), dtype=bool))
        | (m_land_high if land_is_off else np.zeros((h, w), dtype=bool))
        | m_dpn
    )
    # Conditional / consent-required spatial restrictions (NEVER treated as automatic ban!)
    cond_non_opn = (
        m_riparian_cond
        | m_transport_corr
        | (m_flood_med if flood_is_off else m_flood_high)
        | (m_land_med if land_is_off else m_land_high)
        | m_vvo
        | m_n2k
        | m_nat
        | m_cul
        | m_uti
        | m_oth
        | (m_forest_wc & (opn_pixel_status == 1))
    )

    perm = np.zeros((h, w), dtype=np.uint8)
    if not has_official_opn:
        # CRITICAL: Without official OPN, NEVER substitute proxy OPN!
        # Known absolute bans -> RDEČA (3); everything else in AOI -> SIVA (4: missing OPN data)
        perm[aoi_mask] = 4
        perm[aoi_mask & abs_prohib_non_opn] = 3
    else:
        # Start with SIVA (4) for pixels outside OPN coverage or unverified OPPN
        perm[aoi_mask] = 4
        perm[aoi_mask & (opn_pixel_status == 1)] = 1
        perm[aoi_mask & (opn_pixel_status == 2)] = 2
        perm[aoi_mask & (opn_pixel_status == 3)] = 3
        perm[aoi_mask & (opn_pixel_status == 4)] = 4
        # Overlay conditional/consent regimes onto ZELENA -> RUMENA (2)
        perm[aoi_mask & (perm == 1) & cond_non_opn] = 2
        # Overlay absolute prohibitions onto everything -> RDEČA (3)
        perm[aoi_mask & abs_prohib_non_opn] = 3

    # Build strict M_dopustnost (1 ONLY on ZELENA pixels!)
    m_dopustnost = (perm == 1) & aoi_mask

    # Class summary rows
    class_rows: list[dict[str, Any]] = []
    for cid in (1, 2, 3, 4):
        px_n = int(np.sum(perm == cid))
        a_ha = px_n * cell_area_ha
        sp = DOPUSTNOST_CLASSES[cid]
        class_rows.append(
            {
                "class_id": cid,
                "code": sp["code"],
                "label_sl": sp["label_sl"],
                "short_sl": sp["short_sl"],
                "hex": sp["hex"],
                "pixels": px_n,
                "area_ha": round(a_ha, 2),
                "pct_aoi": round((a_ha / total_aoi_ha) * 100.0, 2),
            }
        )

    # --- 5-Status Legal Regime Audit Table (ALL checked regimes, transparent missing_data) ---
    def _ha(m: np.ndarray) -> float:
        return round(float(np.sum(m & aoi_mask)) * cell_area_ha, 2)

    regime_summary: list[dict[str, Any]] = [
        {
            "key": "opn_nrp",
            "regime_sl": f"Namenska raba (OPN / PNRP za Tip {typo})",
            "legal_status": (
                "missing_data"
                if not has_official_opn
                else ("no_restriction" if int(np.sum(opn_pixel_status == 1)) > 0 else "absolute_prohibition")
            ),
            "area_ha": _ha(opn_pixel_status == 3) if has_official_opn else round(total_aoi_ha, 2),
            "source": opn_prov["source_name"],
            "note": (
                f"Uradni OPN preverjen za Tip {typo} (dopustno: {_ha(opn_pixel_status == 1):.1f} ha, "
                f"nedopustno: {_ha(opn_pixel_status == 3):.1f} ha, predviden OPPN izklj.: {_ha(opn_oppn_excl_mask):.1f} ha)."
                if has_official_opn
                else "Uradni OPN manjka — proxy se v Načinu 1 NE uporablja kot pravna presoja (vsa območja = SIVA)."
            ),
        },
        {
            "key": "existing_builtup",
            "regime_sl": "Obstoječe stavbe in pozidava",
            "legal_status": "absolute_prohibition" if np.any(m_bldg) else "no_restriction",
            "area_ha": _ha(m_bldg),
            "source": "OpenStreetMap + ESA WorldCover 10 m",
            "note": "Obstoječi objekti so izključeni iz nove pozidave.",
        },
        {
            "key": "transport_corridors",
            "regime_sl": "Ceste, železnice in kategorizirani varovalni pasovi",
            "legal_status": (
                "conditional"
                if (np.any(m_transport_corr) or np.any(m_carriageway))
                else ("no_restriction" if has_corr_raster else "missing_data")
            ),
            "area_ha": _ha(m_carriageway | m_transport_corr),
            "source": "OpenStreetMap (kategorizirani pasovi po ZCes-2 / ZZelP: AC 40 m, G1 25 m, R 15 m, L 5–10 m, žel. 15 m)",
            "note": "Vozišče/tir = prepoved; širina varovalnega pasu je odvisna od kategorije ceste/proge (ni enotna).",
        },
        {
            "key": "water_riparian",
            "regime_sl": "Vodotoki in priobalna zemljišča (ZV-1)",
            "legal_status": (
                "absolute_prohibition" if np.any(m_water_body) else ("conditional" if np.any(m_riparian_cond) else "no_restriction")
            ),
            "area_ha": _ha(m_water_body | m_riparian_cond),
            "source": "OSM vodotoki + ESA WorldCover (orientacijski pregled; uradni red vodotoka po ZV-1 ni naložen)",
            "note": "Vodno telo = absolutna prepoved. Priobalno zemljišče po ZV-1 je odvisno od reda vodotoka (1. red: 15 m / 40 m zunaj naselja; 2. red: 5 m) — 15 m pas je le orientacijsko opozorilo, ne splošna zakonska meja!",
        },
        {
            "key": "flood_hazard",
            "regime_sl": "Poplavna nevarnost (DRSV)",
            "legal_status": (
                ("absolute_prohibition" if np.any(m_flood_high) else ("conditional" if np.any(m_flood_med) else "no_restriction"))
                if flood_is_off
                else "missing_data"
            ),
            "area_ha": _ha(m_flood_high | m_flood_med),
            "source": str(spatial_bundle.get("flood_provenance") or "Manjkajoči uradni sloj DRSV"),
            "note": (
                "Uradni sloj DRSV: visoka ogroženost = prepoved, srednja/nizka = pogojno."
                if flood_is_off
                else "Uradni sloj DRSV ni naložen (prikazan je le informativni model DEM + vodotoki; območja z modelnim tveganjem označena pogojno)."
            ),
        },
        {
            "key": "landslide_hazard",
            "regime_sl": "Plazljivost in erozijska ogroženost (GeoZS)",
            "legal_status": (
                ("absolute_prohibition" if np.any(m_land_high) else ("conditional" if np.any(m_land_med) else "no_restriction"))
                if land_is_off
                else "missing_data"
            ),
            "area_ha": _ha(m_land_high | m_land_med),
            "source": str(spatial_bundle.get("landslide_provenance") or "Manjkajoči uradni sloj GeoZS"),
            "note": (
                "Uradni sloj GeoZS: velika verjetnost plazov = prepoved, zmerna = pogojno."
                if land_is_off
                else "Uradni sloj GeoZS ni naložen (uporabljen informativni približek naklona > 18°)."
            ),
        },
        {
            "key": "vvo",
            "regime_sl": "Vodovarstvena območja (VVO)",
            "legal_status": ("consent_required" if np.any(m_vvo) else "no_restriction") if vvo_ok else "missing_data",
            "area_ha": _ha(m_vvo) if vvo_ok else 0.0,
            "source": vvo_src,
            "note": "Na VVO I velja strog režim, na VVO II/III so potrebni vodni pogoji in soglasje DRSV." if vvo_ok else "Sloj VVO ni naložen — varstveni režim ni preverjen.",
        },
        {
            "key": "agricultural_land",
            "regime_sl": "Kmetijska zemljišča (K1 / K2)",
            "legal_status": (
                ("absolute_prohibition" if np.any(opn_k1_mask | opn_k2_mask) else "no_restriction")
                if has_official_opn
                else "missing_data"
            ),
            "area_ha": _ha(opn_k1_mask | opn_k2_mask) if has_official_opn else 0.0,
            "source": opn_prov["source_name"] if has_official_opn else "Manjkajoči uradni OPN",
            "note": f"K1: {_ha(opn_k1_mask):.1f} ha, K2: {_ha(opn_k2_mask):.1f} ha (nedopustna stanovanjska gradnja po ZKZ)." if has_official_opn else "K1/K2 ni mogoče pravno preveriti brez uradnega OPN.",
        },
        {
            "key": "forests",
            "regime_sl": "Gozdovi in varovalni gozdovi (G)",
            "legal_status": (
                "absolute_prohibition"
                if (has_official_opn and np.any(opn_g_mask))
                else ("consent_required" if np.any(m_forest_wc) else "no_restriction")
            ),
            "area_ha": _ha(opn_g_mask if has_official_opn else m_forest_wc),
            "source": f"{opn_prov['source_name']} + ESA WorldCover" if has_official_opn else "ESA WorldCover (brez uradnega sloja varovalnih gozdov ZGS)",
            "note": "Gozd (G) v OPN = prepoved; dejanska drevesna pokrovnost znotraj stavbnega OPN zahteva soglasje ZGS.",
        },
        {
            "key": "natura2000",
            "regime_sl": "Natura 2000",
            "legal_status": ("consent_required" if np.any(m_n2k) else "no_restriction") if n2k_ok else "missing_data",
            "area_ha": _ha(m_n2k) if n2k_ok else 0.0,
            "source": n2k_src,
            "note": "Natura 2000 ni samodejna prepoved, temveč zahteva presojo sprejemljivosti (ZRSVN)." if n2k_ok else "Sloj Natura 2000 ni naložen — presoja vplivov na naravo ni preverjena.",
        },
        {
            "key": "nature_protected",
            "regime_sl": "Naravne vrednote in zavarovana območja",
            "legal_status": ("conditional" if np.any(m_nat) else "no_restriction") if nat_ok else "missing_data",
            "area_ha": _ha(m_nat) if nat_ok else 0.0,
            "source": nat_src,
            "note": "Potrebni naravovarstveni pogoji in soglasje ZRSVN." if nat_ok else "Sloj naravnih vrednot / zavarovanih območij ni naložen.",
        },
        {
            "key": "cultural_heritage",
            "regime_sl": "Kulturna dediščina (RKD)",
            "legal_status": ("consent_required" if np.any(m_cul) else "no_restriction") if cul_ok else "missing_data",
            "area_ha": _ha(m_cul) if cul_ok else 0.0,
            "source": cul_src,
            "note": "Kulturna dediščina ni samodejna prepoved, zahteva pa kulturnovarstvene pogoje in soglasje ZVKDS." if cul_ok else "Sloj RKD ni naložen — varstvo kulturne dediščine ni preverjeno.",
        },
        {
            "key": "utility_corridors",
            "regime_sl": "Koridorji daljnovodov in plinovodov (GJI)",
            "legal_status": ("conditional" if np.any(m_uti) else "no_restriction") if uti_ok else "missing_data",
            "area_ha": _ha(m_uti) if uti_ok else 0.0,
            "source": uti_src,
            "note": "Potrebno soglasje upravljavca energetske infrastrukture." if uti_ok else "Sloj koridorjev GJI ni naložen.",
        },
        {
            "key": "dpn",
            "regime_sl": "Območja državnih prostorskih načrtov (DPN)",
            "legal_status": ("absolute_prohibition" if np.any(m_dpn) else "no_restriction") if dpn_ok else "missing_data",
            "area_ha": _ha(m_dpn) if dpn_ok else 0.0,
            "source": dpn_src,
            "note": "Območja DPN so izključena iz občinskega stanovanjskega načrtovanja." if dpn_ok else "Sloj DPN ni naložen.",
        },
        {
            "key": "other_regimes",
            "regime_sl": "Drugi evidentirani pravni režimi",
            "legal_status": ("conditional" if np.any(m_oth) else "no_restriction") if oth_ok else "missing_data",
            "area_ha": _ha(m_oth) if oth_ok else 0.0,
            "source": oth_src,
            "note": "Preverjeni dodatni pravni režimi." if oth_ok else "Dodatni lokalni pravni režimi niso naloženi.",
        },
    ]

    # Build interactive GeoJSON zone inspection features (up to 250 largest OPN zones with full metadata + ALL detected restrictions)
    if has_official_opn and zone_records:
        zone_records.sort(key=lambda t: t[0], reverse=True)
        to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
        feats: list[dict[str, Any]] = []
        for _area, geom, meta in zone_records[:250]:
            try:
                zmask = rasterize([(geom, 1)], out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8) > 0
                zmask = zmask & aoi_mask
                if not np.any(zmask):
                    continue
                # Collect ALL detected restrictions inside this polygon (never hide secondary restrictions!)
                detected_restr: list[str] = list(meta["cond_notes"])
                if np.any(zmask & m_bldg):
                    detected_restr.append("Obstoječe stavbe/pozidava")
                if np.any(zmask & m_water_body):
                    detected_restr.append("Površinska voda (absolutna prepoved)")
                if np.any(zmask & m_riparian_cond):
                    detected_restr.append("Priobalni pas vodotoka (orient. 15 m — preveriti red po ZV-1)")
                if np.any(zmask & (m_carriageway | m_transport_corr)):
                    detected_restr.append("Varovalni pas ceste / železnice (ZCes-2 / ZZelP)")
                if np.any(zmask & m_flood_high):
                    detected_restr.append("Poplavna nevarnost — visoka" + ("" if flood_is_off else " (informativni model)"))
                elif np.any(zmask & m_flood_med):
                    detected_restr.append("Poplavna nevarnost — zmerna")
                if np.any(zmask & m_land_high):
                    detected_restr.append("Plazljivost terena — visoka" + ("" if land_is_off else " (informativni model)"))
                if np.any(zmask & m_vvo):
                    detected_restr.append("Vodovarstveno območje (VVO)")
                if np.any(zmask & m_n2k):
                    detected_restr.append("Natura 2000 (potrebna presoja ZRSVN)")
                if np.any(zmask & m_nat):
                    detected_restr.append("Naravna vrednota / zavarovano območje")
                if np.any(zmask & m_cul):
                    detected_restr.append("Kulturna dediščina (potrebno soglasje ZVKDS)")
                if np.any(zmask & m_uti):
                    detected_restr.append("Koridor daljnovoda / plinovoda")
                if np.any(zmask & m_dpn):
                    detected_restr.append("Območje DPN")
                if np.any(zmask & m_forest_wc) and meta["opn_status"] == 1:
                    detected_restr.append("Dejanska drevesna pokrovnost (preveriti soglasje ZGS)")

                # Dominant final permissibility class inside this polygon
                p_vals = perm[zmask]
                if np.any(p_vals == 1):
                    dom_cls = 1
                elif np.any(p_vals == 2):
                    dom_cls = 2
                elif np.any(p_vals == 4):
                    dom_cls = 4
                else:
                    dom_cls = 3

                simp = geom.simplify(max(res_m * 0.6, 4.0), preserve_topology=True)
                gw = shapely_transform(to_wgs, simp)
                feats.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(gw),
                        "properties": {
                            "kategorija": DOPUSTNOST_CLASSES[dom_cls]["short_sl"],
                            "hex": DOPUSTNOST_CLASSES[dom_cls]["hex"],
                            "pnrp": meta["pnrp"],
                            "eup": meta["eup"],
                            "akt": f"{meta['act_type']} — {meta['act_name']}",
                            "tipologije": meta["allowed_typologies"],
                            "omejitve": "; ".join(detected_restr) if detected_restr else "Brez zaznanih dodatnih omejitev v naloženih slojih",
                            "razlogi_izkljucitve": "; ".join(meta["excl_reasons"]) if meta["excl_reasons"] else "Brez izključitve po OPN",
                            "posebni_pogoji": meta["special_conditions"] or "—",
                            "pip_status": "Preverjeno" if meta["verified"] else "Nepreverjeno (splošna državna pravila PNRP)",
                            "vir": meta["source"],
                            "datum": meta["valid_date"],
                            "clen": meta["article_ref"],
                            "povezava": meta["source_url"],
                        },
                    }
                )
            except Exception:
                continue
        zones_geojson = {"type": "FeatureCollection", "features": feats}

    perm_da = xr.DataArray(
        perm,
        coords={"y": mg["y_coords"], "x": mg["x_coords"]},
        dims=("y", "x"),
        name="dopustnost_stanovanjske_gradnje",
    )
    perm_da = perm_da.rio.write_crs("EPSG:3794", inplace=False)
    perm_da = perm_da.rio.write_transform(mg["transform"], inplace=False)

    missing_regime_names = [r["regime_sl"] for r in regime_summary if r["legal_status"] == "missing_data"]

    return {
        "permissibility_class": perm_da,
        "m_dopustnost": m_dopustnost,
        "building_typology": typo,
        "has_official_opn": has_official_opn,
        "opn_provenance": opn_prov,
        "nrp_column": nrp_col_used,
        "class_rows": class_rows,
        "regime_summary": regime_summary,
        "missing_regime_names": missing_regime_names,
        "zones_geojson": zones_geojson,
        "metrics": {
            "total_aoi_ha": round(total_aoi_ha, 2),
            "zelena_ha": class_rows[0]["area_ha"],
            "rumena_ha": class_rows[1]["area_ha"],
            "rdeca_ha": class_rows[2]["area_ha"],
            "siva_ha": class_rows[3]["area_ha"],
            "zelena_pct": class_rows[0]["pct_aoi"],
            "rumena_pct": class_rows[1]["pct_aoi"],
            "rdeca_pct": class_rows[2]["pct_aoi"],
            "siva_pct": class_rows[3]["pct_aoi"],
        },
    }


def build_permissibility_map(
    spatial_bundle: dict[str, Any],
    perm_result: dict[str, Any],
    *,
    opacity: float = 0.72,
    height: int = 470,
) -> Any:
    """Build interactive Leaflet map 'Dopustnost stanovanjske gradnje' with collapsible LayerControl & rich zone tooltips."""
    import folium
    from map_overlay import build_satellite_slippy_map, raster_to_map_overlay_png

    mg = spatial_bundle["master_grid"]
    uri, bounds = raster_to_map_overlay_png(
        perm_result["permissibility_class"],
        src_epsg="EPSG:3794",
        is_rgb=False,
        discrete_rgba_map=DOPUSTNOST_RGBA_MAP,
        max_width=1400,
    )
    typo = perm_result.get("building_typology", "A")
    overlays = [
        {
            "name": f"⚖️ Dopustnost stanovanjske gradnje (Tip {typo})",
            "image": uri,
            "bounds": bounds,
            "opacity": float(opacity),
            "show": True,
            "zindex": 12,
        }
    ]
    fmap = build_satellite_slippy_map(
        center_lat=mg["center_lat"],
        center_lon=mg["center_lon"],
        basemap_mode="satellite",
        overlay_layers=overlays,
        aoi_bbox_4326=mg["bbox_4326"],
        aoi_polygon_geojson=spatial_bundle.get("aoi_polygon_wgs84"),
        aoi_bbox_3794=mg["bbox_3794"],
        aoi_metric_crs="EPSG:3794",
        aoi_outline_label=f"Območje presoje dopustnosti ({mg['municipality_label']}, D96/TM)",
        height=height,
        lang="sl",
        add_layer_control=False,
    )

    z_gj = perm_result.get("zones_geojson") or {}
    if z_gj.get("features"):
        fg_z = folium.FeatureGroup(name="🔎 Podrobnosti območij (OPN / EUP / omejitve)", show=True)
        tooltip = folium.GeoJsonTooltip(
            fields=[
                "kategorija",
                "pnrp",
                "eup",
                "akt",
                "tipologije",
                "omejitve",
                "razlogi_izkljucitve",
                "posebni_pogoji",
                "pip_status",
                "vir",
                "datum",
                "clen",
            ],
            aliases=[
                "Presoja:",
                "NRP:",
                "EUP:",
                "Prostorski akt:",
                "Dopustne tipologije:",
                "Zaznane omejitve:",
                "Razlogi izključitve:",
                "Posebni pogoji:",
                "Status PIP:",
                "Vir podatkov:",
                "Datum / veljavnost:",
                "Pravna podlaga:",
            ],
            sticky=False,
            style=(
                "background-color:#FFFFFF;color:#0F172A;border:1px solid #CBD5E1;border-radius:8px;"
                "padding:8px 10px;font-size:11.5px;max-width:360px;white-space:normal;"
                "box-shadow:0 4px 14px rgba(15,23,42,0.18);"
            ),
        )
        folium.GeoJson(
            z_gj,
            style_function=lambda f: {
                "color": (f.get("properties") or {}).get("hex", "#334155"),
                "weight": 1.2,
                "fillColor": (f.get("properties") or {}).get("hex", "#94A3B8"),
                "fillOpacity": 0.04,
            },
            highlight_function=lambda _f: {
                "weight": 2.8,
                "color": "#0F172A",
                "fillOpacity": 0.16,
            },
            tooltip=tooltip,
        ).add_to(fg_z)
        fg_z.add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def run_opn_comparison(
    spatial_bundle: dict[str, Any],
    mcda_result: dict[str, Any],
    opn_gdf: gpd.GeoDataFrame | None = None,
    *,
    suitability_threshold: float = 65.0,
    include_mixed_cu: bool = True,
    mode: str = "evaluate_opn",
) -> dict[str, Any]:
    """Compare independent MCDA suitability against official OPN (Mode 2) on the unified EPSG:3794 grid.

    In Mode 2 (``evaluate_opn``):
    - Separates already built-up settlements from undeveloped development land so existing
      neighborhoods are NOT misclassified as poor OPN planning decisions.
    - Separates missing-data cells (Class 5) and excludes them strictly from concordance % and IoU %.
    - If official OPN is missing, marks ``is_actual_opn_evaluation = False`` (never mislabeling proxy
      as an actual municipal OPN evaluation).
    """
    mg = spatial_bundle["master_grid"]
    h, w = int(mg["height"]), int(mg["width"])
    res_m = float(mg["resolution_m"])
    cell_area_ha = (res_m * res_m) / 10000.0
    aoi_mask_raw = spatial_bundle.get("aoi_mask")
    aoi_mask = np.asarray(aoi_mask_raw, dtype=bool) if aoi_mask_raw is not None else np.ones((h, w), dtype=bool)
    total_aoi_ha = max(1e-6, float(np.sum(aoi_mask)) * cell_area_ha)

    # Resolve official OPN (1: upload -> 2: local data/ -> 3: GitHub Release)
    eff_gdf, off_prov = _resolve_official_opn_only(spatial_bundle, opn_gdf=opn_gdf)
    is_official = eff_gdf is not None and not eff_gdf.empty

    if is_official and eff_gdf is not None:
        opn_provenance = dict(off_prov)
        opn_layer = classify_opn_gdf(eff_gdf, mg, include_mixed_cu=include_mixed_cu)
        if opn_provenance.get("is_github_release"):
            opn_layer["opn_source_label"] = (
                f"Uradni OPN ({opn_provenance['source_name']} · "
                f"Datum prenosa: {opn_provenance.get('downloaded_date', '22. 12. 2026')})"
            )
    else:
        opn_provenance = {
            "tier": "missing",
            "is_official": False,
            "is_github_release": False,
            "source_name": "Uradni OPN ni naložen (manjkajoči podatki za vrednotenje OPN)",
            "downloaded_date": "",
            "release_tag": "",
            "asset_name": "",
        }
        opn_layer = build_opn_proxy_layer(spatial_bundle)

    rasters = spatial_bundle.get("rasters") or {}

    def _r(key: str, default: float = 0.0) -> np.ndarray:
        da = rasters.get(key)
        return np.asarray(da.values, dtype=np.float32) if da is not None else np.full((h, w), default, dtype=np.float32)

    opn_res = np.asarray(opn_layer["opn_residential_mask"], dtype=bool) & aoi_mask
    excl_mask = np.asarray(mcda_result["exclusion_mask"], dtype=bool)
    score_arr = np.asarray(mcda_result["suitability_score"].values, dtype=np.float32)
    thresh = float(suitability_threshold)

    # Separate already built-up urban fabric from undeveloped land
    m_bldg = ((_r("existing_buildings_mask", 0.0) > 0.5) | (_r("builtup_mask", 0.0) > 0.5)) & aoi_mask
    m_undeveloped = aoi_mask & (~m_bldg)

    # Identify missing-data cells: no valid DEM/score OR missing official OPN coverage
    if is_official:
        opn_group_grid = np.asarray(opn_layer["opn_group_grid"], dtype=np.uint8)
        has_opn_cov = opn_group_grid > 0
        elev_fin = np.isfinite(_r("elevation_m", np.nan))
        missing_mask = aoi_mask & ((~has_opn_cov) | (~elev_fin))
    else:
        # Official OPN is completely missing: mark all AOI pixels as missing OPN data for concordance/IoU
        missing_mask = aoi_mask.copy()

    evaluable_mask = aoi_mask & (~missing_mask)
    already_builtup_opn_mask = evaluable_mask & opn_res & m_bldg
    already_builtup_opn_ha = float(np.sum(already_builtup_opn_mask)) * cell_area_ha

    # Undeveloped evaluation mask for Mode 2 concordance (existing buildings are NOT misclassified as poor OPN!)
    model_suitable = evaluable_mask & (~excl_mask) & np.isfinite(score_arr) & (score_arr >= thresh)

    # 5-Class Concordance Grid (1=ZELENA, 2=MODRA, 3=ORANŽNA, 4=SIVA, 5=Manjkajoči podatki, 0=outside AOI)
    conc = np.zeros((h, w), dtype=np.uint8)
    conc[evaluable_mask] = 4  # SIVA default
    conc[evaluable_mask & opn_res & (model_suitable | m_bldg)] = 1  # ZELENA (existing built-up residential is NOT a bad OPN decision!)
    conc[evaluable_mask & (~opn_res) & model_suitable & m_undeveloped] = 2  # MODRA (undeveloped potential outside OPN)
    conc[evaluable_mask & opn_res & (~model_suitable) & m_undeveloped] = 3  # ORANŽNA (undeveloped planned residential rated low/unsuitable)
    conc[missing_mask] = 5  # Manjkajoči podatki

    c1_px = int(np.sum(conc == 1))
    c2_px = int(np.sum(conc == 2))
    c3_px = int(np.sum(conc == 3))
    c4_px = int(np.sum(conc == 4))
    c5_px = int(np.sum(conc == 5))

    concordant_ha = c1_px * cell_area_ha
    potential_ha = c2_px * cell_area_ha
    conflict_ha = c3_px * cell_area_ha
    other_ha = c4_px * cell_area_ha
    missing_ha = c5_px * cell_area_ha
    evaluable_ha = max(0.0, concordant_ha + potential_ha + conflict_ha + other_ha)

    opn_residential_ha = concordant_ha + conflict_ha
    opn_undeveloped_res_ha = max(0.0, opn_residential_ha - already_builtup_opn_ha)
    model_suitable_ha = concordant_ha + potential_ha
    union_ha = concordant_ha + potential_ha + conflict_ha

    # Exclude missing-data cells strictly from concordance % and IoU % denominators
    opn_validated_pct = (concordant_ha / opn_residential_ha * 100.0) if (is_official and opn_residential_ha > 0) else 0.0
    model_covered_by_opn_pct = (concordant_ha / model_suitable_ha * 100.0) if (is_official and model_suitable_ha > 0) else 0.0
    jaccard_iou_pct = (concordant_ha / union_ha * 100.0) if (is_official and union_ha > 0) else 0.0

    denom_eval_ha = max(1e-6, evaluable_ha) if evaluable_ha > 0 else total_aoi_ha
    class_rows: list[dict[str, Any]] = []
    for cid, px, a_ha in (
        (1, c1_px, concordant_ha),
        (2, c2_px, potential_ha),
        (3, c3_px, conflict_ha),
        (4, c4_px, other_ha),
        (5, c5_px, missing_ha),
    ):
        spec = CONCORDANCE_CLASSES[cid]
        pct_val = (a_ha / total_aoi_ha) * 100.0 if cid == 5 else ((a_ha / denom_eval_ha) * 100.0 if evaluable_ha > 0 else 0.0)
        class_rows.append(
            {
                "class_id": cid,
                "label_sl": spec["label_sl"],
                "short_sl": spec["short_sl"],
                "hex": spec["hex"],
                "pixels": px,
                "area_ha": round(a_ha, 2),
                "area_km2": round(a_ha / 100.0, 4),
                "pct_aoi": round(pct_val, 2),
            }
        )

    # Likely Deviation Reasons (for ORANŽNA Class 3 AND MODRA Class 2)
    conflict_mask = conc == 3
    potential_mask = conc == 2
    fl = _r("flood_hazard_score", 0.0)
    if fl.size and float(np.nanmax(np.nan_to_num(fl, nan=0.0))) <= 1.05:
        fl = fl * 100.0
    m_flood = np.nan_to_num(fl, nan=0.0) >= 55.0
    ls = _r("landslide_hazard_score", 0.0)
    if ls.size and float(np.nanmax(np.nan_to_num(ls, nan=0.0))) <= 1.05:
        ls = ls * 100.0
    m_land = np.nan_to_num(ls, nan=0.0) >= 55.0
    max_slp = float((mcda_result.get("constraints_used") or {}).get("max_slope_deg", 20.0))
    m_steep = np.isfinite(_r("slope_deg", 0.0)) & (_r("slope_deg", 0.0) > max_slp)
    m_far_infra = np.isfinite(_r("dist_roads_m", 0.0)) & (_r("dist_roads_m", 0.0) > 400.0)
    m_low_score = (~excl_mask) & np.isfinite(score_arr) & (score_arr < thresh)

    # Identify K1/G inside MODRA (why good land might NOT be in OPN!)
    m_k1_pot = np.zeros((h, w), dtype=bool)
    m_g_pot = np.zeros((h, w), dtype=bool)
    if opn_layer["opn_code_grid"] is not None and opn_layer["id_to_code"]:
        cgrid = opn_layer["opn_code_grid"]
        for cid_k, (code_s, _gk) in opn_layer["id_to_code"].items():
            if code_s.startswith("K1"):
                m_k1_pot |= (cgrid == cid_k)
            elif code_s.startswith("G"):
                m_g_pot |= (cgrid == cid_k)

    lr_dict = spatial_bundle.get("legal_regimes") or {}
    m_prot = np.zeros((h, w), dtype=bool)
    for rk in ("natura2000", "nature_protected", "cultural_heritage", "vvo"):
        if (lr_dict.get(rk) or {}).get("mask") is not None:
            m_prot |= np.asarray(lr_dict[rk]["mask"], dtype=bool)

    conflict_causes: list[dict[str, Any]] = []
    denom_c = max(1, c3_px)
    explained_c3 = np.zeros((h, w), dtype=bool)
    for cname, cmask in (
        ("Poplavna nevarnost", conflict_mask & m_flood),
        (f"Strma pobočja (> {max_slp:.0f}°)", conflict_mask & m_steep),
        ("Plazljivost terena", conflict_mask & m_land),
        ("Manjkajoča prometna/komunalna infrastruktura (> 400 m)", conflict_mask & m_far_infra),
        (f"Nižja MCDA ocena (< {thresh:.0f}, omejitve modela/kriterijev)", conflict_mask & m_low_score),
    ):
        px_c = int(np.sum(cmask))
        explained_c3 |= cmask
        conflict_causes.append(
            {
                "vzrok": cname,
                "area_ha": round(px_c * cell_area_ha, 2),
                "pct_conflict": round((px_c / denom_c) * 100.0, 1) if c3_px > 0 else 0.0,
            }
        )
    unexplained_c3 = int(np.sum(conflict_mask & (~explained_c3)))
    if unexplained_c3 > 0:
        conflict_causes.append(
            {
                "vzrok": "Razlog ni znan (potrebna terenska/pravna preveritev)",
                "area_ha": round(unexplained_c3 * cell_area_ha, 2),
                "pct_conflict": round((unexplained_c3 / denom_c) * 100.0, 1) if c3_px > 0 else 0.0,
            }
        )

    # Likely reasons why suitable land (MODRA) is outside residential OPN
    potential_reasons: list[dict[str, Any]] = []
    denom_p = max(1, c2_px)
    explained_p = np.zeros((h, w), dtype=bool)
    for pname, pmask in (
        ("Varovanje najboljših kmetijskih zemljišč (K1)", potential_mask & m_k1_pot),
        ("Gozdna zemljišča v OPN (G)", potential_mask & m_g_pot),
        ("Varstvo narave / kulturne dediščine / VVO", potential_mask & m_prot),
    ):
        px_p = int(np.sum(pmask))
        explained_p |= pmask
        if px_p > 0:
            potential_reasons.append(
                {
                    "vzrok": pname,
                    "area_ha": round(px_p * cell_area_ha, 2),
                    "pct_potential": round((px_p / denom_p) * 100.0, 1) if c2_px > 0 else 0.0,
                }
            )
    unexplained_p = int(np.sum(potential_mask & (~explained_p)))
    if unexplained_p > 0:
        potential_reasons.append(
            {
                "vzrok": "Razlog ni znan (strateške odločitve občine, lastništvo ali manjkajoči pravni režimi)",
                "area_ha": round(unexplained_p * cell_area_ha, 2),
                "pct_potential": round((unexplained_p / denom_p) * 100.0, 1) if c2_px > 0 else 0.0,
            }
        )

    # Per-NRP-Code Breakdown (when official OPN is present)
    nrp_breakdown: list[dict[str, Any]] = []
    if is_official and opn_layer["opn_code_grid"] is not None and opn_layer["id_to_code"]:
        cgrid = opn_layer["opn_code_grid"]
        score_zeroed = mcda_result.get("suitability_score_zeroed", np.nan_to_num(score_arr, nan=0.0))
        for cid, (code_str, grp_key) in opn_layer["id_to_code"].items():
            cm = (cgrid == cid) & aoi_mask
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
    top_conflicts = _extract_top_zones(conc == 3, score_arr, mg, label_prefix="Odstopanje", min_area_ha=0.5, top_n=5)

    conc_da = xr.DataArray(
        conc,
        coords={"y": mg["y_coords"], "x": mg["x_coords"]},
        dims=("y", "x"),
        name="opn_concordance_class",
    )
    conc_da = conc_da.rio.write_crs("EPSG:3794", inplace=False)
    conc_da = conc_da.rio.write_transform(mg["transform"], inplace=False)

    return {
        "mode": mode,
        "is_actual_opn_evaluation": bool(is_official),
        "concordance_class": conc_da,
        "opn_residential_mask": opn_res,
        "opn_source_mode": "official" if is_official else "missing",
        "opn_source_label": opn_layer["opn_source_label"] if is_official else "Uradni OPN ni naložen (vrednotenje OPN ni mogoče)",
        "opn_provenance": opn_provenance,
        "opn_gdf_clipped": eff_gdf if is_official else None,
        "nrp_column": opn_layer["nrp_column"] if is_official else None,
        "residential_geojson": opn_layer["residential_geojson"] if is_official else {"type": "FeatureCollection", "features": []},
        "suitability_threshold": thresh,
        "include_mixed_cu": bool(include_mixed_cu),
        "class_rows": class_rows,
        "conflict_causes": conflict_causes,
        "potential_reasons": potential_reasons,
        "nrp_breakdown": nrp_breakdown,
        "top_potential_zones": top_potential,
        "top_conflict_zones": top_conflicts,
        "metrics": {
            "total_aoi_ha": round(total_aoi_ha, 2),
            "evaluable_ha": round(evaluable_ha, 2),
            "missing_data_ha": round(missing_ha, 2),
            "missing_data_pct": round((missing_ha / total_aoi_ha) * 100.0, 1),
            "opn_residential_ha": round(opn_residential_ha, 2),
            "opn_undeveloped_res_ha": round(opn_undeveloped_res_ha, 2),
            "already_builtup_opn_ha": round(already_builtup_opn_ha, 2),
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
