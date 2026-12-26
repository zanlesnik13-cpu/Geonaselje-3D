"""
prostorski_podatki.py — Unified Slovenian D96/TM (EPSG:3794) Spatial Factor Engine for GeoNaselje 3D.

Supports two precision tiers:
1. High-Detail Primary Municipalities (10 m default, 5 m when official ARSO LiDAR DMR is present):
   - Šempeter–Vrtojba (data/sempeter_vrtojba/)
   - Ravne na Koroškem (data/ravne_na_koroskem/)
2. All-Slovenia Mode (any municipality, town, or clicked point in Slovenia):
   - Adaptive 10 m (radius <= 3000 m) / 20 m (radius > 3000 m) D96/TM grid.

All raster layers (terrain, solar insolation, Sentinel-2 NDVI/NDBI/RGB, ESA WorldCover 10 m,
OSM Euclidean metric distances, and DRSV/GeoZS/OPN layers or transparent proxies) are aligned
pixel-for-pixel onto the exact same EPSG:3794 master grid.
"""

from __future__ import annotations

import gc
import io
import logging
import math
import os
import tempfile
import time
import unicodedata
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

import geopandas as gpd
import numpy as np
import odc.stac
import planetary_computer
import rasterio
import requests
import rioxarray  # noqa: F401
import xarray as xr
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt, uniform_filter
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.ops import transform as shapely_transform

from analize import apply_scl_mask, compute_index
from geodezija_crs import (
    EPSG_D96TM,
    EPSG_WGS84,
    bbox_from_point_d96tm,
    transform_coords,
)
from stac_loader import (
    get_stac_catalog,
    load_copernicus_dem,
    load_landsat_scene,
    load_sentinel2_scene,
    search_landsat,
    search_sentinel2,
)

logger = logging.getLogger(__name__)

# Optional Streamlit caching decorator (safe when imported outside Streamlit runtime)
try:
    import streamlit as _st

    _cache_data = _st.cache_data
except Exception:  # pragma: no cover

    def _cache_data(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator


# ---------------------------------------------------------------------------
# Constants, Municipality Profiles & All-Slovenia Presets
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "data"

TARGET_CRS = "EPSG:3794"
OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)

PROVENANCE_OFFICIAL_HAZARD = "Uradni sloj (DRSV / GeoZS)"
PROVENANCE_PROXY_HAZARD = "Informativni model (DEM + OSM)"

MUNICIPALITY_PROFILES: dict[str, dict[str, Any]] = {
    "sempeter_vrtojba": {
        "key": "sempeter_vrtojba",
        "name": "Šempeter–Vrtojba",
        "region": "Goriška",
        "lat": 45.9275,
        "lon": 13.6408,
        "default_radius_m": 2400,
        "folder": "data/sempeter_vrtojba",
        "tier": "high_detail",
        "description_sl": (
            "Primarna testna občina v spodnji Vipavski dolini (ravninski in terasasti svet, "
            "bližina Nove Gorice, Vrtojbica, visoka osončenost)."
        ),
        "aliases": (
            "sempeter-vrtojba",
            "sempeter vrtojba",
            "sempeter",
            "sempetru",
            "sempetra",
            "vrtojba",
            "vrtojbi",
            "vrtojbo",
            "sempetru-vrtojbi",
            "sempetru vrtojbi",
        ),
    },
    "ravne_na_koroskem": {
        "key": "ravne_na_koroskem",
        "name": "Ravne na Koroškem",
        "region": "Koroška",
        "lat": 46.5435,
        "lon": 14.9690,
        "default_radius_m": 2800,
        "folder": "data/ravne_na_koroskem",
        "tier": "high_detail",
        "description_sl": (
            "Primarna testna občina v Mežiški dolini (razgiban predalpski relief, reka Meža, "
            "izrazite razlike v naklonih, osončenosti in plazljivosti)."
        ),
        "aliases": (
            "ravne na koroskem",
            "ravnah na koroskem",
            "ravne",
            "ravnah",
            "koroskem",
            "koroska",
        ),
    },
}

SLOVENIA_PRESETS: dict[str, dict[str, Any]] = {
    "nova_gorica": {
        "name": "Nova Gorica",
        "lat": 45.9560,
        "lon": 13.6484,
        "default_radius_m": 2500,
        "aliases": ("nova gorica", "novi gorici", "novo gorico", "nove gorice"),
    },
    "ljubljana": {
        "name": "Ljubljana",
        "lat": 46.0569,
        "lon": 14.5058,
        "default_radius_m": 3000,
        "aliases": ("ljubljana", "ljubljani", "ljubljano", "ljubljane"),
    },
    "maribor": {
        "name": "Maribor",
        "lat": 46.5547,
        "lon": 15.6459,
        "default_radius_m": 3000,
        "aliases": ("maribor", "mariboru", "maribora"),
    },
    "celje": {
        "name": "Celje",
        "lat": 46.2397,
        "lon": 15.2677,
        "default_radius_m": 2800,
        "aliases": ("celje", "celju", "celja"),
    },
    "kranj": {
        "name": "Kranj",
        "lat": 46.2389,
        "lon": 14.3556,
        "default_radius_m": 2800,
        "aliases": ("kranj", "kranju", "kranja"),
    },
    "koper": {
        "name": "Koper",
        "lat": 45.5481,
        "lon": 13.7302,
        "default_radius_m": 2500,
        "aliases": ("koper", "kopru", "kopra"),
    },
    "novo_mesto": {
        "name": "Novo mesto",
        "lat": 45.8040,
        "lon": 15.1689,
        "default_radius_m": 2800,
        "aliases": ("novo mesto", "novem mestu", "novega mesta"),
    },
}

WORLDCOVER_CLASSES: dict[int, dict[str, Any]] = {
    10: {"label_sl": "Gozd / drevesa", "rgba": (0, 100, 0, 215)},
    20: {"label_sl": "Grmičevje", "rgba": (255, 187, 34, 200)},
    30: {"label_sl": "Travniki / pašniki", "rgba": (255, 255, 76, 200)},
    40: {"label_sl": "Njive / kmetijske površine", "rgba": (240, 150, 255, 200)},
    50: {"label_sl": "Pozidana območja", "rgba": (220, 38, 38, 220)},
    60: {"label_sl": "Gola tla / skalovje", "rgba": (180, 180, 180, 200)},
    70: {"label_sl": "Sneg / led", "rgba": (240, 240, 240, 200)},
    80: {"label_sl": "Vodne površine", "rgba": (0, 100, 200, 220)},
    90: {"label_sl": "Mokrišča", "rgba": (0, 150, 160, 210)},
    95: {"label_sl": "Mangrove", "rgba": (0, 207, 117, 200)},
    100: {"label_sl": "Mahovi / lišaji", "rgba": (250, 230, 160, 200)},
}

WORLDCOVER_RGBA_MAP: dict[int, tuple[int, int, int, int]] = {
    code: spec["rgba"] for code, spec in WORLDCOVER_CLASSES.items()
}

# Layer catalog for UI explorer & map rendering
SPATIAL_LAYER_SPECS: dict[str, dict[str, Any]] = {
    "elevation_m": {
        "label": "Višina (DMR) [m n.m.]",
        "short": "Višina (DMR)",
        "unit": "m n.m.",
        "cmap": "terrain",
        "auto_range": True,
        "vmin": 50.0,
        "vmax": 800.0,
        "is_rgb": False,
        "discrete": False,
    },
    "slope_deg": {
        "label": "Naklon terena [°]",
        "short": "Naklon [°]",
        "unit": "°",
        "cmap": "YlOrRd",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 35.0,
        "is_rgb": False,
        "discrete": False,
    },
    "aspect_deg": {
        "label": "Ekspozicija (azimut) [°]",
        "short": "Ekspozicija",
        "unit": "°",
        "cmap": "twilight",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 360.0,
        "is_rgb": False,
        "discrete": False,
    },
    "solar_index": {
        "label": "Indeks osončenosti (0–100)",
        "short": "Osončenost (0–100)",
        "unit": "točk",
        "cmap": "inferno",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 100.0,
        "is_rgb": False,
        "discrete": False,
    },
    "ndvi": {
        "label": "Vegetacija (Sentinel-2 NDVI)",
        "short": "Vegetacija (NDVI)",
        "unit": "NDVI",
        "cmap": "RdYlGn",
        "auto_range": False,
        "vmin": -0.1,
        "vmax": 0.85,
        "is_rgb": False,
        "discrete": False,
    },
    "worldcover": {
        "label": "Pokrovnost tal (ESA WorldCover 10 m)",
        "short": "Pokrovnost (WorldCover)",
        "unit": "razred",
        "cmap": "viridis",
        "auto_range": False,
        "vmin": 10.0,
        "vmax": 100.0,
        "is_rgb": False,
        "discrete": True,
    },
    "dist_roads_m": {
        "label": "Oddaljenost od cest [m]",
        "short": "Oddaljenost od cest [m]",
        "unit": "m",
        "cmap": "viridis_r",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 600.0,
        "is_rgb": False,
        "discrete": False,
    },
    "dist_services_m": {
        "label": "Oddaljenost od javnih storitev [m]",
        "short": "Oddaljenost od storitev [m]",
        "unit": "m",
        "cmap": "plasma_r",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 1500.0,
        "is_rgb": False,
        "discrete": False,
    },
    "flood_hazard_score": {
        "label": "Poplavna nevarnost (0–100)",
        "short": "Poplavna nevarnost",
        "unit": "indeks",
        "cmap": "Blues",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 100.0,
        "is_rgb": False,
        "discrete": False,
    },
    "landslide_hazard_score": {
        "label": "Plazljivost (0–100)",
        "short": "Plazljivost",
        "unit": "indeks",
        "cmap": "OrRd",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 100.0,
        "is_rgb": False,
        "discrete": False,
    },
    "rgb": {
        "label": "Sentinel-2 L2A (True Color RGB)",
        "short": "Sentinel-2 RGB",
        "unit": "RGB",
        "cmap": "viridis",
        "auto_range": False,
        "vmin": 0.0,
        "vmax": 1.0,
        "is_rgb": True,
        "discrete": False,
    },
}


# ---------------------------------------------------------------------------
# Normalization & Geocoding Helpers
# ---------------------------------------------------------------------------
def _norm_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.lower().replace("–", "-").replace("—", "-").split())


def match_municipality_profile(query: str | None) -> dict[str, Any] | None:
    """Match a text query to one of the two High-Detail primary municipalities."""
    norm = _norm_ascii(query or "")
    if not norm:
        return None
    for key, prof in MUNICIPALITY_PROFILES.items():
        if norm == key or norm == _norm_ascii(prof["name"]):
            return prof
        for alias in prof.get("aliases", ()):
            if alias in norm:
                return prof
    return None


def match_slovenia_preset(query: str | None) -> dict[str, Any] | None:
    """Match a text query to a known Slovenian town preset."""
    norm = _norm_ascii(query or "")
    if not norm:
        return None
    for key, preset in SLOVENIA_PRESETS.items():
        if norm == key or norm == _norm_ascii(preset["name"]):
            return preset
        for alias in preset.get("aliases", ()):
            if alias in norm:
                return preset
    return None


def detect_municipality_by_coords(lat: float, lon: float, max_dist_km: float = 2.2) -> str | None:
    """Return high-detail municipality key if ``(lat, lon)`` lies within ``max_dist_km`` of its center."""
    for key, prof in MUNICIPALITY_PROFILES.items():
        dlat = math.radians(float(lat) - float(prof["lat"]))
        dlon = math.radians(float(lon) - float(prof["lon"]))
        a = (
            math.sin(dlat / 2.0) ** 2
            + math.cos(math.radians(float(lat)))
            * math.cos(math.radians(float(prof["lat"])))
            * math.sin(dlon / 2.0) ** 2
        )
        dist_km = 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
        if dist_km <= max_dist_km:
            return key
    return None


def geocode_slovenia_place(query: str, timeout: int = 8) -> dict[str, Any] | None:
    """Resolve any Slovenian municipality/town name to ``{name, lat, lon, municipality_key, default_radius_m}``."""
    raw = str(query or "").strip()
    if not raw:
        return None

    prof = match_municipality_profile(raw)
    if prof is not None:
        return {
            "name": prof["name"],
            "lat": float(prof["lat"]),
            "lon": float(prof["lon"]),
            "municipality_key": prof["key"],
            "default_radius_m": int(prof["default_radius_m"]),
        }

    preset = match_slovenia_preset(raw)
    if preset is not None:
        return {
            "name": preset["name"],
            "lat": float(preset["lat"]),
            "lon": float(preset["lon"]),
            "municipality_key": None,
            "default_radius_m": int(preset["default_radius_m"]),
        }

    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": f"{raw}, Slovenia",
                "format": "json",
                "limit": 1,
                "countrycodes": "si",
                "accept-language": "sl",
            },
            headers={"User-Agent": "GeoNaselje-3D/1.0 (geodetic-planning-app)"},
            timeout=timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        if rows:
            top = rows[0]
            lat_v = float(top["lat"])
            lon_v = float(top["lon"])
            disp = str(top.get("display_name") or raw).split(",")[0].strip() or raw
            muni_key = detect_municipality_by_coords(lat_v, lon_v)
            return {
                "name": disp,
                "lat": lat_v,
                "lon": lon_v,
                "municipality_key": muni_key,
                "default_radius_m": 2400 if muni_key == "sempeter_vrtojba" else (2800 if muni_key == "ravne_na_koroskem" else 2500),
            }
    except Exception as exc:
        logger.warning("Nominatim geocoding failed for '%s': %s", raw, exc)

    return None


# Official list of Slovenian municipalities (fallback & instant prefix matching for autocomplete)
SLOVENIAN_MUNICIPALITIES: tuple[str, ...] = (
    "Ajdovščina", "Ankaran", "Apače", "Beltinci", "Benedikt", "Bistrica ob Sotli", "Bled", "Bloke",
    "Bohinj", "Borovnica", "Bovec", "Braslovče", "Brda", "Brezovica", "Brežice", "Cankova", "Celje",
    "Cerklje na Gorenjskem", "Cerknica", "Cerkno", "Cerkvenjak", "Cirkulane", "Črenšovci",
    "Črna na Koroškem", "Črnomelj", "Destrnik", "Divača", "Dobje", "Dobrepolje", "Dobrna",
    "Dobrova - Polhov Gradec", "Dobrovnik", "Dol pri Ljubljani", "Dolenjske Toplice", "Domžale",
    "Dornava", "Dravograd", "Duplek", "Gorenja vas - Poljane", "Gorišnica", "Gorje", "Gornja Radgona",
    "Gornji Grad", "Gornji Petrovci", "Grad", "Grosuplje", "Hajdina", "Hoče - Slivnica", "Hodoš",
    "Horjul", "Hrastnik", "Hrpelje - Kozina", "Idrija", "Ig", "Ilirska Bistrica", "Ivančna Gorica",
    "Izola", "Jesenice", "Jezersko", "Juršinci", "Kamnik", "Kanal", "Kidričevo", "Kobarid", "Kobilje",
    "Kočevje", "Komen", "Komenda", "Koper", "Kostanjevica na Krki", "Kostel", "Kozje", "Kranj",
    "Kranjska Gora", "Križevci", "Krško", "Kungota", "Kuzma", "Laško", "Lenart", "Lendava", "Litija",
    "Ljubljana", "Ljubno", "Ljutomer", "Log - Dragomer", "Logatec", "Loška dolina", "Loški Potok",
    "Lovrenc na Pohorju", "Luče", "Lukovica", "Majšperk", "Makole", "Maribor", "Markovci", "Medvode",
    "Mengeš", "Metlika", "Mežica", "Miklavž na Dravskem polju", "Miren - Kostanjevica", "Mirna",
    "Mirna Peč", "Mislinja", "Mokronog - Trebelno", "Moravče", "Moravske Toplice", "Mozirje",
    "Murska Sobota", "Muta", "Naklo", "Nazarje", "Nova Gorica", "Novo mesto", "Odranci", "Oplotnica",
    "Ormož", "Osilnica", "Pesnica", "Piran", "Pivka", "Podčetrtek", "Podlehnik", "Podvelka",
    "Poljčane", "Polzela", "Postojna", "Prebold", "Preddvor", "Prevalje", "Ptuj", "Puconci",
    "Rače - Fram", "Radeče", "Radenci", "Radlje ob Dravi", "Radovljica", "Ravne na Koroškem",
    "Razkrižje", "Rečica ob Savinji", "Renče - Vogrsko", "Ribnica", "Ribnica na Pohorju",
    "Rogaška Slatina", "Rogašovci", "Rogatec", "Ruše", "Selnica ob Dravi", "Semič", "Sevnica",
    "Sežana", "Slovenj Gradec", "Slovenska Bistrica", "Slovenske Konjice", "Sodražica", "Solčava",
    "Središče ob Dravi", "Starše", "Straža", "Sveta Ana", "Sveta Trojica v Slovenskih goricah",
    "Sveti Andraž v Slovenskih goricah", "Sveti Jurij ob Ščavnici", "Sveti Jurij v Slovenskih goricah",
    "Sveti Tomaž", "Šalovci", "Šempeter–Vrtojba", "Šenčur", "Šentilj", "Šentjernej", "Šentjur",
    "Šentrupert", "Škocjan", "Škofja Loka", "Škofljica", "Šmarje pri Jelšah", "Šmarješke Toplice",
    "Šmartno ob Paki", "Šmartno pri Litiji", "Šoštanj", "Štore", "Tabor", "Tišina", "Tolmin",
    "Trbovlje", "Trebnje", "Trnovska vas", "Trzin", "Tržič", "Turnišče", "Velenje", "Velika Polana",
    "Velike Lašče", "Veržej", "Videm", "Vipava", "Vitanje", "Vodice", "Vojnik", "Vransko", "Vrhnika",
    "Vuzenica", "Zagorje ob Savi", "Zavrč", "Zreče", "Žalec", "Železniki", "Žetale", "Žiri",
    "Žirovnica", "Žužemberk",
)

_SUGGEST_CACHE: dict[tuple[str, str, int], tuple[float, list[dict[str, Any]]]] = {}


def suggest_slovenia_locations(
    query: str,
    mode: str = "municipality",
    limit: int = 6,
    timeout: float = 3.5,
) -> list[dict[str, Any]]:
    """Return live autocomplete suggestions for Slovenian municipalities or places.

    Uses Photon API (restricted to Slovenia bbox ``13.3,45.4,16.6,46.9``) combined with
    the built-in Slovenian municipality list for instant, resilient suggestions.
    """
    raw = str(query or "").strip()
    if len(raw) < 2:
        return []

    q_norm = _norm_ascii(raw)
    eff_mode = "radius" if mode == "radius" else "municipality"
    cache_key = (q_norm, eff_mode, int(limit))
    now_ts = time.time()
    cached = _SUGGEST_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < 3600.0:
        return [dict(item) for item in cached[1]]

    results: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add_item(
        name: str,
        subtitle: str = "",
        lat: float | None = None,
        lon: float | None = None,
        muni_key: str | None = None,
        source: str = "builtin",
    ) -> None:
        clean_name = str(name or "").strip()
        if not clean_name:
            return
        dedup = _norm_ascii(clean_name)
        if dedup in seen_keys:
            return
        seen_keys.add(dedup)
        lbl = f"{clean_name} ({subtitle})" if subtitle else clean_name
        results.append(
            {
                "label": lbl,
                "name": clean_name,
                "subtitle": subtitle,
                "lat": float(lat) if lat is not None else None,
                "lon": float(lon) if lon is not None else None,
                "municipality_key": muni_key,
                "source": source,
            }
        )

    # 1) Built-in Slovenian municipalities (instant prefix first, then substring, then light stem match e.g. Nova -> Novo mesto)
    if eff_mode == "municipality":
        prefix_hits = [m for m in SLOVENIAN_MUNICIPALITIES if _norm_ascii(m).startswith(q_norm)]
        sub_hits = [
            m for m in SLOVENIAN_MUNICIPALITIES
            if q_norm in _norm_ascii(m) and m not in prefix_hits
        ]
        stem_hits: list[str] = []
        if len(q_norm) >= 4:
            stem = q_norm[:-1]
            stem_hits = [
                m for m in SLOVENIAN_MUNICIPALITIES
                if _norm_ascii(m).startswith(stem) and m not in prefix_hits and m not in sub_hits
            ]
        for m in (prefix_hits + sub_hits + stem_hits)[:limit]:
            prof = match_municipality_profile(m)
            preset = match_slovenia_preset(m) if prof is None else None
            _add_item(
                name=m,
                subtitle="Občina · visoka podrobnost" if prof else "Občina (SI)",
                lat=prof["lat"] if prof else (preset["lat"] if preset else None),
                lon=prof["lon"] if prof else (preset["lon"] if preset else None),
                muni_key=prof["key"] if prof else slugify_municipality_name(m),
                source="builtin",
            )

    # 2) Live Photon API restricted to Slovenia bbox (13.3,45.4,16.6,46.9)
    if len(results) < limit or eff_mode == "radius":
        try:
            resp = requests.get(
                "https://photon.komoot.io/api/",
                params={
                    "q": raw,
                    "limit": max(6, int(limit)),
                    "lang": "default",
                    "bbox": "13.3,45.4,16.6,46.9",
                },
                headers={"User-Agent": "GeoNaselje3D/1.0 (geodesy-planning-app)"},
                timeout=timeout,
            )
            if resp.status_code == 200:
                feats = (resp.json() or {}).get("features") or []
                for feat in feats:
                    props = feat.get("properties") or {}
                    geom = feat.get("geometry") or {}
                    coords = geom.get("coordinates") or []
                    if len(coords) < 2:
                        continue
                    lon_v, lat_v = float(coords[0]), float(coords[1])
                    cc = str(props.get("countrycode") or "").upper()
                    if cc and cc != "SI":
                        continue
                    if not (45.4 <= lat_v <= 46.9 and 13.3 <= lon_v <= 16.6):
                        continue
                    name_v = str(props.get("name") or props.get("city") or "").strip()
                    if not name_v:
                        continue
                    # Strip "Občina " prefix for cleaner municipality matching
                    if eff_mode == "municipality" and name_v.lower().startswith("občina "):
                        name_v = name_v[7:].strip()
                    sub_parts = [
                        str(props.get(k) or "").strip()
                        for k in ("city", "county", "state")
                        if props.get(k) and _norm_ascii(str(props.get(k))) != _norm_ascii(name_v)
                    ]
                    sub = ", ".join(dict.fromkeys(sub_parts))[:40] or "Slovenija"
                    mkey = detect_municipality_by_coords(lat_v, lon_v)
                    _add_item(
                        name=name_v,
                        subtitle=sub,
                        lat=lat_v,
                        lon=lon_v,
                        muni_key=mkey,
                        source="photon",
                    )
                    if len(results) >= limit:
                        break
        except Exception as exc:
            logger.debug("Photon autocomplete fallback for '%s': %s", raw, exc)

    # 3) Fallback for radius mode (built-in towns + municipalities, including stem match)
    if eff_mode == "radius" and len(results) < limit:
        stem = q_norm[:-1] if len(q_norm) >= 4 else ""
        for preset in SLOVENIA_PRESETS.values():
            p_norm = _norm_ascii(preset["name"])
            if q_norm in p_norm or (stem and p_norm.startswith(stem)):
                _add_item(
                    name=preset["name"],
                    subtitle="Kraj (SI)",
                    lat=preset["lat"],
                    lon=preset["lon"],
                    muni_key=None,
                    source="builtin",
                )
        for m in SLOVENIAN_MUNICIPALITIES:
            if len(results) >= limit:
                break
            m_norm = _norm_ascii(m)
            if q_norm in m_norm or (stem and m_norm.startswith(stem)):
                prof = match_municipality_profile(m)
                _add_item(
                    name=m,
                    subtitle="Občina / kraj (SI)",
                    lat=prof["lat"] if prof else None,
                    lon=prof["lon"] if prof else None,
                    muni_key=prof["key"] if prof else None,
                    source="builtin",
                )

    out = results[:limit]
    _SUGGEST_CACHE[cache_key] = (now_ts, out)
    return [dict(item) for item in out]



def _recommended_res_for_area_km2(area_km2: float) -> float:
    """Choose a RAM-safe D96/TM grid resolution based on municipality area [km²]."""
    if area_km2 <= 35.0:
        return 10.0
    if area_km2 <= 120.0:
        return 20.0
    if area_km2 <= 280.0:
        return 30.0
    return 40.0


def _assemble_municipality_boundary_result(
    raw_name: str,
    geom_wgs: Any,
    source: str,
    query_hint: str = "",
) -> dict[str, Any] | None:
    """Reproject a WGS84 municipality Polygon/MultiPolygon to EPSG:3794 and build full metadata."""
    from shapely.geometry import mapping as _shp_mapping

    if geom_wgs is None or geom_wgs.is_empty:
        return None
    if geom_wgs.geom_type not in {"Polygon", "MultiPolygon"}:
        return None
    if not geom_wgs.is_valid:
        geom_wgs = geom_wgs.buffer(0)

    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform

    geom_d96 = shapely_transform(to_d96, geom_wgs)
    if not geom_d96.is_valid:
        geom_d96 = geom_d96.buffer(0)
    if geom_d96.is_empty or geom_d96.area < 50_000.0:  # < 5 ha is not a municipality
        return None

    # Gentle 5 m simplification for fast rendering & masking while preserving geodetic accuracy
    geom_d96 = geom_d96.simplify(5.0, preserve_topology=True)
    if not geom_d96.is_valid:
        geom_d96 = geom_d96.buffer(0)

    geom_wgs_clean = shapely_transform(to_wgs, geom_d96)
    area_m2 = float(geom_d96.area)
    area_ha = area_m2 / 10000.0
    area_km2 = area_ha / 100.0

    min_e, min_n, max_e, max_n = [float(v) for v in geom_d96.bounds]
    min_lon, min_lat, max_lon, max_lat = [float(v) for v in geom_wgs_clean.bounds]
    c_d96 = geom_d96.centroid
    c_lon, c_lat = to_wgs(float(c_d96.x), float(c_d96.y))

    clean_name = str(raw_name or query_hint).strip()
    if clean_name and not clean_name.lower().startswith("občin") and not clean_name.lower().startswith("obcin"):
        display_name = f"Občina {clean_name}"
    else:
        display_name = clean_name or "Izbrana občina"

    prof = match_municipality_profile(query_hint or clean_name)
    muni_key = prof["key"] if prof is not None else detect_municipality_by_coords(float(c_lat), float(c_lon), max_dist_km=3.5)

    return {
        "name": display_name,
        "short_name": clean_name.replace("Občina ", "").replace("občina ", "").strip() or display_name,
        "municipality_key": muni_key,
        "polygon_wgs84": _shp_mapping(geom_wgs_clean),
        "polygon_d96": geom_d96,
        "bbox_d96": [min_e, min_n, max_e, max_n],
        "bbox_wgs84": [min_lon, min_lat, max_lon, max_lat],
        "centroid_d96": (round(float(c_d96.x), 1), round(float(c_d96.y), 1)),
        "centroid_wgs84": (round(float(c_lat), 5), round(float(c_lon), 5)),
        "area_km2": round(area_km2, 2),
        "area_ha": round(area_ha, 1),
        "recommended_res_m": _recommended_res_for_area_km2(area_km2),
        "source": source,
    }


@_cache_data(ttl=86400, max_entries=64, show_spinner=False)
def _fetch_municipality_boundary_cached(clean_query: str) -> dict[str, Any] | None:
    """Cached Nominatim -> Overpass admin_level=8 fetcher for Slovenian municipality boundaries."""
    from shapely.geometry import shape as _shp_shape
    from shapely.ops import polygonize as _shp_polygonize, unary_union as _shp_unary_union

    headers = {"User-Agent": "GeoNaselje3D/1.0 (geodesy-research)"}

    # Canonical spelling hints for primary municipalities & common hyphen/accent variants
    prof = match_municipality_profile(clean_query)
    search_variants: list[str] = []
    if prof is not None:
        p_clean = prof["name"].replace("–", "-")
        search_variants.append(f"Občina {p_clean}")
        search_variants.append(p_clean)
    if not clean_query.lower().startswith(("obcin", "občin", "mestna ob")):
        search_variants.append(f"Občina {clean_query}")
        search_variants.append(f"Mestna občina {clean_query}")
    search_variants.append(clean_query)

    # 1. Primary: Nominatim polygon_geojson=1
    seen_q: set[str] = set()
    for q_try in search_variants:
        if q_try in seen_q:
            continue
        seen_q.add(q_try)
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": f"{q_try}, Slovenia",
                    "format": "json",
                    "polygon_geojson": 1,
                    "addressdetails": 1,
                    "countrycodes": "si",
                    "accept-language": "sl",
                    "limit": 8,
                },
                headers=headers,
                timeout=12,
            )
            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list):
                continue

            # Rank polygon candidates: prefer addresstype=='municipality' or type=='administrative'
            best_row = None
            best_score = -1
            for row in rows:
                gj = row.get("geojson")
                if not isinstance(gj, dict) or gj.get("type") not in {"Polygon", "MultiPolygon"}:
                    continue
                addr_t = str(row.get("addresstype") or "").lower()
                row_t = str(row.get("type") or "").lower()
                row_cls = str(row.get("class") or "").lower()
                sc = 0
                if addr_t == "municipality":
                    sc += 50
                if row_t == "administrative":
                    sc += 30
                if row_cls == "boundary":
                    sc += 20
                if "občin" in str(row.get("display_name") or "").lower():
                    sc += 15
                if sc > best_score:
                    best_score = sc
                    best_row = row

            if best_row is not None:
                geom_wgs = _shp_shape(best_row["geojson"])
                disp = str(best_row.get("display_name") or clean_query).split(",")[0].strip()
                res = _assemble_municipality_boundary_result(
                    disp, geom_wgs, source="OSM Nominatim (admin_level=8)", query_hint=clean_query
                )
                if res is not None:
                    return res
        except Exception as exc:
            logger.warning("Nominatim boundary search failed for '%s': %s", q_try, exc)

    # 2. Fallback: Overpass API relation["boundary"="administrative"]["admin_level"="8"]
    norm_q = _norm_ascii(clean_query)
    # Build accent-tolerant regex token from first/main words
    tokens = [t for t in norm_q.replace("-", " ").split() if t not in {"obcina", "mestna", "na", "pri", "v", "ob"}]
    rx_pat = ".*".join(tokens[:2]) if tokens else norm_q
    rx_pat = rx_pat.replace("s", "[sš]").replace("c", "[cč]").replace("z", "[zž]")
    ql = f"""[out:json][timeout:20];
relation["boundary"="administrative"]["admin_level"="8"]["name"~"{rx_pat}",i](45.4,13.3,46.9,16.6);
out geom;"""
    for url in OVERPASS_ENDPOINTS:
        try:
            resp = requests.post(url, data={"data": ql}, headers=headers, timeout=18)
            resp.raise_for_status()
            payload = resp.json()
            rels = [el for el in (payload.get("elements") or []) if el.get("type") == "relation"]
            if not rels:
                continue
            # Prefer exact normalized name match if multiple relations match regex
            rels.sort(
                key=lambda r: (
                    0 if norm_q in _norm_ascii(str((r.get("tags") or {}).get("name") or "")) else 1,
                    len(str((r.get("tags") or {}).get("name") or "")),
                )
            )
            rel = rels[0]
            lines = []
            for mem in rel.get("members") or []:
                if mem.get("type") == "way" and mem.get("role", "outer") in ("outer", ""):
                    gpts = mem.get("geometry") or []
                    if len(gpts) >= 2:
                        lines.append(LineString([(float(pt["lon"]), float(pt["lat"])) for pt in gpts]))
            polys = list(_shp_polygonize(lines))
            if polys:
                merged = _shp_unary_union(polys)
                rel_name = str((rel.get("tags") or {}).get("name") or clean_query)
                res = _assemble_municipality_boundary_result(
                    rel_name, merged, source="OSM Overpass (admin_level=8)", query_hint=clean_query
                )
                if res is not None:
                    return res
        except Exception as exc:
            logger.warning("Overpass boundary fallback failed on %s: %s", url, exc)
            continue

    return None


def fetch_slovenian_municipality_boundary(query: str) -> dict[str, Any] | None:
    """Fetch the official administrative boundary polygon (``admin_level=8``) for any Slovenian municipality.

    Returns a dictionary containing ``name``, ``polygon_wgs84`` (GeoJSON), ``polygon_d96``
    (Shapely in ``EPSG:3794``), ``bbox_d96``, ``bbox_wgs84``, ``centroid_wgs84``, ``area_km2``,
    ``area_ha``, and ``recommended_res_m`` (RAM-safe grid resolution).
    """
    raw = str(query or "").strip()
    if not raw:
        return None
    # Strip optional leading "celotna občina" / "občina"
    cleaned = raw
    for prefix in ("celotna občina ", "celotno občino ", "celotna obcina ", "občina ", "občino ", "obcina "):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    return _fetch_municipality_boundary_cached(cleaned or raw)


# ---------------------------------------------------------------------------
# Dynamic Multi-Municipality Official Data Registry & Drop-In File Detection
# ---------------------------------------------------------------------------
OFFICIAL_LAYER_LABELS_SL: dict[str, str] = {
    "lidar_dmr": "ARSO LiDAR DMR",
    "poplave_drsv": "DRSV Poplave",
    "plazljivost_geozs": "GeoZS Plazljivost",
    "opn_nrp": "OPN Namenska raba",
}


def slugify_municipality_name(name: str | None) -> str:
    """Normalize any Slovenian municipality name (e.g. 'Občina Šempeter–Vrtojba') to a clean folder slug."""
    norm = _norm_ascii(name or "")
    for prefix in ("mestna obcina ", "celotna obcina ", "obcina "):
        if norm.startswith(prefix):
            norm = norm[len(prefix) :].strip()
    slug = "".join(ch if ch.isalnum() else "_" for ch in norm)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def detect_local_official_files(
    municipality_key: str | None,
    *,
    folder_override: Path | str | None = None,
) -> dict[str, Path | None]:
    """Scan ``data/<municipality_slug>/`` for optional official ARSO/DRSV/GeoZS/OPN drop-in files.

    Works dynamically for ANY Slovenian municipality folder inside ``data/`` (normalizing
    diacritics and spaces/hyphens automatically), checking exact canonical filenames first
    and falling back to case-insensitive keyword + extension matching.
    """
    found: dict[str, Path | None] = {
        "lidar_dmr": None,
        "poplave_drsv": None,
        "plazljivost_geozs": None,
        "opn_nrp": None,
    }
    if folder_override is not None:
        folder = Path(folder_override)
    else:
        if not municipality_key:
            return found
        if municipality_key in MUNICIPALITY_PROFILES:
            folder = REPO_ROOT / MUNICIPALITY_PROFILES[municipality_key]["folder"]
        else:
            slug = slugify_municipality_name(municipality_key)
            if not slug:
                return found
            folder = REPO_ROOT / "data" / slug

    if not folder.exists() or not folder.is_dir():
        return found

    exact_candidates = {
        "lidar_dmr": ("lidar_dmr.tif", "lidar_dmr.tiff", "dmr.tif"),
        "poplave_drsv": ("poplave_drsv.geojson", "poplave_drsv.gpkg", "poplave_drsv.zip", "poplave_drsv.tif"),
        "plazljivost_geozs": (
            "plazljivost_geozs.geojson",
            "plazljivost_geozs.gpkg",
            "plazljivost_geozs.zip",
            "plazljivost_geozs.tif",
        ),
        "opn_nrp": ("opn_nrp.geojson", "opn_nrp.gpkg", "opn_nrp.zip"),
    }
    used_paths: set[Path] = set()
    for key, names in exact_candidates.items():
        for fname in names:
            p = folder / fname
            if p.is_file():
                found[key] = p
                used_paths.add(p.resolve())
                break

    # Smart keyword + extension fallback for manually uploaded official files
    keyword_rules: dict[str, tuple[set[str], tuple[str, ...]]] = {
        "poplave_drsv": (
            {".geojson", ".gpkg", ".zip", ".shp", ".tif", ".tiff"},
            ("poplav", "drsv", "flood", "q10", "q100", "q500", "opnv", "vodn"),
        ),
        "plazljivost_geozs": (
            {".geojson", ".gpkg", ".zip", ".shp", ".tif", ".tiff"},
            ("plaz", "geozs", "landslide", "usad", "eroz"),
        ),
        "opn_nrp": (
            {".geojson", ".gpkg", ".zip", ".shp"},
            ("opn", "nrp", "namensk", "raba", "pup", "zoning"),
        ),
        "lidar_dmr": (
            {".tif", ".tiff"},
            ("lidar", "dmr", "dem", "dmt", "relief", "visin", "arso"),
        ),
    }

    all_files = sorted(
        [p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".") and p.name.lower() != "readme.txt"],
        key=lambda p: p.name.lower(),
    )

    for key in ("poplave_drsv", "plazljivost_geozs", "opn_nrp", "lidar_dmr"):
        if found[key] is not None:
            continue
        allowed_exts, keywords = keyword_rules[key]
        for p in all_files:
            if p.resolve() in used_paths:
                continue
            ext = p.suffix.lower()
            if ext not in allowed_exts:
                continue
            stem_norm = _norm_ascii(p.stem)
            if any(kw in stem_norm for kw in keywords):
                found[key] = p
                used_paths.add(p.resolve())
                break

    # Last-resort fallback: if a single unassigned .tif/.tiff remains, treat it as lidar_dmr
    if found["lidar_dmr"] is None:
        unassigned_tifs = [p for p in all_files if p.resolve() not in used_paths and p.suffix.lower() in {".tif", ".tiff"}]
        if len(unassigned_tifs) == 1:
            found["lidar_dmr"] = unassigned_tifs[0]
            used_paths.add(unassigned_tifs[0].resolve())

    return found


LEGAL_REGIME_FILE_RULES: dict[str, tuple[str, tuple[str, ...]]] = {
    "vvo": ("Vodovarstvena območja (VVO)", ("vvo", "vodovarst")),
    "natura2000": ("Natura 2000", ("natura", "n2000", "spa", "sac")),
    "nature_protected": ("Naravne vrednote in zavarovana območja", ("naravn", "zavarovan", "epo", "park")),
    "cultural_heritage": ("Kulturna dediščina (RKD)", ("kulturn", "rkd", "dediscin", "heritage")),
    "utility_corridors": ("Koridorji daljnovodov in plinovodov", ("daljnovod", "plinovod", "elektro", "koridor", "gji")),
    "dpn": ("Območja državnih prostorskih načrtov (DPN)", ("dpn", "drzavn")),
    "other_regimes": ("Drugi evidentirani pravni režimi", ("rezim", "omejit", "varoval")),
}


def detect_local_legal_regime_files(municipality_key: str | None) -> dict[str, Path | None]:
    """Scan ``data/<municipality_slug>/`` for optional official Slovenian legal regime layers."""
    out: dict[str, Path | None] = {k: None for k in LEGAL_REGIME_FILE_RULES}
    if not municipality_key:
        return out
    if municipality_key in MUNICIPALITY_PROFILES:
        folder = REPO_ROOT / MUNICIPALITY_PROFILES[municipality_key]["folder"]
    else:
        slug = slugify_municipality_name(municipality_key)
        if not slug:
            return out
        folder = REPO_ROOT / "data" / slug
    if not folder.exists() or not folder.is_dir():
        return out

    vec_exts = {".geojson", ".gpkg", ".zip", ".shp"}
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in vec_exts and not p.name.startswith(".")],
        key=lambda p: p.name.lower(),
    )
    for rkey, (_lbl, kws) in LEGAL_REGIME_FILE_RULES.items():
        for p in files:
            stem = _norm_ascii(p.stem)
            if any(kw in stem for kw in kws):
                out[rkey] = p
                break
    return out


def scan_local_municipality_data_registry(data_root: Path | str | None = None) -> list[dict[str, Any]]:
    """Scan all subdirectories under ``data/`` and return a structured registry of available official layers.

    Primary municipalities (``sempeter_vrtojba``, ``ravne_na_koroskem``) appear first, followed by
    any additional municipality folders added by the user (e.g. ``data/ljubljana/``, ``data/nova_gorica/``).
    """
    root = Path(data_root) if data_root is not None else (REPO_ROOT / "data")
    if not root.exists() or not root.is_dir():
        return []

    primary_order = ("sempeter_vrtojba", "ravne_na_koroskem")
    subdirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]

    def _sort_key(p: Path) -> tuple[int, str]:
        name_l = p.name.lower()
        if name_l in primary_order:
            return (primary_order.index(name_l), name_l)
        return (10, name_l)

    subdirs.sort(key=_sort_key)

    # Index known coordinates from MUNICIPALITY_PROFILES + SLOVENIA_PRESETS
    preset_by_slug = {slugify_municipality_name(v["name"]): v for v in SLOVENIA_PRESETS.values()}

    registry: list[dict[str, Any]] = []
    for sub in subdirs:
        slug = slugify_municipality_name(sub.name)
        if not slug:
            continue
        files = detect_local_official_files(slug, folder_override=sub)
        n_official = sum(1 for v in files.values() if v is not None)
        official_labels = [OFFICIAL_LAYER_LABELS_SL[k] for k, v in files.items() if v is not None]

        if slug in MUNICIPALITY_PROFILES:
            prof = MUNICIPALITY_PROFILES[slug]
            disp_name = prof["name"]
            lat_v, lon_v = float(prof["lat"]), float(prof["lon"])
            region = prof.get("region", "Slovenija")
            is_primary = True
        elif slug in preset_by_slug:
            pr = preset_by_slug[slug]
            disp_name = pr["name"]
            lat_v, lon_v = float(pr["lat"]), float(pr["lon"])
            region = "Slovenija"
            is_primary = False
        else:
            disp_name = sub.name.replace("_", " ").title()
            lat_v, lon_v = None, None
            region = "Slovenija"
            is_primary = False

        registry.append(
            {
                "slug": slug,
                "display_name": disp_name,
                "region": region,
                "folder": str(sub),
                "is_primary": is_primary,
                "lat": lat_v,
                "lon": lon_v,
                "files": {k: (str(v) if v is not None else None) for k, v in files.items()},
                "n_official": n_official,
                "official_labels": official_labels,
            }
        )
    return registry


# ---------------------------------------------------------------------------
# Unified EPSG:3794 (D96/TM) Master Grid Builder
# ---------------------------------------------------------------------------
def build_master_grid(
    lat: float,
    lon: float,
    radius_m: float = 2400.0,
    resolution_m: float | None = None,
    municipality_key: str | None = None,
    place_label: str | None = None,
    has_uploaded_lidar: bool = False,
    aoi_polygon_d96: Any | None = None,
    aoi_polygon_wgs84: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a unified, axis-aligned Slovenian D96/TM (``EPSG:3794``) master raster grid.

    Supports both circular point-radius mode AND full Slovenian municipality polygon mode
    (``aoi_polygon_d96``), rasterizing an exact boolean ``aoi_mask`` so all factor rasters,
    MCDA scores, and OPN areas are masked strictly to the administrative boundary.
    """
    lat_f = float(lat)
    lon_f = float(lon)
    rad_f = max(500.0, min(6000.0, float(radius_m)))

    if municipality_key is None:
        municipality_key = detect_municipality_by_coords(lat_f, lon_f)

    is_high_detail = municipality_key in MUNICIPALITY_PROFILES
    lookup_key = municipality_key or (slugify_municipality_name(place_label) if place_label else None)
    detected_local = detect_local_official_files(lookup_key)
    has_lidar = has_uploaded_lidar or (detected_local.get("lidar_dmr") is not None)
    is_full_muni = aoi_polygon_d96 is not None and not getattr(aoi_polygon_d96, "is_empty", True)

    if is_full_muni:
        poly_area_km2 = float(aoi_polygon_d96.area) / 1_000_000.0
        pmin_e, pmin_n, pmax_e, pmax_n = [float(v) for v in aoi_polygon_d96.bounds]
        pad_m = 100.0
        span_max = max(pmax_e - pmin_e + 2.0 * pad_m, pmax_n - pmin_n + 2.0 * pad_m)
        if resolution_m is None:
            res_f = _recommended_res_for_area_km2(poly_area_km2)
        else:
            res_f = max(5.0, float(resolution_m))
        # RAM safeguard: keep grid <= 1000 x 1000 pixels (~4 MB per float32 layer)
        if (span_max / res_f) > 1000.0:
            res_f = max(res_f, math.ceil((span_max / 1000.0) / 5.0) * 5.0)

        min_e = math.floor((pmin_e - pad_m) / res_f) * res_f
        max_e = math.ceil((pmax_e + pad_m) / res_f) * res_f
        min_n = math.floor((pmin_n - pad_m) / res_f) * res_f
        max_n = math.ceil((pmax_n + pad_m) / res_f) * res_f

        c_d96 = aoi_polygon_d96.centroid
        center_e, center_n = float(c_d96.x), float(c_d96.y)
        to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True)
        c_lon, c_lat = to_wgs.transform(center_e, center_n)
        lat_f, lon_f = float(c_lat), float(c_lon)
        rad_f = float(0.5 * span_max)
    else:
        if resolution_m is None:
            if is_high_detail:
                res_f = 5.0 if (has_lidar and rad_f <= 3000.0) else 10.0
            else:
                res_f = 20.0 if rad_f > 3000.0 else 10.0
        else:
            res_f = max(5.0, float(resolution_m))

        # RAM safeguard: keep grid <= 1000 x 1000 pixels (~4 MB per float32 layer)
        if (2.0 * rad_f / res_f) > 1000.0:
            res_f = max(res_f, math.ceil((2.0 * rad_f / 1000.0) / 5.0) * 5.0)

        center_e, center_n = transform_coords(lon_f, lat_f, EPSG_WGS84, EPSG_D96TM)

        # Snap outer bounds to exact multiples of resolution_m
        min_e = math.floor((center_e - rad_f) / res_f) * res_f
        max_e = math.ceil((center_e + rad_f) / res_f) * res_f
        min_n = math.floor((center_n - rad_f) / res_f) * res_f
        max_n = math.ceil((center_n + rad_f) / res_f) * res_f

    width = int(round((max_e - min_e) / res_f))
    height = int(round((max_n - min_n) / res_f))

    # Exact pixel centers (north-up: y descending, x ascending)
    x_coords = min_e + (np.arange(width, dtype=np.float64) + 0.5) * res_f
    y_coords = max_n - (np.arange(height, dtype=np.float64) + 0.5) * res_f
    transform = from_origin(min_e, max_n, res_f, res_f)

    bbox_3794 = [float(min_e), float(min_n), float(max_e), float(max_n)]
    if is_full_muni:
        to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True)
        w_lon, s_lat = to_wgs.transform(min_e, min_n)
        e_lon, n_lat = to_wgs.transform(max_e, max_n)
        bbox_4326 = [float(w_lon), float(s_lat), float(e_lon), float(n_lat)]
        aoi_mask = (
            rasterize(
                shapes=[(aoi_polygon_d96, 1)],
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=np.uint8,
                all_touched=True,
            )
            > 0
        )
        area_ha = float(aoi_polygon_d96.area) / 10000.0
    else:
        bbox_4326, _ = bbox_from_point_d96tm(center_e, center_n, rad_f)
        aoi_mask = None
        area_ha = ((max_e - min_e) * (max_n - min_n)) / 10000.0

    if place_label:
        label = str(place_label).strip()
    elif is_high_detail:
        label = MUNICIPALITY_PROFILES[municipality_key]["name"]
    else:
        label = f"Slovenija ({lat_f:.4f}° N, {lon_f:.4f}° E)"

    return {
        "crs": TARGET_CRS,
        "epsg": EPSG_D96TM,
        "center_lat": lat_f,
        "center_lon": lon_f,
        "center_e": float(center_e),
        "center_n": float(center_n),
        "radius_m": rad_f,
        "resolution_m": res_f,
        "bbox_3794": bbox_3794,
        "bbox_4326": [float(v) for v in bbox_4326],
        "width": width,
        "height": height,
        "x_coords": x_coords,
        "y_coords": y_coords,
        "transform": transform,
        "area_ha": float(area_ha),
        "area_km2": round(float(area_ha) / 100.0, 2),
        "is_full_municipality": is_full_muni,
        "aoi_mask": aoi_mask,
        "aoi_polygon_wgs84": aoi_polygon_wgs84 if is_full_muni else None,
        "aoi_polygon_d96": aoi_polygon_d96 if is_full_muni else None,
        "mode": "high_detail" if is_high_detail else "all_slovenia",
        "mode_label_sl": (
            f"Celotna občina ({round(float(area_ha) / 100.0, 1)} km²)"
            if is_full_muni
            else ("Visoka podrobnost (Primarna občina)" if is_high_detail else "Celotna Slovenija (Prilagodljiva mreža)")
        ),
        "municipality_key": municipality_key,
        "municipality_label": label,
        "data_dir": str(REPO_ROOT / MUNICIPALITY_PROFILES[municipality_key]["folder"]) if is_high_detail else None,
        "detected_local_files": {k: (str(v) if v else None) for k, v in detected_local.items()},
    }


def make_master_dataarray(
    arr: np.ndarray,
    master_grid: dict[str, Any],
    *,
    name: str = "layer",
    units: str = "",
    attrs: dict[str, Any] | None = None,
) -> xr.DataArray:
    """Wrap a 2D numpy array ``(height, width)`` as a georeferenced ``EPSG:3794`` ``xr.DataArray``."""
    data = np.asarray(arr, dtype=np.float32)
    expected = (int(master_grid["height"]), int(master_grid["width"]))
    if data.shape != expected:
        raise ValueError(f"Array shape {data.shape} does not match master grid {expected}.")
    da = xr.DataArray(
        data,
        coords={"y": master_grid["y_coords"], "x": master_grid["x_coords"]},
        dims=("y", "x"),
        name=name,
    )
    da = da.rio.write_crs(TARGET_CRS, inplace=False)
    da = da.rio.write_transform(master_grid["transform"], inplace=False)
    da = da.rio.write_nodata(np.nan, inplace=False)
    meta = {"units": units, "crs": TARGET_CRS, "resolution_m": float(master_grid["resolution_m"])}
    if attrs:
        meta.update(attrs)
    return da.assign_attrs(meta)


def align_raster_to_master(
    src: xr.DataArray | str | Path | bytes,
    master_grid: dict[str, Any],
    *,
    resampling: str = "bilinear",
    src_nodata: float | None = None,
) -> np.ndarray:
    """Reproject/resample any ``xr.DataArray``, GeoTIFF path, or GeoTIFF bytes onto the master grid."""
    resamp_enum = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
        "average": Resampling.average,
    }.get(str(resampling).lower(), Resampling.bilinear)

    dst_h = int(master_grid["height"])
    dst_w = int(master_grid["width"])
    dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)

    if isinstance(src, xr.DataArray):
        da = src
        if "time" in da.dims:
            da = da.isel(time=0, drop=True)
        src_data = np.asarray(da.values, dtype=np.float32)
        src_crs = da.rio.crs or CRS.from_epsg(EPSG_D96TM)
        src_tf = da.rio.transform()
        nodata_val = src_nodata if src_nodata is not None else da.rio.nodata
        reproject(
            source=src_data,
            destination=dst_arr,
            src_transform=src_tf,
            src_crs=src_crs,
            src_nodata=nodata_val if nodata_val is not None else np.nan,
            dst_transform=master_grid["transform"],
            dst_crs=CRS.from_epsg(EPSG_D96TM),
            dst_nodata=np.nan,
            resampling=resamp_enum,
        )
        return dst_arr

    if isinstance(src, (bytes, bytearray)):
        with MemoryFile(bytes(src)) as memfile:
            with memfile.open() as ds:
                src_data = ds.read(1).astype(np.float32)
                nd = src_nodata if src_nodata is not None else ds.nodata
                if nd is not None and not np.isnan(nd):
                    src_data = np.where(src_data == nd, np.nan, src_data)
                reproject(
                    source=src_data,
                    destination=dst_arr,
                    src_transform=ds.transform,
                    src_crs=ds.crs or CRS.from_epsg(EPSG_D96TM),
                    src_nodata=np.nan,
                    dst_transform=master_grid["transform"],
                    dst_crs=CRS.from_epsg(EPSG_D96TM),
                    dst_nodata=np.nan,
                    resampling=resamp_enum,
                )
        return dst_arr

    with rasterio.open(str(src)) as ds:
        src_data = ds.read(1).astype(np.float32)
        nd = src_nodata if src_nodata is not None else ds.nodata
        if nd is not None and not np.isnan(nd):
            src_data = np.where(src_data == nd, np.nan, src_data)
        reproject(
            source=src_data,
            destination=dst_arr,
            src_transform=ds.transform,
            src_crs=ds.crs or CRS.from_epsg(EPSG_D96TM),
            src_nodata=np.nan,
            dst_transform=master_grid["transform"],
            dst_crs=CRS.from_epsg(EPSG_D96TM),
            dst_nodata=np.nan,
            resampling=resamp_enum,
        )
    return dst_arr


# ---------------------------------------------------------------------------
# Pure Metric Terrain, Solar Insolation & Euclidean Distance Computations
# ---------------------------------------------------------------------------
def compute_terrain_metrics_from_dem(
    elevation_m: np.ndarray,
    resolution_m: float,
    *,
    lat_deg: float = 46.0,
) -> dict[str, np.ndarray]:
    """Compute exact ``slope_deg``, ``aspect_deg``, and Slovenia-calibrated ``solar_index`` (0–100).

    - ``slope_deg``: Terrain slope in degrees ``[0, 90]`` using metric finite differences.
    - ``aspect_deg``: Compass aspect ``[0, 360)`` clockwise from North (``0°=N, 90°=E, 180°=S, 270°=W``).
    - ``solar_index``: Annual/seasonal insolation suitability ``[0, 100]`` calibrated for ~46°N
      (Slovenia), integrating solar incidence across winter solstice, equinox, and summer solstice
      sun positions, peaking on South/SE/SW slopes (115°–245°), and penalizing steep North slopes
      plus topographic horizon shading.
    """
    elev = np.asarray(elevation_m, dtype=np.float64)
    res = max(0.5, float(resolution_m))
    valid_mask = np.isfinite(elev)

    # Fill NaN gaps temporarily with median elevation so gradients don't explode at edges
    if not np.all(valid_mask):
        fill_val = float(np.nanmedian(elev)) if np.any(valid_mask) else 0.0
        elev_filled = np.where(valid_mask, elev, fill_val)
    else:
        elev_filled = elev

    # Note: y axis decreases downwards (north-up), so dZ/dy_north = -dZ/drow
    dz_drow, dz_dcol = np.gradient(elev_filled, res)
    dz_dx = dz_dcol
    dz_dy = -dz_drow  # positive pointing North

    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)

    # Compass aspect: direction of steepest descent clockwise from North
    # Steepest descent vector is (-dz_dx, -dz_dy).
    # Azimuth clockwise from North = atan2(east_comp, north_comp) = atan2(-dz_dx, -dz_dy)
    aspect_rad = np.arctan2(-dz_dx, -dz_dy)
    aspect_deg = (np.degrees(aspect_rad) + 360.0) % 360.0

    # Slovenia (~46°N) multi-season solar incidence model
    # Representative sun positions (altitude_deg, azimuth_deg_clockwise_from_N, weight)
    lat_shift = float(lat_deg) - 46.0
    sun_samples: tuple[tuple[float, float, float], ...] = (
        # Winter solstice (low sun, high value for residential passive solar heating)
        (max(8.0, 14.0 - lat_shift), 145.0, 0.14),
        (max(12.0, 20.5 - lat_shift), 180.0, 0.22),
        (max(8.0, 14.0 - lat_shift), 215.0, 0.14),
        # Equinox (spring/autumn)
        (max(15.0, 28.0 - lat_shift), 120.0, 0.10),
        (max(25.0, 44.0 - lat_shift), 180.0, 0.18),
        (max(15.0, 28.0 - lat_shift), 240.0, 0.10),
        # Summer solstice
        (max(35.0, 67.4 - lat_shift), 180.0, 0.12),
    )

    cos_s = np.cos(slope_rad)
    sin_s = np.sin(slope_rad)
    weighted_inc = np.zeros_like(elev_filled, dtype=np.float64)
    total_w = 0.0
    for alt_d, az_d, w in sun_samples:
        alt_r = math.radians(alt_d)
        az_r = math.radians(az_d)
        cos_i = cos_s * math.sin(alt_r) + sin_s * math.cos(alt_r) * np.cos(az_r - aspect_rad)
        weighted_inc += w * np.clip(cos_i, 0.0, 1.0)
        total_w += w

    raw_insol = weighted_inc / max(total_w, 1e-6)

    # Topographic shading / valley-bottom horizon penalty:
    # Compare pixel elevation against local surrounding terrain (~400 m neighborhood)
    win_px = max(5, int(round(400.0 / res)))
    if win_px % 2 == 0:
        win_px += 1
    local_mean_elev = uniform_filter(elev_filled, size=win_px, mode="nearest")
    valley_depth_m = np.clip(local_mean_elev - elev_filled, 0.0, 150.0)
    # Deeply recessed valleys lose ~0 to 18 points of direct sunlight due to horizon blocking
    horizon_penalty = (valley_depth_m / 150.0) * 18.0

    # Scale raw_insol (~0.10..0.72) smoothly to 0..100
    # Flat terrain at 46°N gives raw_insol ≈ 0.485 -> maps to ~76; optimal gentle S/SE/SW slope -> ~92–100;
    # steep North slope -> ~5–25.
    solar_norm = np.clip((raw_insol - 0.06) / (0.64 - 0.06), 0.0, 1.0) * 100.0

    # Gentle preference bonus for optimal South/SE/SW (115°–245°) with buildable slope (3°–18°)
    in_south_sector = (aspect_deg >= 115.0) & (aspect_deg <= 245.0) & (slope_deg >= 2.0) & (slope_deg <= 22.0)
    south_bonus = np.where(in_south_sector, 4.0, 0.0)

    solar_index = np.clip(solar_norm + south_bonus - horizon_penalty, 0.0, 100.0)

    # Restore NaN where DEM was invalid
    slope_out = np.where(valid_mask, slope_deg, np.nan).astype(np.float32)
    aspect_out = np.where(valid_mask, aspect_deg, np.nan).astype(np.float32)
    solar_out = np.where(valid_mask, solar_index, np.nan).astype(np.float32)

    return {
        "slope_deg": slope_out,
        "aspect_deg": aspect_out,
        "solar_index": solar_out,
    }


def compute_euclidean_distance_raster(
    feature_mask: np.ndarray,
    resolution_m: float,
    *,
    max_distance_m: float | None = None,
) -> np.ndarray:
    """Compute exact metric Euclidean distance [m] from every pixel to nearest True pixel in ``feature_mask``."""
    mask_bool = np.asarray(feature_mask, dtype=bool)
    if not np.any(mask_bool):
        return np.full(mask_bool.shape, np.nan, dtype=np.float32)
    dist_px = distance_transform_edt(~mask_bool)
    dist_m = (dist_px * float(resolution_m)).astype(np.float32)
    if max_distance_m is not None:
        dist_m = np.minimum(dist_m, float(max_distance_m)).astype(np.float32)
    return dist_m


# ---------------------------------------------------------------------------
# 1. Terrain & Solar Loader (ARSO LiDAR DMR -> Copernicus DEM GLO-30)
# ---------------------------------------------------------------------------
def load_terrain_and_solar(
    master_grid: dict[str, Any],
    *,
    uploaded_lidar_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Load DEM (ARSO LiDAR DMR if present, else Copernicus DEM GLO-30) and derive terrain + solar layers."""
    elev_arr: np.ndarray | None = None
    source_label = "Copernicus DEM GLO-30 (30 m)"
    is_official = False
    native_res = 30.0
    local_lidar = master_grid.get("detected_local_files", {}).get("lidar_dmr")

    if uploaded_lidar_bytes:
        try:
            elev_arr = align_raster_to_master(uploaded_lidar_bytes, master_grid, resampling="bilinear")
            source_label = "Uradni ARSO LiDAR DMR (naložen GeoTIFF)"
            is_official = True
            native_res = float(master_grid["resolution_m"])
        except Exception as exc:
            logger.warning("Failed to load uploaded LiDAR DMR GeoTIFF: %s", exc)

    if elev_arr is None and local_lidar and Path(local_lidar).is_file():
        try:
            elev_arr = align_raster_to_master(Path(local_lidar), master_grid, resampling="bilinear")
            source_label = f"Uradni ARSO LiDAR DMR ({Path(local_lidar).name})"
            is_official = True
            native_res = float(master_grid["resolution_m"])
        except Exception as exc:
            logger.warning("Failed to load local LiDAR DMR '%s': %s", local_lidar, exc)

    if elev_arr is None:
        # Load Copernicus DEM at native 30 m (bilinear in odc.stac), then bicubic-resample onto 10 m master grid
        # to completely eliminate blocky stair-stepped slope artifacts.
        dem_da = load_copernicus_dem(
            master_grid["bbox_4326"],
            target_epsg=TARGET_CRS,
            resolution=30.0,
        )
        if dem_da is not None:
            elev_arr = align_raster_to_master(dem_da, master_grid, resampling="cubic")
            source_label = "Copernicus DEM GLO-30 (Planetary Computer, bicubic)"
            is_official = False
            native_res = 30.0
            del dem_da
            gc.collect()

    if elev_arr is None or not np.any(np.isfinite(elev_arr)):
        # Last-resort graceful flat fallback so pipeline never crashes offline
        elev_arr = np.full((master_grid["height"], master_grid["width"]), 200.0, dtype=np.float32)
        source_label = "Nadomestni model (DEM začasno nedosegljiv)"
        is_official = False

    deriv = compute_terrain_metrics_from_dem(
        elev_arr,
        resolution_m=float(master_grid["resolution_m"]),
        lat_deg=float(master_grid["center_lat"]),
    )

    return {
        "elevation_m": make_master_dataarray(elev_arr, master_grid, name="elevation_m", units="m"),
        "slope_deg": make_master_dataarray(deriv["slope_deg"], master_grid, name="slope_deg", units="°"),
        "aspect_deg": make_master_dataarray(deriv["aspect_deg"], master_grid, name="aspect_deg", units="°"),
        "solar_index": make_master_dataarray(deriv["solar_index"], master_grid, name="solar_index", units="0-100"),
        "source_label": source_label,
        "is_official": is_official,
        "native_resolution_m": native_res,
    }


# ---------------------------------------------------------------------------
# 2. Satellite Vegetation (Sentinel-2 L2A / Landsat Fallback) & ESA WorldCover
# ---------------------------------------------------------------------------
def load_satellite_landcover(
    master_grid: dict[str, Any],
    *,
    lookback_days: int = 180,
) -> dict[str, Any]:
    """Load latest clear Sentinel-2 L2A (with Landsat C2 L2 fallback) and ESA WorldCover 10 m on the master grid."""
    h, w = int(master_grid["height"]), int(master_grid["width"])
    bbox_4326 = master_grid["bbox_4326"]
    res_m = float(master_grid["resolution_m"])

    ndvi_arr = np.full((h, w), np.nan, dtype=np.float32)
    ndbi_arr = np.full((h, w), np.nan, dtype=np.float32)
    rgb_ds: xr.Dataset | None = None
    s2_meta: dict[str, Any] = {"available": False, "date": None, "cloud_cover": None, "source": "Sentinel-2 L2A (ni scene)"}

    # A. Latest clear Sentinel-2 L2A (180 d <30% cloud -> 365 d <65% cloud -> Landsat C2 L2 fallback)
    try:
        end_d = date.today()
        groups: list[Any] = []
        meta_df = None
        for days_back, max_cc, min_cov in (
            (int(lookback_days), 30.0, 70.0),
            (365, 65.0, 50.0),
            (540, 80.0, 40.0),
        ):
            g_cand, m_cand = search_sentinel2(
                bbox_4326=bbox_4326,
                start_date=end_d - timedelta(days=days_back),
                end_date=end_d,
                max_cloud_cover=max_cc,
                limit=10,
                min_coverage_pct=min_cov,
            )
            if g_cand:
                groups, meta_df = g_cand, m_cand
                break

        if groups:
            best_idx = 0
            if meta_df is not None and not meta_df.empty and "cloud_cover" in meta_df.columns:
                top_n = min(len(groups), 5)
                sub_cc = meta_df["cloud_cover"].iloc[:top_n].fillna(100.0)
                best_idx = int(sub_cc.idxmin())
            chosen_group = groups[best_idx]
            s2_ds = load_sentinel2_scene(
                chosen_group,
                bbox_4326=bbox_4326,
                bands=["B04", "B03", "B02", "B08", "B11", "SCL"],
                target_epsg=TARGET_CRS,
                resolution=max(10.0, res_m),
            )
            if "SCL" in s2_ds:
                scl_res = apply_scl_mask(s2_ds)
                masked_ds = scl_res[0] if isinstance(scl_res, tuple) else scl_res
            else:
                masked_ds = s2_ds
            ndvi_da = compute_index(masked_ds, "NDVI")
            ndbi_da = compute_index(masked_ds, "NDBI")
            ndvi_arr = align_raster_to_master(ndvi_da, master_grid, resampling="bilinear")
            ndbi_arr = align_raster_to_master(ndbi_da, master_grid, resampling="bilinear")

            # If SCL masked out >90% of pixels (e.g., winter snow/thin cirrus), use unmasked S2 reflectance
            if float(np.mean(np.isfinite(ndvi_arr))) < 0.10:
                ndvi_arr = align_raster_to_master(compute_index(s2_ds, "NDVI"), master_grid, resampling="bilinear")
                ndbi_arr = align_raster_to_master(compute_index(s2_ds, "NDBI"), master_grid, resampling="bilinear")

            rgb_vars = {}
            for b in ("B04", "B03", "B02"):
                if b in s2_ds:
                    aligned_b = align_raster_to_master(s2_ds[b], master_grid, resampling="bilinear")
                    if np.any(np.isfinite(aligned_b)):
                        rgb_vars[b] = make_master_dataarray(aligned_b, master_grid, name=b, units="reflectance")
            if len(rgb_vars) == 3:
                rgb_ds = xr.Dataset(rgb_vars)
                rgb_ds = rgb_ds.rio.write_crs(TARGET_CRS, inplace=False)

            date_col = "date_str" if (meta_df is not None and "date_str" in meta_df.columns) else "date"
            s2_date = str(
                s2_ds.attrs.get("acquisition_date")
                or (meta_df[date_col].iloc[best_idx] if meta_df is not None and not meta_df.empty and date_col in meta_df.columns else "")
            )
            s2_cc = float(meta_df["cloud_cover"].iloc[best_idx]) if (meta_df is not None and not meta_df.empty and "cloud_cover" in meta_df.columns) else None
            if np.any(np.isfinite(ndvi_arr)):
                s2_meta = {
                    "available": True,
                    "date": s2_date,
                    "cloud_cover": s2_cc,
                    "source": f"Sentinel-2 L2A ({s2_date})",
                }
            del s2_ds, masked_ds
            gc.collect()
    except Exception as exc:
        logger.warning("Sentinel-2 L2A loading unavailable: %s", exc)

    # A2. Automatic Landsat C2 L2 fallback if Sentinel-2 NDVI is empty
    if not np.any(np.isfinite(ndvi_arr)):
        try:
            end_d = date.today()
            ls_groups, ls_meta = search_landsat(
                bbox_4326=bbox_4326,
                start_date=end_d - timedelta(days=540),
                end_date=end_d,
                max_cloud_cover=50.0,
                limit=6,
                min_coverage_pct=50.0,
            )
            if ls_groups:
                ls_ds = load_landsat_scene(
                    ls_groups[0],
                    bbox_4326=bbox_4326,
                    bands=["B04", "B03", "B02", "B08", "B11"],
                    target_epsg=TARGET_CRS,
                    resolution=max(30.0, res_m),
                )
                if "B08" in ls_ds and "B04" in ls_ds:
                    ndvi_arr = align_raster_to_master(compute_index(ls_ds, "NDVI"), master_grid, resampling="bilinear")
                if "B11" in ls_ds and "B08" in ls_ds:
                    ndbi_arr = align_raster_to_master(compute_index(ls_ds, "NDBI"), master_grid, resampling="bilinear")
                if rgb_ds is None and all(b in ls_ds for b in ("B04", "B03", "B02")):
                    rgb_vars = {
                        b: make_master_dataarray(align_raster_to_master(ls_ds[b], master_grid, resampling="bilinear"), master_grid, name=b, units="reflectance")
                        for b in ("B04", "B03", "B02")
                    }
                    rgb_ds = xr.Dataset(rgb_vars).rio.write_crs(TARGET_CRS, inplace=False)
                ls_date_col = "date_str" if (ls_meta is not None and "date_str" in ls_meta.columns) else "date"
                ls_date = str(
                    ls_ds.attrs.get("acquisition_date")
                    or (ls_meta[ls_date_col].iloc[0] if ls_meta is not None and not ls_meta.empty and ls_date_col in ls_meta.columns else "")
                )
                if np.any(np.isfinite(ndvi_arr)):
                    s2_meta = {"available": True, "date": ls_date, "cloud_cover": None, "source": f"Landsat C2 L2 ({ls_date})"}
                del ls_ds
                gc.collect()
        except Exception as exc:
            logger.warning("Landsat C2 L2 fallback unavailable: %s", exc)

    # B. ESA WorldCover 10 m
    wc_arr = np.full((h, w), np.nan, dtype=np.float32)
    wc_source = "ESA WorldCover 10 m (ni na voljo)"
    try:
        catalog = get_stac_catalog()
        wc_search = catalog.search(
            collections=["esa-worldcover"],
            bbox=[float(v) for v in bbox_4326],
            max_items=6,
        )
        wc_items = list(wc_search.items())
        if wc_items:
            wc_items.sort(key=lambda it: str(it.datetime or ""), reverse=True)
            latest_year = str(wc_items[0].datetime)[:4] if wc_items[0].datetime else ""
            same_year = [it for it in wc_items if not latest_year or str(it.datetime or "").startswith(latest_year)]
            signed_wc = [planetary_computer.sign(it) for it in same_year]
            wc_ds = odc.stac.load(
                signed_wc,
                bands=["map"],
                bbox=[float(v) for v in bbox_4326],
                crs=TARGET_CRS,
                resolution=max(10.0, res_m),
                resampling="nearest",
                groupby="solar_day",
            )
            wc_da = wc_ds["map"].isel(time=0, drop=True).compute().astype(np.float32)
            wc_da = wc_da.where(wc_da > 0)
            wc_da = wc_da.rio.write_crs(TARGET_CRS, inplace=False)
            wc_arr = align_raster_to_master(wc_da, master_grid, resampling="nearest")
            wc_source = f"ESA WorldCover 10 m ({latest_year or '2021'})"
            del wc_ds, wc_da
            gc.collect()
    except Exception as exc:
        logger.warning("ESA WorldCover 10 m loading unavailable: %s", exc)

    forest_mask = (wc_arr == 10).astype(np.float32)
    builtup_mask = (wc_arr == 50).astype(np.float32)
    water_mask = (wc_arr == 80).astype(np.float32)
    farmland_mask = np.isin(wc_arr, [30, 40]).astype(np.float32)

    return {
        "ndvi": make_master_dataarray(ndvi_arr, master_grid, name="ndvi", units="NDVI"),
        "ndbi": make_master_dataarray(ndbi_arr, master_grid, name="ndbi", units="NDBI"),
        "worldcover": make_master_dataarray(wc_arr, master_grid, name="worldcover", units="class"),
        "forest_mask": make_master_dataarray(forest_mask, master_grid, name="forest_mask", units="bool"),
        "builtup_mask": make_master_dataarray(builtup_mask, master_grid, name="builtup_mask", units="bool"),
        "water_mask": make_master_dataarray(water_mask, master_grid, name="water_mask", units="bool"),
        "farmland_mask": make_master_dataarray(farmland_mask, master_grid, name="farmland_mask", units="bool"),
        "rgb_ds": rgb_ds,
        "s2_meta": s2_meta,
        "wc_source": wc_source,
    }


# ---------------------------------------------------------------------------
# 3. Automated OpenStreetMap Infrastructure & Public Services (Overpass API)
# ---------------------------------------------------------------------------
def _convert_osm06_elements(raw_elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw OSM 0.6 map.json elements (nodes + way node-ID refs) to inline-geometry elements."""
    node_coords: dict[int, tuple[float, float]] = {}
    out: list[dict[str, Any]] = []
    for el in raw_elements:
        if el.get("type") == "node":
            nid = el.get("id")
            lat_v = el.get("lat")
            lon_v = el.get("lon")
            if nid is not None and lat_v is not None and lon_v is not None:
                node_coords[int(nid)] = (float(lat_v), float(lon_v))
            if el.get("tags"):
                out.append(el)

    relevant_way_keys = ("highway", "building", "waterway", "natural", "amenity", "shop", "railway")
    for el in raw_elements:
        if el.get("type") != "way":
            continue
        tags = el.get("tags") or {}
        if not any(k in tags for k in relevant_way_keys):
            continue
        nids = el.get("nodes") or []
        geom = []
        for nid in nids:
            pt = node_coords.get(int(nid))
            if pt is not None:
                geom.append({"lat": pt[0], "lon": pt[1]})
        if len(geom) >= 2:
            out.append({"type": "way", "id": el.get("id"), "tags": tags, "geometry": geom})
    return out


def _fetch_osm06_map_json(
    south: float, west: float, north: float, east: float, headers: dict[str, str]
) -> list[dict[str, Any]] | None:
    """Fetch OSM vector elements from official OSM CGImap 0.6/map.json (auto-tiling 2x2 if >50k nodes)."""
    url = "https://api.openstreetmap.org/api/0.6/map.json"
    bbox_param = f"{west:.5f},{south:.5f},{east:.5f},{north:.5f}"
    resp = requests.get(url, params={"bbox": bbox_param}, headers=headers, timeout=20)
    if resp.status_code == 200:
        payload = resp.json()
        if isinstance(payload, dict) and "elements" in payload:
            return _convert_osm06_elements(payload["elements"])
    if resp.status_code == 400:
        # Bbox exceeded 50k nodes (dense urban area): split into 2x2 sub-bboxes
        mid_lat = 0.5 * (south + north)
        mid_lon = 0.5 * (west + east)
        sub_boxes = [
            (south, west, mid_lat, mid_lon),
            (south, mid_lon, mid_lat, east),
            (mid_lat, west, north, mid_lon),
            (mid_lat, mid_lon, north, east),
        ]
        merged: list[dict[str, Any]] = []
        seen_ids: set[tuple[str, Any]] = set()
        for s_b, w_b, n_b, e_b in sub_boxes:
            r_sub = requests.get(
                url,
                params={"bbox": f"{w_b:.5f},{s_b:.5f},{e_b:.5f},{n_b:.5f}"},
                headers=headers,
                timeout=18,
            )
            if r_sub.status_code == 200:
                p_sub = r_sub.json()
                for el in _convert_osm06_elements(p_sub.get("elements") or []):
                    key = (str(el.get("type")), el.get("id"))
                    if key not in seen_ids:
                        seen_ids.add(key)
                        merged.append(el)
        if merged:
            return merged
    return None


@_cache_data(ttl=3600, max_entries=24, show_spinner=False)
def _query_overpass_cached(south: float, west: float, north: float, east: float) -> dict[str, Any]:
    """Fetch OSM roads, buildings, services, and waterways via fast OSM 0.6 CGImap API with capped Overpass mirrors fallback."""
    headers = {"User-Agent": "GeoNaselje3D/1.0 (geodesy-research)", "Accept-Encoding": "gzip"}
    last_err = ""
    t0 = time.monotonic()

    # Estimate bbox area in km² and deg² to fast-path large municipalities (> 200 km², e.g. Novo mesto / Kamnik)
    dlat = max(0.0, float(north) - float(south))
    dlon = max(0.0, float(east) - float(west))
    mid_lat_rad = math.radians(0.5 * (float(south) + float(north)))
    approx_km2 = (dlat * 111.32) * (dlon * 111.32 * max(0.2, math.cos(mid_lat_rad)))
    is_large_aoi = approx_km2 > 200.0

    # 1. Primary: Official OpenStreetMap 0.6 CGImap API (only for smaller bboxes < 0.20 deg²)
    if (dlat * dlon) <= 0.20:
        try:
            els = _fetch_osm06_map_json(south, west, north, east, headers)
            if els:
                return {
                    "ok": True,
                    "endpoint": "https://api.openstreetmap.org/api/0.6/map.json",
                    "elements": els,
                    "error": "",
                }
        except Exception as exc:
            last_err = f"osm06: {type(exc).__name__}"

    # 2. Fallback: Overpass API mirrors with capped timeouts (never hang 45–60s on large municipalities)
    ql_timeout = 15 if is_large_aoi else 18
    http_timeout = 18 if is_large_aoi else 20
    max_total_s = 24.0 if is_large_aoi else 36.0
    endpoints = OVERPASS_ENDPOINTS[:2] if is_large_aoi else OVERPASS_ENDPOINTS[:3]

    bbox_str = f"{south:.5f},{west:.5f},{north:.5f},{east:.5f}"
    ql = f"""[out:json][timeout:{ql_timeout}];
(
  way["highway"]({bbox_str});
  way["building"]({bbox_str});
  way["waterway"]({bbox_str});
  way["natural"="water"]({bbox_str});
  node["amenity"]({bbox_str});
  way["amenity"]({bbox_str});
  node["shop"]({bbox_str});
  node["highway"="bus_stop"]({bbox_str});
  node["public_transport"="platform"]({bbox_str});
  node["railway"]({bbox_str});
);
out body geom;"""
    for url in endpoints:
        remaining = max_total_s - (time.monotonic() - t0)
        if remaining < 5.0:
            break
        try:
            resp = requests.post(
                url,
                data={"data": ql},
                headers=headers,
                timeout=min(http_timeout, max(6.0, remaining)),
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and "elements" in payload:
                return {"ok": True, "endpoint": url, "elements": payload["elements"], "error": ""}
        except Exception as exc:
            last_err = f"{url}: {type(exc).__name__}"
            continue
    return {"ok": False, "endpoint": "", "elements": [], "error": last_err or "overpass_timeout"}


def _rasterize_geoms(geoms: list[Any], master_grid: dict[str, Any], *, all_touched: bool = True) -> np.ndarray:
    h, w = int(master_grid["height"]), int(master_grid["width"])
    if not geoms:
        return np.zeros((h, w), dtype=np.uint8)
    shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros((h, w), dtype=np.uint8)
    return rasterize(
        shapes=shapes,
        out_shape=(h, w),
        transform=master_grid["transform"],
        fill=0,
        dtype=np.uint8,
        all_touched=all_touched,
    )


def fetch_osm_infrastructure(
    master_grid: dict[str, Any],
    *,
    builtup_fallback_mask: np.ndarray | None = None,
    water_fallback_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fetch OSM roads, buildings, public services, and waterways on AOI + 800 m buffer and compute D96/TM distances."""
    # Expand AOI by +800 m in D96/TM before converting to WGS84 for Overpass
    expanded_bbox_4326, _ = bbox_from_point_d96tm(
        master_grid["center_e"],
        master_grid["center_n"],
        float(master_grid["radius_m"]) + 800.0,
    )
    west, south, east, north = [float(v) for v in expanded_bbox_4326]
    res_m = float(master_grid["resolution_m"])

    # Round to 4 decimals (~11 m) for cache hits
    raw = _query_overpass_cached(round(south, 4), round(west, 4), round(north, 4), round(east, 4))
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform

    roads_d96: list[Any] = []
    transport_corridor_d96: list[Any] = []
    railways_d96: list[Any] = []
    buildings_d96: list[Any] = []
    buildings_records: list[dict[str, Any]] = []
    services_d96: list[Any] = []
    services_records: list[dict[str, Any]] = []
    waterways_d96: list[Any] = []

    service_amenities = {
        "school",
        "kindergarten",
        "clinic",
        "doctors",
        "hospital",
        "pharmacy",
        "post_office",
        "townhall",
        "community_centre",
    }
    service_shops = {"supermarket", "convenience", "bakery"}

    for el in raw.get("elements", []):
        tags = el.get("tags") or {}
        etype = el.get("type")

        if etype == "node":
            lat_v = el.get("lat")
            lon_v = el.get("lon")
            if lat_v is None or lon_v is None:
                continue
            is_service = (
                tags.get("amenity") in service_amenities
                or tags.get("shop") in service_shops
                or tags.get("highway") == "bus_stop"
                or tags.get("public_transport") == "platform"
                or tags.get("railway") in {"station", "halt"}
            )
            if is_service:
                pt_wgs = Point(float(lon_v), float(lat_v))
                pt_d96 = shapely_transform(to_d96, pt_wgs)
                services_d96.append(pt_d96.buffer(max(res_m, 15.0)))
                cat = tags.get("amenity") or tags.get("shop") or tags.get("highway") or tags.get("railway") or "storitev"
                services_records.append(
                    {
                        "name": str(tags.get("name") or cat),
                        "category": str(cat),
                        "lat": float(lat_v),
                        "lon": float(lon_v),
                        "e": float(pt_d96.x),
                        "n": float(pt_d96.y),
                    }
                )
        elif etype == "way":
            geom_pts = el.get("geometry") or []
            if len(geom_pts) < 2:
                continue
            coords_wgs = [(float(p["lon"]), float(p["lat"])) for p in geom_pts if "lon" in p and "lat" in p]
            if len(coords_wgs) < 2:
                continue

            if "building" in tags and len(coords_wgs) >= 3:
                if coords_wgs[0] != coords_wgs[-1]:
                    coords_wgs.append(coords_wgs[0])
                try:
                    poly_wgs = Polygon(coords_wgs)
                    if poly_wgs.is_valid and not poly_wgs.is_empty:
                        poly_d96 = shapely_transform(to_d96, poly_wgs)
                        buildings_d96.append(poly_d96)
                        levels = tags.get("building:levels")
                        try:
                            height_m = float(levels) * 3.2 if levels else 8.0
                        except Exception:
                            height_m = 8.0
                        buildings_records.append(
                            {
                                "polygon_wgs84": coords_wgs,
                                "height_m": height_m,
                                "area_m2": float(poly_d96.area),
                                "building_type": str(tags.get("building") or "yes"),
                            }
                        )
                except Exception:
                    pass
                # Also count amenity buildings (schools, kindergartens, clinics) as public services
                if tags.get("amenity") in service_amenities:
                    try:
                        c = shapely_transform(to_d96, Polygon(coords_wgs).centroid)
                        services_d96.append(c.buffer(max(res_m, 20.0)))
                        c_wgs = Polygon(coords_wgs).centroid
                        services_records.append(
                            {
                                "name": str(tags.get("name") or tags.get("amenity")),
                                "category": str(tags.get("amenity")),
                                "lat": float(c_wgs.y),
                                "lon": float(c_wgs.x),
                                "e": float(c.x),
                                "n": float(c.y),
                            }
                        )
                    except Exception:
                        pass
            elif tags.get("highway") in {
                "motorway", "trunk", "primary", "secondary", "tertiary",
                "unclassified", "residential", "living_street", "service",
                "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
            }:
                try:
                    line_d96 = shapely_transform(to_d96, LineString(coords_wgs))
                    roads_d96.append(line_d96)
                    hwy = str(tags.get("highway") or "")
                    # Category-dependent statutory protection corridor widths (ZCes-2 orientational by road class)
                    if hwy in {"motorway", "motorway_link"}:
                        corr_w = 40.0
                    elif hwy in {"trunk", "trunk_link"}:
                        corr_w = 35.0
                    elif hwy in {"primary", "primary_link"}:
                        corr_w = 25.0
                    elif hwy in {"secondary", "secondary_link"}:
                        corr_w = 15.0
                    elif hwy in {"tertiary", "tertiary_link"}:
                        corr_w = 10.0
                    else:
                        corr_w = 5.0
                    transport_corridor_d96.append(line_d96.buffer(corr_w))
                except Exception:
                    pass
            elif tags.get("railway") in {"rail", "light_rail", "narrow_gauge"}:
                try:
                    rline_d96 = shapely_transform(to_d96, LineString(coords_wgs))
                    railways_d96.append(rline_d96)
                    # Railway protection corridor (ZZelP: progovni / varovalni pas)
                    transport_corridor_d96.append(rline_d96.buffer(15.0))
                except Exception:
                    pass
            elif tags.get("waterway") in {"river", "stream", "canal", "drain"} or tags.get("natural") == "water":
                try:
                    if tags.get("natural") == "water" and len(coords_wgs) >= 3:
                        if coords_wgs[0] != coords_wgs[-1]:
                            coords_wgs.append(coords_wgs[0])
                        waterways_d96.append(shapely_transform(to_d96, Polygon(coords_wgs)))
                    else:
                        waterways_d96.append(shapely_transform(to_d96, LineString(coords_wgs)))
                except Exception:
                    pass

    roads_mask = _rasterize_geoms(roads_d96, master_grid, all_touched=True)
    rail_mask = _rasterize_geoms(railways_d96, master_grid, all_touched=True)
    carriageway_mask = (roads_mask > 0) | (rail_mask > 0)
    transport_corridor_mask = _rasterize_geoms(transport_corridor_d96, master_grid, all_touched=True) > 0
    buildings_mask = _rasterize_geoms(buildings_d96, master_grid, all_touched=True)
    services_mask = _rasterize_geoms(services_d96, master_grid, all_touched=True)
    water_mask_osm = _rasterize_geoms(waterways_d96, master_grid, all_touched=True)

    # Combine with WorldCover masks if OSM was sparse
    if builtup_fallback_mask is not None:
        builtup_combined = (buildings_mask > 0) | (np.asarray(builtup_fallback_mask) > 0.5)
    else:
        builtup_combined = buildings_mask > 0

    if water_fallback_mask is not None:
        water_combined = (water_mask_osm > 0) | (np.asarray(water_fallback_mask) > 0.5)
    else:
        water_combined = water_mask_osm > 0

    dist_roads = compute_euclidean_distance_raster(roads_mask > 0, res_m)
    dist_services = compute_euclidean_distance_raster(services_mask > 0, res_m)
    dist_water = compute_euclidean_distance_raster(water_combined, res_m)
    dist_builtup = compute_euclidean_distance_raster(builtup_combined, res_m)

    err_detail = str(raw.get("error") or "").strip()
    endpoint_used = str(raw.get("endpoint") or "").strip()
    if raw.get("ok"):
        status_label = (
            f"OpenStreetMap ({len(roads_d96)} cest, {len(buildings_records)} stavb, {len(services_records)} storitev)"
        )
        osm_status_msg = f"OK ({endpoint_used}): {len(roads_d96)} cest, {len(buildings_records)} stavb, {len(services_records)} storitev"
    else:
        short_reason = err_detail or "strežniki OSM/Overpass začasno nedosegljivi"
        status_label = f"OSM/Overpass nedosegljiv ({short_reason}) — uporabljen nadomestni sloj"
        osm_status_msg = f"Napaka OSM/Overpass: {short_reason}"

    return {
        "dist_roads_m": make_master_dataarray(dist_roads, master_grid, name="dist_roads_m", units="m"),
        "dist_services_m": make_master_dataarray(dist_services, master_grid, name="dist_services_m", units="m"),
        "dist_water_m": make_master_dataarray(dist_water, master_grid, name="dist_water_m", units="m"),
        "dist_builtup_m": make_master_dataarray(dist_builtup, master_grid, name="dist_builtup_m", units="m"),
        "existing_buildings_mask": make_master_dataarray(
            buildings_mask.astype(np.float32), master_grid, name="existing_buildings_mask", units="bool"
        ),
        "roads_carriageway_mask": make_master_dataarray(
            carriageway_mask.astype(np.float32), master_grid, name="roads_carriageway_mask", units="bool"
        ),
        "transport_corridor_mask": make_master_dataarray(
            transport_corridor_mask.astype(np.float32), master_grid, name="transport_corridor_mask", units="bool"
        ),
        "buildings_records": buildings_records,
        "services_records": services_records,
        "roads_d96": roads_d96,
        "counts": {
            "roads": len(roads_d96),
            "railways": len(railways_d96),
            "buildings": len(buildings_records),
            "services": len(services_records),
            "waterways": len(waterways_d96),
        },
        "osm_ok": bool(raw.get("ok")),
        "osm_status_msg": osm_status_msg,
        "source_label": status_label,
    }


# ---------------------------------------------------------------------------
# 4. Natural Hazards (DRSV / GeoZS) & OPN Universal Loader + Proxies
# ---------------------------------------------------------------------------
def _load_vector_from_source(source: str | Path | bytes, filename: str = "") -> gpd.GeoDataFrame | None:
    """Load ``.geojson``, ``.gpkg``, or ``.zip`` (Shapefile) into a GeoDataFrame in ``EPSG:3794``."""
    try:
        if isinstance(source, (str, Path)):
            p = Path(source)
            if not p.is_file():
                return None
            if p.suffix.lower() == ".zip":
                gdf = gpd.read_file(f"zip://{p}")
            else:
                gdf = gpd.read_file(str(p))
        else:
            raw_bytes = bytes(source)
            ext = Path(filename).suffix.lower() if filename else ".geojson"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / f"upload{ext}"
                tmp_path.write_bytes(raw_bytes)
                if ext == ".zip":
                    # Extract zip and locate .shp
                    with zipfile.ZipFile(tmp_path, "r") as zf:
                        zf.extractall(tmpdir)
                    shp_files = list(Path(tmpdir).rglob("*.shp"))
                    if not shp_files:
                        return None
                    gdf = gpd.read_file(str(shp_files[0]))
                else:
                    gdf = gpd.read_file(str(tmp_path))

        if gdf is None or gdf.empty:
            return None
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=EPSG_D96TM)
        elif gdf.crs.to_epsg() != EPSG_D96TM:
            gdf = gdf.to_crs(epsg=EPSG_D96TM)
        return gdf
    except Exception as exc:
        logger.warning("Failed to load vector layer (%s): %s", filename or source, exc)
        return None


def _rasterize_hazard_gdf(gdf: gpd.GeoDataFrame, master_grid: dict[str, Any]) -> np.ndarray:
    """Rasterize a DRSV/GeoZS hazard GeoDataFrame to a 0–100 hazard score on the master grid."""
    h, w = int(master_grid["height"]), int(master_grid["width"])
    # Detect numeric or categorical severity column if present
    sev_col = None
    for col in gdf.columns:
        low = str(col).lower()
        if any(k in low for k in ("razred", "stopnja", "nevarn", "hazard", "class", "verjet", "q10", "q100", "score")):
            sev_col = col
            break

    shapes: list[tuple[Any, float]] = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        score = 80.0
        if sev_col is not None:
            val = row[sev_col]
            sval = _norm_ascii(str(val))
            if any(k in sval for k in ("zelo velik", "visok", "high", "q10", "3", "4", "5")):
                score = 95.0
            elif any(k in sval for k in ("srednj", "zmern", "medium", "q100", "2")):
                score = 65.0
            elif any(k in sval for k in ("majh", "nizk", "low", "q500", "1")):
                score = 35.0
            else:
                try:
                    num = float(val)
                    score = float(np.clip(num if num > 10 else num * 25.0, 20.0, 100.0))
                except Exception:
                    score = 75.0
        shapes.append((geom, score))

    if not shapes:
        return np.zeros((h, w), dtype=np.float32)

    out = rasterize(
        shapes=shapes,
        out_shape=(h, w),
        transform=master_grid["transform"],
        fill=0.0,
        dtype=np.float32,
        all_touched=True,
    )
    return np.clip(out, 0.0, 100.0)


def load_hazards_and_opn(
    master_grid: dict[str, Any],
    *,
    elevation_m: np.ndarray,
    slope_deg: np.ndarray,
    dist_water_m: np.ndarray,
    builtup_mask: np.ndarray | None = None,
    uploaded_files: dict[str, tuple[str, bytes]] | None = None,
) -> dict[str, Any]:
    """Load official DRSV floods, GeoZS landslides, and OPN layers (uploaded or local) with transparent proxies."""
    uploaded = uploaded_files or {}
    local = master_grid.get("detected_local_files") or {}

    # --- A. Flood Hazard (DRSV) ---
    flood_arr: np.ndarray | None = None
    flood_provenance = PROVENANCE_PROXY_HAZARD
    flood_is_official = False

    for src_kind, src_val in (
        ("upload", uploaded.get("poplave_drsv")),
        ("local", local.get("poplave_drsv")),
    ):
        if flood_arr is not None or not src_val:
            continue
        if src_kind == "upload":
            fname, raw_b = src_val
            if Path(fname).suffix.lower() in {".tif", ".tiff"}:
                arr = align_raster_to_master(raw_b, master_grid, resampling="nearest")
                flood_arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 100.0).astype(np.float32)
            else:
                gdf = _load_vector_from_source(raw_b, fname)
                if gdf is not None:
                    flood_arr = _rasterize_hazard_gdf(gdf, master_grid)
        else:
            p = Path(src_val)
            if p.suffix.lower() in {".tif", ".tiff"}:
                arr = align_raster_to_master(p, master_grid, resampling="nearest")
                flood_arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 100.0).astype(np.float32)
            else:
                gdf = _load_vector_from_source(p)
                if gdf is not None:
                    flood_arr = _rasterize_hazard_gdf(gdf, master_grid)
        if flood_arr is not None:
            flood_provenance = PROVENANCE_OFFICIAL_HAZARD
            flood_is_official = True

    if flood_arr is None:
        # Transparent informational flood proxy from low flat terrain near waterways
        elev = np.asarray(elevation_m, dtype=np.float32)
        slp = np.asarray(slope_deg, dtype=np.float32)
        dw = np.asarray(dist_water_m, dtype=np.float32)

        win_px = max(5, int(round(300.0 / float(master_grid["resolution_m"]))))
        if win_px % 2 == 0:
            win_px += 1
        elev_fill = np.where(np.isfinite(elev), elev, float(np.nanmedian(elev)) if np.any(np.isfinite(elev)) else 200.0)
        local_min = uniform_filter(elev_fill, size=win_px, mode="nearest")
        rel_low = np.clip(1.0 - np.clip(elev_fill - local_min + 2.0, 0.0, 18.0) / 18.0, 0.0, 1.0)
        flatness = np.clip(1.0 - np.clip(np.nan_to_num(slp, nan=5.0), 0.0, 10.0) / 10.0, 0.0, 1.0)
        if np.any(np.isfinite(dw)):
            near_water = np.exp(-np.nan_to_num(dw, nan=1500.0) / 160.0)
        else:
            near_water = np.zeros_like(elev_fill, dtype=np.float32)
        flood_arr = np.clip((0.60 * near_water + 0.25 * flatness * near_water + 0.15 * rel_low * near_water) * 100.0, 0.0, 100.0).astype(np.float32)

    # --- B. Landslide Hazard (GeoZS) ---
    landslide_arr: np.ndarray | None = None
    landslide_provenance = PROVENANCE_PROXY_HAZARD
    landslide_is_official = False

    for src_kind, src_val in (
        ("upload", uploaded.get("plazljivost_geozs")),
        ("local", local.get("plazljivost_geozs")),
    ):
        if landslide_arr is not None or not src_val:
            continue
        if src_kind == "upload":
            fname, raw_b = src_val
            if Path(fname).suffix.lower() in {".tif", ".tiff"}:
                arr = align_raster_to_master(raw_b, master_grid, resampling="nearest")
                landslide_arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 100.0).astype(np.float32)
            else:
                gdf = _load_vector_from_source(raw_b, fname)
                if gdf is not None:
                    landslide_arr = _rasterize_hazard_gdf(gdf, master_grid)
        else:
            p = Path(src_val)
            if p.suffix.lower() in {".tif", ".tiff"}:
                arr = align_raster_to_master(p, master_grid, resampling="nearest")
                landslide_arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 100.0).astype(np.float32)
            else:
                gdf = _load_vector_from_source(p)
                if gdf is not None:
                    landslide_arr = _rasterize_hazard_gdf(gdf, master_grid)
        if landslide_arr is not None:
            landslide_provenance = PROVENANCE_OFFICIAL_HAZARD
            landslide_is_official = True

    if landslide_arr is None:
        # Transparent informational landslide proxy: steep unbuilt slopes (> 18°)
        slp = np.nan_to_num(np.asarray(slope_deg, dtype=np.float32), nan=0.0)
        steep_score = np.clip((slp - 18.0) / 24.0, 0.0, 1.0) * 100.0
        # Slight attenuation on already urbanized flat/engineered lots
        if builtup_mask is not None:
            unbuilt_factor = np.where(np.asarray(builtup_mask) > 0.5, 0.70, 1.0)
        else:
            unbuilt_factor = 1.0
        landslide_arr = np.clip(steep_score * unbuilt_factor, 0.0, 100.0).astype(np.float32)

    # --- C. OPN (Namenska raba prostora) — 3-tier RAM-safe bbox loading ---
    opn_gdf: gpd.GeoDataFrame | None = None
    opn_provenance = "Ni naložen (uporabljen informativni proxy OPN)"
    opn_is_official = False
    opn_github_meta: dict[str, Any] | None = None
    opn_load_error: str | None = None

    try:
        from opn_primerjava import fetch_github_release_opn_path, load_opn_for_aoi
    except Exception:
        fetch_github_release_opn_path = None
        load_opn_for_aoi = None

    bbox_3794 = master_grid["bbox_3794"]
    for src_kind, src_val in (
        ("upload", uploaded.get("opn_nrp")),
        ("local", local.get("opn_nrp")),
    ):
        if opn_gdf is not None or not src_val:
            continue
        if src_kind == "upload":
            fname, raw_b = src_val
            if load_opn_for_aoi is not None:
                opn_gdf, opn_load_error = load_opn_for_aoi(raw_b, bbox_3794, filename=fname)
            else:
                opn_gdf = _load_vector_from_source(raw_b, fname)
            if opn_gdf is not None:
                opn_provenance = f"Uradni sloj OPN ({fname}, {len(opn_gdf)} poligonov)"
                opn_is_official = True
        else:
            p = Path(src_val)
            if load_opn_for_aoi is not None:
                opn_gdf, opn_load_error = load_opn_for_aoi(p, bbox_3794, filename=p.name)
            else:
                opn_gdf = _load_vector_from_source(p)
            if opn_gdf is not None:
                opn_provenance = f"Uradni sloj OPN ({p.name}, {len(opn_gdf)} poligonov)"
                opn_is_official = True

    # Tier 3: Auto-discovered Whole-Slovenia PIS OPN from GitHub Releases (bbox-clipped)
    if opn_gdf is None and fetch_github_release_opn_path is not None and load_opn_for_aoi is not None:
        gh_meta = fetch_github_release_opn_path()
        if gh_meta is not None and gh_meta.get("path"):
            gh_gdf, _gh_err = load_opn_for_aoi(gh_meta["path"], bbox_3794, filename=gh_meta.get("asset_name", "opn.gpkg"))
            if gh_gdf is not None and not gh_gdf.empty:
                opn_gdf = gh_gdf
                opn_is_official = True
                opn_github_meta = gh_meta
                dl_dt = gh_meta.get("downloaded_date") or "22. 12. 2026"
                opn_provenance = (
                    f"Uradni OPN (PIS — pis.eprostor.gov.si · Celotna Slovenija, "
                    f"avtomatsko obrezano na aktivno občino · Datum prenosa: {dl_dt}, {len(opn_gdf)} poligonov)"
                )

    # --- D. Optional Official Legal Regimes (VVO, Natura 2000, Natural Values, Cultural Heritage, Utilities, DPN) ---
    legal_regimes: dict[str, dict[str, Any]] = {}
    local_regimes = detect_local_legal_regime_files(master_grid.get("municipality_key"))
    for rkey, (rlabel, _kws) in LEGAL_REGIME_FILE_RULES.items():
        up_src = uploaded.get(rkey)
        loc_p = local_regimes.get(rkey)
        rgdf = None
        rsource = ""
        if up_src:
            fname, raw_b = up_src
            rgdf = _load_vector_from_source(raw_b, fname)
            rsource = f"Ročno naložen sloj ({fname})"
        elif loc_p is not None:
            rgdf = _load_vector_from_source(loc_p)
            rsource = f"Lokalni uradni sloj ({loc_p.name})"
        if rgdf is not None and not rgdf.empty:
            rmask = _rasterize_geoms(list(rgdf.geometry), master_grid, all_touched=True) > 0
            legal_regimes[rkey] = {
                "available": True,
                "label_sl": rlabel,
                "source": rsource,
                "mask": rmask,
                "feature_count": int(len(rgdf)),
            }
        else:
            legal_regimes[rkey] = {
                "available": False,
                "label_sl": rlabel,
                "source": "Manjkajoči podatki (sloj ni naložen)",
                "mask": None,
                "feature_count": 0,
            }

    return {
        "flood_hazard_score": make_master_dataarray(
            flood_arr,
            master_grid,
            name="flood_hazard_score",
            units="0-100",
            attrs={"provenance": flood_provenance, "is_official": flood_is_official},
        ),
        "landslide_hazard_score": make_master_dataarray(
            landslide_arr,
            master_grid,
            name="landslide_hazard_score",
            units="0-100",
            attrs={"provenance": landslide_provenance, "is_official": landslide_is_official},
        ),
        "flood_provenance": flood_provenance,
        "flood_is_official": flood_is_official,
        "landslide_provenance": landslide_provenance,
        "landslide_is_official": landslide_is_official,
        "opn_gdf": opn_gdf,
        "opn_provenance": opn_provenance,
        "opn_is_official": opn_is_official,
        "opn_github_meta": opn_github_meta,
        "opn_load_error": opn_load_error,
        "legal_regimes": legal_regimes,
    }


# ---------------------------------------------------------------------------
# Summary Statistics & End-to-End Spatial Bundle Orchestrator
# ---------------------------------------------------------------------------
def _safe_stat(arr: np.ndarray, fn: Callable[[np.ndarray], Any], default: float | None = None) -> float | None:
    finite = np.asarray(arr, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return default
    return float(fn(finite))


def compute_bundle_stats(
    master_grid: dict[str, Any],
    rasters: dict[str, xr.DataArray],
    osm_counts: dict[str, int],
    *,
    osm_ok: bool = True,
) -> dict[str, Any]:
    """Compute clean geodetic KPI statistics for UI cards and AI planning reports."""
    elev = rasters["elevation_m"].values
    slope = rasters["slope_deg"].values
    solar = rasters["solar_index"].values
    ndvi = rasters["ndvi"].values
    dist_roads = rasters["dist_roads_m"].values
    dist_services = rasters["dist_services_m"].values
    flood = rasters["flood_hazard_score"].values
    landslide = rasters["landslide_hazard_score"].values

    valid_slope = slope[np.isfinite(slope)]
    pct_buildable_slope = float(np.mean(valid_slope <= 12.0) * 100.0) if valid_slope.size else None
    valid_solar = solar[np.isfinite(solar)]
    pct_high_solar = float(np.mean(valid_solar >= 70.0) * 100.0) if valid_solar.size else None

    valid_flood = flood[np.isfinite(flood)]
    pct_flood_risk = float(np.mean(valid_flood >= 40.0) * 100.0) if valid_flood.size else None
    valid_land = landslide[np.isfinite(landslide)]
    pct_landslide_risk = float(np.mean(valid_land >= 40.0) * 100.0) if valid_land.size else None

    wc = rasters["worldcover"].values
    wc_valid = wc[np.isfinite(wc)]
    forest_pct = float(np.mean(wc_valid == 10) * 100.0) if wc_valid.size else None
    builtup_pct = float(np.mean(wc_valid == 50) * 100.0) if wc_valid.size else None
    farmland_pct = float(np.mean(np.isin(wc_valid, [30, 40])) * 100.0) if wc_valid.size else None

    roads_cnt = int(osm_counts.get("roads", 0))
    services_cnt = int(osm_counts.get("services", 0))
    has_roads = bool(osm_ok) and roads_cnt > 0
    has_services = bool(osm_ok) and services_cnt > 0

    return {
        "area_ha": round(float(master_grid["area_ha"]), 1),
        "resolution_m": float(master_grid["resolution_m"]),
        "grid_shape": f"{master_grid['width']} × {master_grid['height']}",
        "elev_min_m": _safe_stat(elev, np.min),
        "elev_mean_m": _safe_stat(elev, np.mean),
        "elev_max_m": _safe_stat(elev, np.max),
        "slope_mean_deg": _safe_stat(slope, np.mean),
        "slope_p90_deg": _safe_stat(slope, lambda a: np.percentile(a, 90)),
        "pct_buildable_slope_le12": pct_buildable_slope,
        "solar_mean": _safe_stat(solar, np.mean),
        "pct_high_solar_ge70": pct_high_solar,
        "ndvi_mean": _safe_stat(ndvi, np.mean),
        "dist_roads_mean_m": _safe_stat(dist_roads, np.mean) if has_roads else None,
        "dist_roads_median_m": _safe_stat(dist_roads, np.median) if has_roads else None,
        "dist_services_mean_m": _safe_stat(dist_services, np.mean) if has_services else None,
        "dist_services_median_m": _safe_stat(dist_services, np.median) if has_services else None,
        "pct_flood_risk_ge40": pct_flood_risk,
        "pct_landslide_risk_ge40": pct_landslide_risk,
        "forest_pct": forest_pct,
        "builtup_pct": builtup_pct,
        "farmland_pct": farmland_pct,
        "osm_available": bool(osm_ok),
        "roads_count": roads_cnt,
        "services_count": services_cnt,
        "osm_roads": roads_cnt,
        "osm_buildings": int(osm_counts.get("buildings", 0)),
        "osm_services": services_cnt,
        "osm_waterways": int(osm_counts.get("waterways", 0)),
    }


def load_all_spatial_factors(
    lat: float,
    lon: float,
    radius_m: float = 2400.0,
    resolution_m: float | None = None,
    municipality_key: str | None = None,
    place_label: str | None = None,
    uploaded_files: dict[str, tuple[str, bytes]] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    aoi_polygon_d96: Any | None = None,
    aoi_polygon_wgs84: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the unified EPSG:3794 master grid and load all spatial factor layers for GeoNaselje 3D."""
    uploaded = uploaded_files or {}
    lidar_upload = uploaded.get("lidar_dmr")
    lidar_bytes = lidar_upload[1] if lidar_upload else None

    def _prog(pct: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(pct, msg)
            except Exception:
                pass

    _prog(0.08, "Priprava enotne metrične mreže D96/TM (EPSG:3794)...")
    master_grid = build_master_grid(
        lat=lat,
        lon=lon,
        radius_m=radius_m,
        resolution_m=resolution_m,
        municipality_key=municipality_key,
        place_label=place_label,
        has_uploaded_lidar=bool(lidar_bytes),
        aoi_polygon_d96=aoi_polygon_d96,
        aoi_polygon_wgs84=aoi_polygon_wgs84,
    )

    _prog(0.24, "Nalaganje modela reliefa (DMR) in izračun naklonov ter osončenosti...")
    terrain = load_terrain_and_solar(master_grid, uploaded_lidar_bytes=lidar_bytes)

    _prog(0.50, "Nalaganje satelitskih podatkov Sentinel-2 L2A in ESA WorldCover 10 m...")
    sat = load_satellite_landcover(master_grid)

    _prog(0.74, "Pridobivanje cest, stavb, vodotokov in javnih storitev iz OpenStreetMap...")
    osm = fetch_osm_infrastructure(
        master_grid,
        builtup_fallback_mask=sat["builtup_mask"].values,
        water_fallback_mask=sat["water_mask"].values,
    )

    _prog(0.90, "Obdelava naravnih omejitev (poplave, plazljivost) in OPN slojev...")
    hazards = load_hazards_and_opn(
        master_grid,
        elevation_m=terrain["elevation_m"].values,
        slope_deg=terrain["slope_deg"].values,
        dist_water_m=osm["dist_water_m"].values,
        builtup_mask=sat["builtup_mask"].values,
        uploaded_files=uploaded,
    )

    rasters: dict[str, xr.DataArray] = {
        "elevation_m": terrain["elevation_m"],
        "slope_deg": terrain["slope_deg"],
        "aspect_deg": terrain["aspect_deg"],
        "solar_index": terrain["solar_index"],
        "ndvi": sat["ndvi"],
        "ndbi": sat["ndbi"],
        "worldcover": sat["worldcover"],
        "forest_mask": sat["forest_mask"],
        "builtup_mask": sat["builtup_mask"],
        "water_mask": sat["water_mask"],
        "farmland_mask": sat["farmland_mask"],
        "dist_roads_m": osm["dist_roads_m"],
        "dist_services_m": osm["dist_services_m"],
        "dist_water_m": osm["dist_water_m"],
        "dist_builtup_m": osm["dist_builtup_m"],
        "existing_buildings_mask": osm["existing_buildings_mask"],
        "roads_carriageway_mask": osm["roads_carriageway_mask"],
        "transport_corridor_mask": osm["transport_corridor_mask"],
        "flood_hazard_score": hazards["flood_hazard_score"],
        "landslide_hazard_score": hazards["landslide_hazard_score"],
    }

    # Strictly mask all rasters (and RGB) to municipality polygon when full-municipality mode is active
    aoi_mask = master_grid.get("aoi_mask")
    rgb_ds = sat["rgb_ds"]
    if aoi_mask is not None:
        bool_keys = {
            "forest_mask",
            "builtup_mask",
            "water_mask",
            "farmland_mask",
            "existing_buildings_mask",
            "roads_carriageway_mask",
            "transport_corridor_mask",
        }
        for rkey, rda in list(rasters.items()):
            arr = np.asarray(rda.values, dtype=np.float32).copy()
            if rkey in bool_keys:
                arr[~aoi_mask] = 0.0
            else:
                arr[~aoi_mask] = np.nan
            rasters[rkey] = make_master_dataarray(
                arr,
                master_grid,
                name=rkey,
                units=str(rda.attrs.get("units", "")),
                attrs=dict(rda.attrs),
            )
        if rgb_ds is not None:
            masked_rgb_vars = {}
            for b in rgb_ds.data_vars:
                barr = np.asarray(rgb_ds[b].values, dtype=np.float32).copy()
                barr[~aoi_mask] = np.nan
                masked_rgb_vars[str(b)] = make_master_dataarray(barr, master_grid, name=str(b), units="reflectance")
            rgb_ds = xr.Dataset(masked_rgb_vars).rio.write_crs(TARGET_CRS, inplace=False)

    stats = compute_bundle_stats(master_grid, rasters, osm["counts"], osm_ok=bool(osm["osm_ok"]))

    provenance = [
        {
            "Sloj": "Digitalni model reliefa (DMR), naklon, osončenost",
            "Vir": terrain["source_label"],
            "Tip": "Uradni sloj" if terrain["is_official"] else "Odprti satelitski DEM",
            "Ločljivost": f"{master_grid['resolution_m']:.0f} m (D96/TM)",
        },
        {
            "Sloj": "Vegetacija (NDVI / NDBI) in RGB posnetek",
            "Vir": sat["s2_meta"]["source"],
            "Tip": "Odprti satelitski sloj",
            "Ločljivost": f"{master_grid['resolution_m']:.0f} m (D96/TM)",
        },
        {
            "Sloj": "Pokrovnost tal (gozd, kmetijstvo, pozidava)",
            "Vir": sat["wc_source"],
            "Tip": "Odprti satelitski sloj",
            "Ločljivost": "10 m (ESA WorldCover)",
        },
        {
            "Sloj": "Ceste, stavbe, vodotoki, javne storitve",
            "Vir": osm["source_label"],
            "Tip": "Odprti vektorski sloj (OSM)",
            "Ločljivost": f"Evklidske razdalje ({master_grid['resolution_m']:.0f} m)",
        },
        {
            "Sloj": "Poplavna nevarnost",
            "Vir": hazards["flood_provenance"],
            "Tip": "Uradni sloj" if hazards["flood_is_official"] else "Informativni model",
            "Ločljivost": f"{master_grid['resolution_m']:.0f} m (D96/TM)",
        },
        {
            "Sloj": "Plazljivost terena",
            "Vir": hazards["landslide_provenance"],
            "Tip": "Uradni sloj" if hazards["landslide_is_official"] else "Informativni model",
            "Ločljivost": f"{master_grid['resolution_m']:.0f} m (D96/TM)",
        },
        {
            "Sloj": "OPN — Namenska raba prostora",
            "Vir": hazards["opn_provenance"],
            "Tip": "Uradni sloj" if hazards["opn_is_official"] else "Opcijsko (nalaganje)",
            "Ločljivost": "Vektor (EPSG:3794)",
        },
    ]

    _prog(1.0, "Vsi prostorski dejavniki v D96/TM so pripravljeni.")

    data_provenance: dict[str, dict[str, str]] = {
        "dmr": {
            "status": "official" if terrain["is_official"] else "proxy",
            "title_sl": "DMR (Relief)",
            "source_label": "Uradni ARSO LiDAR DMR" if terrain["is_official"] else "Približek: Copernicus DEM 30 m",
        },
        "flood": {
            "status": "official" if hazards["flood_is_official"] else "proxy",
            "title_sl": "Poplave",
            "source_label": "Uradni DRSV eVode" if hazards["flood_is_official"] else "Približek: DEM + OSM vodotoki",
        },
        "landslide": {
            "status": "official" if hazards["landslide_is_official"] else "proxy",
            "title_sl": "Plazljivost",
            "source_label": "Uradni GeoZS" if hazards["landslide_is_official"] else "Približek: naklon terena > 18°",
        },
        "opn": {
            "status": "official" if hazards["opn_is_official"] else "proxy",
            "title_sl": "OPN (NRP)",
            "source_label": (
                f"Uradni PIS OPN (Celotna SLO · prenos {hazards['opn_github_meta'].get('downloaded_date', '22. 12. 2026')})"
                if hazards.get("opn_github_meta")
                else ("Uradni občinski OPN (NRP)" if hazards["opn_is_official"] else "Približek: OSM pozidava + 50 m pas")
            ),
        },
        "infrastructure": {
            "status": "proxy",
            "title_sl": "Infrastruktura",
            "source_label": (
                f"Odprti vir: OpenStreetMap ({osm['counts']['roads']} cest, {osm['counts']['services']} storitev)"
                if osm["osm_ok"]
                else "Približek: ESA WorldCover (OSM nedosegljiv)"
            ),
        },
    }

    return {
        "master_grid": master_grid,
        "rasters": rasters,
        "rgb_ds": rgb_ds,
        "aoi_mask": aoi_mask,
        "aoi_polygon_wgs84": master_grid.get("aoi_polygon_wgs84"),
        "aoi_polygon_d96": master_grid.get("aoi_polygon_d96"),
        "vectors": {
            "buildings": osm["buildings_records"],
            "services": osm["services_records"],
            "roads": osm.get("roads_d96") or [],
            "opn_gdf": hazards["opn_gdf"],
        },
        "stats": stats,
        "provenance": provenance,
        "data_provenance": data_provenance,
        "dem_source": terrain["source_label"],
        "dem_is_official": terrain["is_official"],
        "s2_meta": sat["s2_meta"],
        "osm_ok": osm["osm_ok"],
        "osm_available": osm["osm_ok"],
        "osm_status_msg": osm.get("osm_status_msg", ""),
        "flood_provenance": hazards["flood_provenance"],
        "flood_is_official": hazards["flood_is_official"],
        "landslide_provenance": hazards["landslide_provenance"],
        "landslide_is_official": hazards["landslide_is_official"],
        "opn_provenance": hazards["opn_provenance"],
        "opn_is_official": hazards["opn_is_official"],
        "opn_github_meta": hazards.get("opn_github_meta"),
        "opn_load_error": hazards.get("opn_load_error"),
        "legal_regimes": hazards.get("legal_regimes", {}),
    }
