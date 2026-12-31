"""
parcelna_analiza.py — Modular Parcel Comparison, 8-Criteria Weighting, Financial Cost Estimator,
and True 2D-vs-3D Identical-House Placement & Re-Ranking Engine (D96/TM EPSG:3794).

Reuses real D96/TM spatial layers from ``prostorski_podatki.py``, exact vector legal permissibility
from ``opn_primerjava.py``, and DEM interpolation + astronomical solar insolation from ``model_3d.py``.
Never fabricates missing market prices, infrastructure distances, or official hazard layers:
missing inputs are explicitly labeled ``"Neznano"`` and reflected in the data reliability badge.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import make_valid as shapely_make_valid
from shapely.affinity import rotate as shapely_rotate, translate as shapely_translate
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform, unary_union

from geodezija_crs import EPSG_D96TM, EPSG_WGS84
from model_3d import (
    _build_dem_interpolator,
    _compute_terrain_horizon_factors,
    _project_shadow_polygon,
    _sample_dem_points,
    compute_hourly_solar_insolation,
    compute_sun_position,
)
from opn_primerjava import intersect_polygon_with_permissibility

# ---------------------------------------------------------------------------
# 1. 8-Criteria Model & 6 Preset Scenarios (Always Summing to 100%)
# ---------------------------------------------------------------------------
PARCEL_CRITERIA_KEYS: tuple[str, ...] = (
    "slope",
    "solar",
    "hazards",
    "utilities",
    "roads",
    "services",
    "shape",
    "costs",
)

PARCEL_CRITERIA_META: dict[str, dict[str, Any]] = {
    "slope": {
        "label_sl": "Naklon terena",
        "short_sl": "Naklon",
        "default_weight": 15.0,
        "desc_sl": "Povprečni naklon (2D) oz. globina izkopa in tveganje podpornih zidov na tlorisu hiše (3D).",
    },
    "solar": {
        "label_sl": "Osončenost",
        "short_sl": "Osončenost",
        "default_weight": 15.0,
        "desc_sl": "Indeks osončenosti terena (2D) oz. dejanske ure osončenosti s senčenjem in orientacijo hiše (3D).",
    },
    "hazards": {
        "label_sl": "Naravne nevarnosti",
        "short_sl": "Nevarnosti",
        "default_weight": 15.0,
        "desc_sl": "Varnost pred poplavno nevarnostjo in plazljivostjo terena (uradni sloji ali informativni DEM model).",
    },
    "utilities": {
        "label_sl": "Komunalna opremljenost",
        "short_sl": "Komunala",
        "default_weight": 10.0,
        "desc_sl": "Bližina obstoječe pozidave/infrastrukture oz. razpoložljivost podatkov GJI.",
    },
    "roads": {
        "label_sl": "Dostopnost cest",
        "short_sl": "Ceste",
        "default_weight": 10.0,
        "desc_sl": "Razdalja do javnega cestnega omrežja (OSM) ali ročno vnesena dolžina dovoza.",
    },
    "services": {
        "label_sl": "Bližina javnih storitev",
        "short_sl": "Storitve",
        "default_weight": 10.0,
        "desc_sl": "Dostopnost šol, vrtcev, trgovin, zdravstva in javnega prevoza (OSM).",
    },
    "shape": {
        "label_sl": "Oblika in uporabnost parcele",
        "short_sl": "Oblika / uporabnost",
        "default_weight": 10.0,
        "desc_sl": "Kompaktnost in uporabna površina (2D) oz. zmožnost umestitve hiše in velikost uporabnega vrta (3D).",
    },
    "costs": {
        "label_sl": "Stroški pridobitve in priprave zemljišča",
        "short_sl": "Stroški",
        "default_weight": 15.0,
        "desc_sl": "Skupni ocenjeni stroški nakupa in priprave (2D ocena oz. posodobljeni 3D stroški zemeljskih del).",
    },
}

DEFAULT_PARCEL_WEIGHTS: dict[str, float] = {
    k: float(PARCEL_CRITERIA_META[k]["default_weight"]) for k in PARCEL_CRITERIA_KEYS
}

PARCEL_PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "uravnotezena_izbira": {
        "label_sl": "Uravnotežena izbira",
        "short_sl": "⚖️ Uravnotežena",
        "desc_sl": "Privzete uravnotežene uteži vseh 8 kriterijev (15/15/15/10/10/10/10/15 %).",
        "weights": {
            "slope": 15.0,
            "solar": 15.0,
            "hazards": 15.0,
            "utilities": 10.0,
            "roads": 10.0,
            "services": 10.0,
            "shape": 10.0,
            "costs": 15.0,
        },
    },
    "druzina_z_otroki": {
        "label_sl": "Družina z otroki",
        "short_sl": "👨‍👩‍👧 Družina z otroki",
        "desc_sl": "Večji poudarek na bližini storitev (vrtci/šole), varnosti, osončenosti in uporabnem vrtu.",
        "weights": {
            "slope": 12.0,
            "solar": 15.0,
            "hazards": 18.0,
            "utilities": 10.0,
            "roads": 8.0,
            "services": 17.0,
            "shape": 12.0,
            "costs": 8.0,
        },
    },
    "najnizji_skupni_stroski": {
        "label_sl": "Najnižji skupni stroški",
        "short_sl": "💶 Najnižji stroški",
        "desc_sl": "Največja utež na stroških pridobitve in priprave, položnem terenu ter komunalni opremljenosti.",
        "weights": {
            "slope": 15.0,
            "solar": 6.0,
            "hazards": 12.0,
            "utilities": 14.0,
            "roads": 8.0,
            "services": 5.0,
            "shape": 8.0,
            "costs": 32.0,
        },
    },
    "najvecja_osoncenost": {
        "label_sl": "Največja osončenost",
        "short_sl": "☀️ Največja osončenost",
        "desc_sl": "Prednost imajo južne, neosenčene lege z največ sončnimi urami.",
        "weights": {
            "slope": 12.0,
            "solar": 35.0,
            "hazards": 12.0,
            "utilities": 8.0,
            "roads": 7.0,
            "services": 6.0,
            "shape": 10.0,
            "costs": 10.0,
        },
    },
    "bivanje_v_naravi": {
        "label_sl": "Bivanje v naravi",
        "short_sl": "🌲 Bivanje v naravi",
        "desc_sl": "Poudarek na naravni varnosti, osončenosti in prostornosti parcele, manj na bližini centra.",
        "weights": {
            "slope": 14.0,
            "solar": 20.0,
            "hazards": 20.0,
            "utilities": 6.0,
            "roads": 6.0,
            "services": 5.0,
            "shape": 17.0,
            "costs": 12.0,
        },
    },
    "blizina_mestnega_sredisca": {
        "label_sl": "Bližina mestnega središča",
        "short_sl": "🏙️ Bližina središča",
        "desc_sl": "Največji poudarek na bližini javnih storitev, cestni dostopnosti in komunalni infrastrukturi.",
        "weights": {
            "slope": 8.0,
            "solar": 10.0,
            "hazards": 10.0,
            "utilities": 18.0,
            "roads": 18.0,
            "services": 22.0,
            "shape": 6.0,
            "costs": 8.0,
        },
    },
}

INFORMATIVE_DISCLAIMER_SL: str = (
    "Vsi izračuni, ocene primernosti, 3D umestitve in okvirne finančne ocene so izključno "
    "informativna podpora odločanju in NE nadomeščajo uradne lokacijske informacije, geodetske izmere, "
    "projektne dokumentacije, cenitve nepremičnin ali strokovne presoje pooblaščenih inženirjev."
)

# ---------------------------------------------------------------------------
# 2. Configurable Unit Cost Assumptions & House Specification
# ---------------------------------------------------------------------------
DEFAULT_UNIT_COST_ASSUMPTIONS: dict[str, Any] = {
    "excavation_eur_m3": 22.0,       # Izkop zemljine [€/m³] (uporabniško nastavljivo)
    "fill_eur_m3": 18.0,             # Nasip in utrjevanje [€/m³] (uporabniško nastavljivo)
    "soil_haulage_eur_m3": 14.0,     # Odvoz viška / dovoz manjka zemljine [€/m³]
    "retaining_wall_eur_m2": 260.0,  # Podporni zid [€/m² čelne površine] (le če potreben)
    "driveway_eur_m": 140.0,         # Ureditev dovoza [€/m] (uporabi se le če je razdalja znana)
    "utilities_default_eur": None,   # Komunalni priključki [€]: None => "Neznano" brez GJI / ročnega vnosa
    "scenario_spread_pct": 15.0,     # ±% razpon za Optimistični / Pesimistični scenarij priprave
}


@dataclass
class HouseSpec:
    """Identical user-specified house parameters placed on every compared parcel in 3D."""

    width_m: float = 12.0
    length_m: float = 10.0
    floors: int = 2
    height_m: float = 7.5
    roof_form: str = "gable"  # gable | hip | shed | flat_parapet
    setback_m: float = 4.0
    pad_strategy: str = "balanced"  # balanced | cut_only | fill_min
    season: str = "winter"  # winter | equinox | summer

    @property
    def footprint_m2(self) -> float:
        return max(16.0, float(self.width_m) * float(self.length_m))

    def sanitized(self) -> "HouseSpec":
        return HouseSpec(
            width_m=max(5.0, min(30.0, float(self.width_m))),
            length_m=max(5.0, min(30.0, float(self.length_m))),
            floors=max(1, min(4, int(self.floors))),
            height_m=max(3.5, min(16.0, float(self.height_m))),
            roof_form=self.roof_form if self.roof_form in ("gable", "hip", "shed", "flat_parapet") else "gable",
            setback_m=max(1.0, min(12.0, float(self.setback_m))),
            pad_strategy=self.pad_strategy if self.pad_strategy in ("balanced", "cut_only", "fill_min") else "balanced",
            season=self.season if self.season in ("winter", "equinox", "summer") else "winter",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_house_spec(house_spec: HouseSpec | dict[str, Any] | None) -> HouseSpec:
    """Safely convert a HouseSpec, dict, or None into a sanitized HouseSpec."""
    if isinstance(house_spec, HouseSpec):
        return house_spec.sanitized()
    if isinstance(house_spec, dict):
        return HouseSpec(**{k: v for k, v in house_spec.items() if k in HouseSpec.__dataclass_fields__}).sanitized()
    return HouseSpec().sanitized()


def normalize_parcel_weights(raw_weights: dict[str, float] | None) -> dict[str, float]:
    """Normalize 8-criteria weights so they strictly sum to 1.0."""
    src = DEFAULT_PARCEL_WEIGHTS if not raw_weights else raw_weights
    cleaned = {k: max(0.0, float(src.get(k, DEFAULT_PARCEL_WEIGHTS[k]))) for k in PARCEL_CRITERIA_KEYS}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {k: DEFAULT_PARCEL_WEIGHTS[k] / 100.0 for k in PARCEL_CRITERIA_KEYS}
    return {k: cleaned[k] / total for k in PARCEL_CRITERIA_KEYS}


def normalize_parcel_weights_pct(raw_weights: dict[str, float] | None) -> dict[str, float]:
    """Normalize 8-criteria weights as percentages summing to 100.0."""
    norm = normalize_parcel_weights(raw_weights)
    return {k: round(norm[k] * 100.0, 2) for k in PARCEL_CRITERIA_KEYS}


def resolve_asking_price(
    area_m2: float,
    *,
    asking_price_eur: float | None = None,
    price_per_m2_eur: float | None = None,
    price_mode: str = "total",
) -> tuple[float | None, float | None]:
    """Keep total asking price [€] and unit price [€/m²] strictly in sync; return (None, None) if unknown."""
    a = max(0.0, float(area_m2 or 0.0))
    if price_mode == "per_m2":
        if price_per_m2_eur is not None and float(price_per_m2_eur) > 0 and a > 0:
            pm2 = float(price_per_m2_eur)
            return round(pm2 * a, 2), round(pm2, 2)
        if asking_price_eur is not None and float(asking_price_eur) > 0 and a > 0:
            tot = float(asking_price_eur)
            return round(tot, 2), round(tot / a, 2)
        return None, None
    else:
        if asking_price_eur is not None and float(asking_price_eur) > 0:
            tot = float(asking_price_eur)
            pm2 = round(tot / a, 2) if a > 0 else None
            return round(tot, 2), pm2
        if price_per_m2_eur is not None and float(price_per_m2_eur) > 0 and a > 0:
            pm2 = float(price_per_m2_eur)
            return round(pm2 * a, 2), round(pm2, 2)
        return None, None


def fmt_eur(val: float | None) -> str:
    """Format an optional Euro amount cleanly in Slovenian style, or 'Neznano' if None."""
    if val is None or not np.isfinite(float(val)):
        return "Neznano"
    return f"{float(val):,.0f} €".replace(",", ".")


# ---------------------------------------------------------------------------
# 3. Modular Financial Cost Estimator (3 Scenarios: Optimistični/Srednji/Pesimistični)
# ---------------------------------------------------------------------------
def estimate_parcel_costs(
    *,
    total_area_m2: float,
    usable_area_m2: float,
    cut_m3: float | None,
    fill_m3: float | None,
    mean_slope_deg: float | None,
    max_cut_depth_m: float | None = None,
    house_width_m: float = 12.0,
    road_distance_m: float | None = None,
    asking_price_eur: float | None = None,
    price_per_m2_eur: float | None = None,
    price_mode: str = "total",
    manual_driveway_eur: float | None = None,
    manual_utilities_eur: float | None = None,
    unit_assumptions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute transparent parcel acquisition & land-preparation costs across Optimistični / Srednji / Pesimistični scenarios.

    Never invents hidden prices or road/utility distances: unavailable inputs remain ``None`` (``"Neznano"``)
    and are recorded in ``missing_cost_items_sl``. Guarantees ``optimistic <= base <= pessimistic``.
    """
    cfg = dict(DEFAULT_UNIT_COST_ASSUMPTIONS)
    if unit_assumptions:
        cfg.update(unit_assumptions)

    spread = max(0.0, min(0.50, float(cfg.get("scenario_spread_pct", 15.0)) / 100.0))
    purchase_eur, unit_price_m2 = resolve_asking_price(
        total_area_m2,
        asking_price_eur=asking_price_eur,
        price_per_m2_eur=price_per_m2_eur,
        price_mode=price_mode,
    )

    missing_items: list[str] = []
    if purchase_eur is None:
        missing_items.append("Nakupna cena zemljišča (ni vnesena)")

    # 1. Cut & fill earthworks + net soil haulage/import
    cut_v = max(0.0, float(cut_m3)) if (cut_m3 is not None and np.isfinite(float(cut_m3))) else None
    fill_v = max(0.0, float(fill_m3)) if (fill_m3 is not None and np.isfinite(float(fill_m3))) else None
    if cut_v is not None and fill_v is not None:
        ew_base = cut_v * float(cfg["excavation_eur_m3"]) + fill_v * float(cfg["fill_eur_m3"])
        net_soil_m3 = abs(cut_v - fill_v)
        haul_base = net_soil_m3 * float(cfg["soil_haulage_eur_m3"])
    else:
        ew_base = None
        haul_base = None
        net_soil_m3 = None
        missing_items.append("Količine izkopa/nasipa (DMR ni na voljo)")

    # 2. Retaining wall estimate: 0 € on flat terrain, estimated when cut depth > 1.2 m or slope > 12°
    slope_v = float(mean_slope_deg) if (mean_slope_deg is not None and np.isfinite(float(mean_slope_deg))) else None
    cut_d = float(max_cut_depth_m) if (max_cut_depth_m is not None and np.isfinite(float(max_cut_depth_m))) else None
    retaining_needed = False
    retaining_wall_m2 = 0.0
    if cut_d is not None:
        if cut_d > 1.2:
            retaining_needed = True
            retaining_wall_m2 = max(0.0, (cut_d - 0.5) * max(8.0, float(house_width_m) * 1.15))
            ret_base: float | None = retaining_wall_m2 * float(cfg["retaining_wall_eur_m2"])
        else:
            ret_base = 0.0
    elif slope_v is not None:
        if slope_v > 12.0:
            retaining_needed = True
            est_h = min(4.5, max(1.0, math.tan(math.radians(slope_v)) * float(house_width_m) * 0.45))
            retaining_wall_m2 = est_h * max(8.0, float(house_width_m) * 1.1)
            ret_base = retaining_wall_m2 * float(cfg["retaining_wall_eur_m2"])
        else:
            ret_base = 0.0
    else:
        ret_base = None
        missing_items.append("Podporne konstrukcije (naklon/DMR ni znan)")

    # 3. Driveway cost (from manual input OR actual known road distance; NEVER fabricate if OSM offline!)
    if manual_driveway_eur is not None and float(manual_driveway_eur) >= 0:
        driveway_base: float | None = float(manual_driveway_eur)
        driveway_source = "Ročni vnos uporabnika"
    elif road_distance_m is not None and np.isfinite(float(road_distance_m)) and float(road_distance_m) >= 0:
        eff_drive_len = max(8.0, float(road_distance_m))
        driveway_base = eff_drive_len * float(cfg["driveway_eur_m"])
        driveway_source = f"Razdalja do javne ceste ({eff_drive_len:.0f} m × {float(cfg['driveway_eur_m']):.0f} €/m)"
    else:
        driveway_base = None
        driveway_source = "Neznano (OSM cestno omrežje ni dosegljivo in ni ročnega vnosa)"
        missing_items.append("Stroški ureditve dovoza (cestna razdalja ni znana)")

    # 4. Utility connections (manual input or explicit default; NEVER fabricate when GJI is missing)
    if manual_utilities_eur is not None and float(manual_utilities_eur) >= 0:
        util_base: float | None = float(manual_utilities_eur)
        util_source = "Ročni vnos uporabnika"
    elif cfg.get("utilities_default_eur") is not None and float(cfg["utilities_default_eur"]) >= 0:
        util_base = float(cfg["utilities_default_eur"])
        util_source = "Uporabniška predpostavka"
    else:
        util_base = None
        util_source = "Neznano (uradni GJI ni naložen in ni ročnega vnosa)"
        missing_items.append("Komunalni priključki (uradni GJI ni naložen)")

    def _build_scenario(mult: float, label_sl: str) -> dict[str, Any]:
        ew = round(ew_base * mult, 2) if ew_base is not None else None
        haul = round(haul_base * mult, 2) if haul_base is not None else None
        ret = round(ret_base * mult, 2) if ret_base is not None else None
        drv = round(driveway_base * mult, 2) if driveway_base is not None else None
        utl = round(util_base * mult, 2) if util_base is not None else None

        known_prep_parts = [v for v in (ew, haul, ret, drv, utl) if v is not None]
        prep_known_eur = round(sum(known_prep_parts), 2) if known_prep_parts else None
        prep_has_unknowns = any(v is None for v in (ew, haul, ret, drv, utl))

        if purchase_eur is not None and prep_known_eur is not None:
            total_eur: float | None = round(purchase_eur + prep_known_eur, 2)
        elif purchase_eur is not None:
            total_eur = round(purchase_eur, 2)
        else:
            total_eur = None

        usable_m2 = max(0.0, float(usable_area_m2 or 0.0))
        cost_per_usable = round(total_eur / usable_m2, 2) if (total_eur is not None and usable_m2 > 0.0) else None

        return {
            "label_sl": label_sl,
            "multiplier": round(mult, 3),
            "purchase_price_eur": purchase_eur,
            "price_per_m2_eur": unit_price_m2,
            "earthworks_cut_fill_eur": ew,
            "soil_balance_haulage_eur": haul,
            "retaining_wall_eur": ret,
            "driveway_eur": drv,
            "utilities_eur": utl,
            "prep_cost_eur": prep_known_eur,
            "prep_has_unknowns": prep_has_unknowns,
            "total_cost_eur": total_eur,
            "cost_per_usable_m2_eur": cost_per_usable,
        }

    scenarios = {
        "optimistic": _build_scenario(1.0 - spread, "Optimistični"),
        "base": _build_scenario(1.0, "Srednji"),
        "pessimistic": _build_scenario(1.0 + spread, "Pesimistični"),
    }

    return {
        "scenarios": scenarios,
        "base": scenarios["base"],
        "optimistic": scenarios["optimistic"],
        "pessimistic": scenarios["pessimistic"],
        "retaining_wall_needed": retaining_needed,
        "retaining_wall_m2": round(retaining_wall_m2, 1),
        "net_soil_m3": round(net_soil_m3, 1) if net_soil_m3 is not None else None,
        "driveway_source_sl": driveway_source,
        "utilities_source_sl": util_source,
        "missing_cost_items_sl": missing_items,
        "is_complete": len(missing_items) == 0,
        "assumptions_used": {
            "excavation_eur_m3": float(cfg["excavation_eur_m3"]),
            "fill_eur_m3": float(cfg["fill_eur_m3"]),
            "soil_haulage_eur_m3": float(cfg["soil_haulage_eur_m3"]),
            "retaining_wall_eur_m2": float(cfg["retaining_wall_eur_m2"]),
            "driveway_eur_m": float(cfg["driveway_eur_m"]),
            "scenario_spread_pct": float(cfg["scenario_spread_pct"]),
        },
    }


# ---------------------------------------------------------------------------
# 4. Data Reliability / Confidence Assessment
# ---------------------------------------------------------------------------
def compute_parcel_data_confidence(
    spatial_bundle: dict[str, Any],
    *,
    has_official_opn: bool,
    has_asking_price: bool,
    has_manual_utilities: bool = False,
) -> dict[str, Any]:
    """Compute honest data confidence badge ('Visoka' / 'Srednja' / 'Nizka — manjkajoči podatki') and missing list."""
    stats = spatial_bundle.get("stats") or {}
    osm_ok = (
        spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
        and stats.get("osm_roads", stats.get("roads_count", 1)) > 0
    )
    flood_off = bool(spatial_bundle.get("flood_is_official")) or (
        "uradni" in str(spatial_bundle.get("flood_provenance") or "").lower()
    )
    land_off = bool(spatial_bundle.get("landslide_is_official")) or (
        "uradni" in str(spatial_bundle.get("landslide_provenance") or "").lower()
    )
    dem_off = bool(spatial_bundle.get("dem_is_official")) or (
        "lidar" in str(spatial_bundle.get("dem_source") or "").lower()
    )

    checks = [
        ("Uradni grafični OPN (NRP)", has_official_opn, 2.0),
        ("OSM cestno in storitveno omrežje", osm_ok, 1.5),
        ("Uradni DRSV poplavni sloj", flood_off, 1.5),
        ("Uradni GeoZS sloj plazljivosti", land_off, 1.5),
        ("Uradni ARSO LiDAR DMR", dem_off, 1.0),
        ("Podatki o komunalnih priključkih (GJI / ročni vnos)", has_manual_utilities, 1.0),
        ("Nakupna cena zemljišča", has_asking_price, 1.5),
    ]
    max_pts = sum(w for _, _, w in checks)
    got_pts = sum(w for _, ok, w in checks if ok)
    pct = round((got_pts / max_pts) * 100.0, 1) if max_pts > 0 else 0.0
    missing = [lbl for lbl, ok, _ in checks if not ok]

    if pct >= 75.0 and has_official_opn and osm_ok:
        badge = "Visoka"
        color = "#16A34A"
    elif pct >= 40.0 and has_official_opn:
        badge = "Srednja"
        color = "#D97706"
    else:
        badge = "Nizka — manjkajoči podatki"
        color = "#DC2626"

    return {
        "badge_sl": badge,
        "score_pct": pct,
        "color": color,
        "missing_items_sl": missing,
        "osm_available": osm_ok,
        "flood_is_official": flood_off,
        "landslide_is_official": land_off,
        "dem_is_official": dem_off,
    }


# ---------------------------------------------------------------------------
# 5. Spatial Extraction & 3D Identical-House Placement Optimizer (D96/TM)
# ---------------------------------------------------------------------------
def _clean_polygon(geom: Any) -> Polygon | MultiPolygon | None:
    if geom is None or not isinstance(geom, BaseGeometry) or getattr(geom, "is_empty", True):
        return None
    try:
        g = geom if geom.is_valid else shapely_make_valid(geom)
        if g is None or g.is_empty:
            return None
        if g.geom_type == "GeometryCollection":
            polys = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty]
            if not polys:
                return None
            g = unary_union(polys)
            if not g.is_valid:
                g = shapely_make_valid(g)
        if g.geom_type not in ("Polygon", "MultiPolygon") or float(g.area) < 1.0:
            return None
        return g
    except Exception:
        return None


def _sample_raster_mean_in_poly(
    da: Any,
    poly_d96: Polygon | MultiPolygon,
    master_grid: dict[str, Any],
) -> float | None:
    """Sample mean finite raster value inside a D96/TM polygon (falls back to centroid sample for small parcels)."""
    if da is None:
        return None
    from rasterio.features import rasterize as _rio_rasterize

    arr = np.asarray(da.values, dtype=np.float32)
    h, w = arr.shape[:2]
    try:
        mask = _rio_rasterize(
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
            return float(np.mean(fin))
    except Exception:
        pass
    # Centroid fallback
    try:
        xs = np.asarray(master_grid["x_coords"], dtype=np.float64)
        ys = np.asarray(master_grid["y_coords"], dtype=np.float64)
        cx, cy = float(poly_d96.representative_point().x), float(poly_d96.representative_point().y)
        ci = int(np.argmin(np.abs(xs - cx)))
        ri = int(np.argmin(np.abs(ys - cy)))
        val = float(arr[ri, ci])
        return val if np.isfinite(val) else None
    except Exception:
        return None


def _shape_score_2d(poly: Polygon | MultiPolygon, usable_area_m2: float) -> tuple[float, float, float]:
    """Return (shape_score_0_100, compactness_pp, min_width_m) for a parcel polygon."""
    p_main = max(poly.geoms, key=lambda g: g.area) if poly.geom_type == "MultiPolygon" else poly
    area = max(1.0, float(p_main.area))
    perim = max(1.0, float(p_main.length))
    pp = min(1.0, (4.0 * math.pi * area) / (perim * perim))  # Polsby-Popper compactness

    try:
        mrr = p_main.minimum_rotated_rectangle
        if mrr is not None and mrr.geom_type == "Polygon":
            coords = list(mrr.exterior.coords)
            e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            min_w = min(e1, e2)
            max_l = max(e1, e2, 1e-6)
            aspect = min_w / max_l  # 1.0 = square, < 0.25 = very narrow strip
        else:
            min_w = math.sqrt(area)
            aspect = 0.6
    except Exception:
        min_w = math.sqrt(area)
        aspect = 0.6

    # Area adequacy score (ideal residential plot >= 500 m², optimal >= 700 m²)
    area_sc = min(100.0, max(0.0, (usable_area_m2 / 700.0) * 100.0))
    # Width adequacy score (for house + setbacks, width >= 18 m is comfortable)
    width_sc = min(100.0, max(0.0, ((min_w - 8.0) / 14.0) * 100.0))
    compact_sc = min(100.0, max(0.0, (pp / 0.78) * 100.0))
    aspect_sc = min(100.0, max(0.0, (aspect / 0.65) * 100.0))
    total_sc = 0.35 * area_sc + 0.30 * width_sc + 0.20 * compact_sc + 0.15 * aspect_sc
    return round(min(100.0, max(0.0, total_sc)), 1), round(pp, 3), round(min_w, 1)


def _compute_pad_earthworks(
    house_poly_d96: Polygon,
    interp: Any,
    fallback_z: float,
    pad_strategy: str = "balanced",
) -> dict[str, float]:
    """Compute exact DEM cut/fill volumes [m³], pad elevation [m], and max cut depth [m] on a 2 m sub-grid."""
    minx, miny, maxx, maxy = house_poly_d96.bounds
    step = 2.0
    xs = np.arange(minx + 0.5 * step, maxx, step, dtype=np.float64)
    ys = np.arange(miny + 0.5 * step, maxy, step, dtype=np.float64)
    if xs.size == 0:
        xs = np.array([0.5 * (minx + maxx)], dtype=np.float64)
    if ys.size == 0:
        ys = np.array([0.5 * (miny + maxy)], dtype=np.float64)

    gx, gy = np.meshgrid(xs, ys)
    pts_x = gx.ravel()
    pts_y = gy.ravel()
    inside = np.array([house_poly_d96.contains(Point(px, py)) for px, py in zip(pts_x, pts_y)], dtype=bool)
    if not np.any(inside):
        pts_x = np.array([float(house_poly_d96.centroid.x)], dtype=np.float64)
        pts_y = np.array([float(house_poly_d96.centroid.y)], dtype=np.float64)
        inside = np.array([True], dtype=bool)

    zs = _sample_dem_points(interp, pts_x[inside], pts_y[inside], fallback_z)
    cell_area = float(house_poly_d96.area) / float(zs.size)

    if pad_strategy == "cut_only":
        pad_z = float(np.min(zs))
    elif pad_strategy == "fill_min":
        pad_z = float(np.percentile(zs, 30))
    else:
        pad_z = float(np.mean(zs))

    diff = zs - pad_z
    cut_m3 = float(np.sum(np.maximum(diff, 0.0)) * cell_area)
    fill_m3 = float(np.sum(np.maximum(-diff, 0.0)) * cell_area)
    max_cut_depth = float(np.max(np.maximum(diff, 0.0)))
    max_fill_depth = float(np.max(np.maximum(-diff, 0.0)))
    relief_span = float(np.max(zs) - np.min(zs))

    return {
        "pad_z_m": round(pad_z, 2),
        "cut_m3": round(cut_m3, 1),
        "fill_m3": round(fill_m3, 1),
        "total_earthworks_m3": round(cut_m3 + fill_m3, 1),
        "max_cut_depth_m": round(max_cut_depth, 2),
        "max_fill_depth_m": round(max_fill_depth, 2),
        "pad_relief_m": round(relief_span, 2),
    }


def place_house_on_parcel_3d(
    parcel_poly_d96: Polygon | MultiPolygon,
    usable_poly_d96: Polygon | MultiPolygon | None,
    spatial_bundle: dict[str, Any],
    house_spec: HouseSpec,
    *,
    is_legally_prohibited: bool = False,
    legal_block_reason: str = "",
    app_mode: str = "compliant",
    hard_excl_poly_d96: Polygon | MultiPolygon | None = None,
) -> dict[str, Any]:
    """Search optimal 3D placement and orientation for the EXACT user-specified house inside a parcel.

    Never force-places a house outside the parcel or on legally prohibited ground: if no valid
    position & rotation fits within ``usable_poly_d96.buffer(-house_spec.setback_m)``, returns
    ``fits=False`` and ``fit_status="Ni mogoče umestiti"`` with the exact reason.
    """
    hs = _coerce_house_spec(house_spec)
    if app_mode == "compliant" and is_legally_prohibited:
        return {
            "fits": False,
            "fit_status_sl": "Ni mogoče umestiti",
            "non_fit_reason_sl": legal_block_reason or "Pravna prepoved gradnje na parceli (Način 1).",
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "retaining_wall_risk_sl": "Ni relevantno",
            "actual_solar_hours": None,
            "daily_unshaded_pct": None,
            "usable_garden_m2": 0.0,
        }

    base_usable = _clean_polygon(usable_poly_d96 if usable_poly_d96 is not None else parcel_poly_d96)
    if base_usable is None:
        return {
            "fits": False,
            "fit_status_sl": "Ni mogoče umestiti",
            "non_fit_reason_sl": "Uporabni del parcele je prazen (0 m²).",
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "retaining_wall_risk_sl": "Ni relevantno",
            "actual_solar_hours": None,
            "daily_unshaded_pct": None,
            "usable_garden_m2": 0.0,
        }

    # Remove explicit hard-exclusion footprints (e.g. existing buildings/water) if provided
    if hard_excl_poly_d96 is not None and not hard_excl_poly_d96.is_empty:
        base_usable = _clean_polygon(base_usable.difference(hard_excl_poly_d96))
        if base_usable is None:
            return {
                "fits": False,
                "fit_status_sl": "Ni mogoče umestiti",
                "non_fit_reason_sl": "Celotno uporabno površino parcele zasedajo obstoječi objekti ali vodne površine.",
                "house_poly_d96": None,
                "house_poly_wgs84": None,
                "orientation_deg": None,
                "pad_z_m": None,
                "cut_m3": None,
                "fill_m3": None,
                "total_earthworks_m3": None,
                "max_cut_depth_m": None,
                "retaining_wall_risk_sl": "Ni relevantno",
                "actual_solar_hours": None,
                "daily_unshaded_pct": None,
                "usable_garden_m2": 0.0,
            }

    usable_area_m2 = float(base_usable.area)
    # Apply required setback inward from boundary
    inner = _clean_polygon(base_usable.buffer(-hs.setback_m))
    if inner is None or float(inner.area) < hs.footprint_m2 * 0.98:
        return {
            "fits": False,
            "fit_status_sl": "Ni mogoče umestiti",
            "non_fit_reason_sl": (
                f"Po upoštevanju odmika {hs.setback_m:.1f} m je gradbeno polje "
                f"({0.0 if inner is None else float(inner.area):.0f} m²) premajhno ali preozko za "
                f"hišo {hs.width_m:.0f} × {hs.length_m:.0f} m ({hs.footprint_m2:.0f} m²)."
            ),
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "retaining_wall_risk_sl": "Ni relevantno",
            "actual_solar_hours": None,
            "daily_unshaded_pct": None,
            "usable_garden_m2": round(usable_area_m2, 1),
        }

    # Build DEM interpolator for exact terrain cut/fill evaluation
    mg = spatial_bundle["master_grid"]
    rasters = spatial_bundle.get("rasters") or {}
    elev_arr = np.asarray(rasters["elevation_m"].values, dtype=np.float32)
    interp, fallback_z = _build_dem_interpolator(elev_arr, mg)

    # Generate candidate placement centers inside inner envelope
    candidate_pts: list[tuple[float, float]] = []
    sub_polys = list(inner.geoms) if inner.geom_type == "MultiPolygon" else [inner]
    sub_polys.sort(key=lambda g: g.area, reverse=True)
    for sp in sub_polys[:3]:
        if float(sp.area) < hs.footprint_m2 * 0.98:
            continue
        c = sp.centroid
        if sp.contains(c):
            candidate_pts.append((float(c.x), float(c.y)))
        rp = sp.representative_point()
        candidate_pts.append((float(rp.x), float(rp.y)))
        minx, miny, maxx, maxy = sp.bounds
        nx = max(3, min(7, int((maxx - minx) / 6.0) + 1))
        ny = max(3, min(7, int((maxy - miny) / 6.0) + 1))
        for gx in np.linspace(minx + 1.0, maxx - 1.0, nx):
            for gy in np.linspace(miny + 1.0, maxy - 1.0, ny):
                if sp.contains(Point(float(gx), float(gy))):
                    candidate_pts.append((float(gx), float(gy)))

    # Deduplicate candidate centers within 2 m
    dedup_pts: list[tuple[float, float]] = []
    for px, py in candidate_pts:
        if all(math.hypot(px - qx, py - qy) >= 2.0 for qx, qy in dedup_pts):
            dedup_pts.append((px, py))

    # Candidate orientations: 0° = long edge East-West (long facade faces South = optimal solar gain!)
    angles = list(range(0, 180, 15))
    base_rect = box(-0.5 * hs.width_m, -0.5 * hs.length_m, 0.5 * hs.width_m, 0.5 * hs.length_m)
    inner_tol = inner.buffer(0.05)

    best_choice: dict[str, Any] | None = None
    best_obj = -1e12

    for px, py in dedup_pts:
        for ang in angles:
            rot_rect = shapely_rotate(base_rect, float(ang), origin=(0.0, 0.0), use_radians=False)
            cand_poly = shapely_translate(rot_rect, xoff=px, yoff=py)
            if not inner_tol.contains(cand_poly):
                continue

            ew = _compute_pad_earthworks(cand_poly, interp, fallback_z, pad_strategy=hs.pad_strategy)
            # Solar orientation score: angle=0° (width along E-W, main facade facing South) is optimal (100)
            # Deviation from 0°/180° reduces passive solar gain
            dev_from_ew = min(ang, 180 - ang)
            orient_score = 100.0 - (dev_from_ew / 90.0) * 30.0
            # Objective: minimize earthworks & retaining wall depth, reward south orientation
            ew_penalty = ew["total_earthworks_m3"] * 0.35 + max(0.0, ew["max_cut_depth_m"] - 1.0) * 80.0
            obj = orient_score - ew_penalty
            if obj > best_obj:
                best_obj = obj
                best_choice = {
                    "poly_d96": cand_poly,
                    "orientation_deg": float(ang),
                    "orient_score": round(orient_score, 1),
                    **ew,
                }

    if best_choice is None:
        return {
            "fits": False,
            "fit_status_sl": "Ni mogoče umestiti",
            "non_fit_reason_sl": (
                f"Zaradi oblike ali preozke geometrije parcele hiše {hs.width_m:.0f} × {hs.length_m:.0f} m "
                f"ob odmiku {hs.setback_m:.1f} m ni mogoče v celoti umestiti znotraj uporabnega poligona."
            ),
            "house_poly_d96": None,
            "house_poly_wgs84": None,
            "orientation_deg": None,
            "pad_z_m": None,
            "cut_m3": None,
            "fill_m3": None,
            "total_earthworks_m3": None,
            "max_cut_depth_m": None,
            "retaining_wall_risk_sl": "Ni relevantno",
            "actual_solar_hours": None,
            "daily_unshaded_pct": None,
            "usable_garden_m2": round(usable_area_m2, 1),
        }

    # Compute exact hourly astronomical solar insolation on the placed 3D house
    bldg_rec = {
        "id": "H-1",
        "poly_d96": best_choice["poly_d96"],
        "height_m": hs.height_m,
        "base_elev_m": best_choice["pad_z_m"],
        "pad_z_m": best_choice["pad_z_m"],
    }
    existing_bldgs = (spatial_bundle.get("vectors") or {}).get("buildings") or []
    try:
        sol_res = compute_hourly_solar_insolation([bldg_rec], existing_bldgs, spatial_bundle, season=hs.season)
        actual_sun_h = round(float(sol_res.get("daily_sun_hours", sol_res.get("mean_daily_sun_hours", 0.0))), 2)
        unshaded_pct = round(float(sol_res.get("daily_unshaded_pct", sol_res.get("mean_unshaded_pct", 0.0))), 1)
        hourly_curve = sol_res.get("hourly_profile") or []
    except Exception:
        actual_sun_h = 0.0
        unshaded_pct = 0.0
        hourly_curve = []

    max_cut_d = float(best_choice["max_cut_depth_m"])
    if max_cut_d > 2.2:
        wall_risk = f"Visoko (izkop {max_cut_d:.1f} m — potreben podporni zid)"
    elif max_cut_d > 1.2:
        wall_risk = f"Zmerno (izkop {max_cut_d:.1f} m — verjeten nižji oporni zid)"
    else:
        wall_risk = f"Nizko (izkop {max_cut_d:.1f} m — brez podpornega zidu)"

    # Remaining usable garden area = usable area minus house footprint and ~35 m² parking/access apron
    usable_garden_m2 = max(0.0, usable_area_m2 - hs.footprint_m2 - min(35.0, usable_area_m2 * 0.1))

    # 3D Line-of-Sight Viewshed, Privacy & Winter vs. Summer Solstice Solar Analysis
    hc = best_choice["poly_d96"].centroid
    viewshed_res = compute_parcel_viewshed_and_privacy(
        (float(hc.x), float(hc.y)),
        float(best_choice["pad_z_m"]),
        spatial_bundle,
        house_poly_d96=best_choice["poly_d96"],
    )
    solstice_res = compute_solstice_sun_hours(
        best_choice["poly_d96"],
        float(best_choice["pad_z_m"]),
        spatial_bundle,
        house_height_m=hs.height_m,
    )

    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    house_wgs = mapping(shapely_transform(to_wgs, best_choice["poly_d96"]))

    return {
        "fits": True,
        "fit_status_sl": f"Da ({hs.width_m:.0f} × {hs.length_m:.0f} m, orient. {best_choice['orientation_deg']:.0f}°)",
        "non_fit_reason_sl": "",
        "house_poly_d96": best_choice["poly_d96"],
        "house_poly_wgs84": house_wgs,
        "orientation_deg": best_choice["orientation_deg"],
        "orient_score": best_choice["orient_score"],
        "pad_z_m": best_choice["pad_z_m"],
        "cut_m3": best_choice["cut_m3"],
        "fill_m3": best_choice["fill_m3"],
        "total_earthworks_m3": best_choice["total_earthworks_m3"],
        "max_cut_depth_m": max_cut_d,
        "max_fill_depth_m": best_choice["max_fill_depth_m"],
        "pad_relief_m": best_choice["pad_relief_m"],
        "retaining_wall_risk_sl": wall_risk,
        "actual_solar_hours": actual_sun_h,
        "daily_unshaded_pct": unshaded_pct,
        "hourly_solar_curve": hourly_curve,
        "usable_garden_m2": round(usable_garden_m2, 1),
        "viewshed": viewshed_res,
        "solstice": solstice_res,
    }


# ---------------------------------------------------------------------------
# 6. Core 2D-vs-3D Parcel Comparison & Strictly Consistent Re-Ranking
# ---------------------------------------------------------------------------
def _score_slope(slope_deg: float | None) -> float:
    if slope_deg is None or not np.isfinite(slope_deg):
        return 50.0
    s = float(slope_deg)
    if s <= 4.0:
        return 100.0
    if s <= 12.0:
        return round(100.0 - ((s - 4.0) / 8.0) * 30.0, 1)
    if s <= 22.0:
        return round(70.0 - ((s - 12.0) / 10.0) * 55.0, 1)
    return max(0.0, round(15.0 - (s - 22.0) * 1.5, 1))


def _score_slope_3d(mean_slope_deg: float | None, cut_fill_m3: float, max_cut_depth_m: float) -> float:
    """3D terrain/earthworks score integrating actual building pad cut/fill and retaining wall depth."""
    base_s = _score_slope(mean_slope_deg)
    ew_score = max(0.0, min(100.0, 100.0 - (cut_fill_m3 / 4.5)))  # 0 m³ -> 100, 450 m³ -> 0
    wall_pen = max(0.0, (max_cut_depth_m - 1.0) * 18.0)
    return round(max(0.0, min(100.0, 0.30 * base_s + 0.70 * ew_score - wall_pen)), 1)


def _score_solar_3d(actual_solar_hours: float, orient_score: float, season: str) -> float:
    max_h = 11.0 if season == "summer" else (9.0 if season == "equinox" else 6.5)
    h_sc = max(0.0, min(100.0, (actual_solar_hours / max_h) * 100.0))
    return round(0.80 * h_sc + 0.20 * float(orient_score), 1)


def _score_distance(dist_m: float | None, best_m: float, worst_m: float) -> float:
    if dist_m is None or not np.isfinite(dist_m):
        return 50.0  # Neutral when OSM / GJI missing — never invent fake 0 m or 999 m!
    d = max(0.0, float(dist_m))
    if d <= best_m:
        return 100.0
    if d >= worst_m:
        return 10.0
    return round(100.0 - ((d - best_m) / max(1.0, worst_m - best_m)) * 90.0, 1)


def _normalize_relative_cost_scores(cost_values: list[float | None]) -> list[float]:
    """Convert total parcel costs [€] across compared parcels into consistent 0–100 scores (cheaper = higher)."""
    known = [float(v) for v in cost_values if v is not None and np.isfinite(float(v)) and float(v) > 0]
    if not known:
        return [50.0] * len(cost_values)
    c_min = min(known)
    c_max = max(known)
    out: list[float] = []
    for v in cost_values:
        if v is None or not np.isfinite(float(v)) or float(v) <= 0:
            out.append(50.0)
        elif c_max <= c_min * 1.001:
            out.append(85.0)
        else:
            # Best parcel gets 95, worst gets 25 (or scales cleanly with actual ratio)
            ratio = (float(v) - c_min) / (c_max - c_min)
            out.append(round(95.0 - ratio * 70.0, 1))
    return out


def compare_parcels_2d_vs_3d(
    parcels: list[dict[str, Any]],
    spatial_bundle: dict[str, Any],
    *,
    weights: dict[str, float] | None = None,
    preset_key: str = "uravnotezena_izbira",
    house_spec: HouseSpec | dict[str, Any] | None = None,
    unit_assumptions: dict[str, Any] | None = None,
    app_mode: str = "compliant",
    building_typology: str = "A",
    opn_gdf: Any = None,
) -> dict[str, Any]:
    """Run full 2D evaluation, identical-house 3D placement on every parcel, financial estimation, and strict 2D-vs-3D re-ranking.

    Each item in ``parcels`` should provide:
      - ``name`` (e.g. "Parcela A")
      - ``polygon_d96`` (Shapely Polygon/MultiPolygon in EPSG:3794) OR ``polygon_wgs84`` (GeoJSON dict)
      - Optional financial overrides: ``asking_price_eur``, ``price_per_m2_eur``, ``price_mode``,
        ``manual_driveway_eur``, ``manual_utilities_eur``, ``manual_road_distance_m``.
    """
    hs = (
        house_spec.sanitized()
        if isinstance(house_spec, HouseSpec)
        else HouseSpec(**{k: v for k, v in (house_spec or {}).items() if k in HouseSpec.__dataclass_fields__}).sanitized()
    )
    norm_w = normalize_parcel_weights(weights)
    w_pct = {k: round(norm_w[k] * 100.0, 1) for k in PARCEL_CRITERIA_KEYS}

    mg = spatial_bundle["master_grid"]
    rasters = spatial_bundle.get("rasters") or {}
    b_stats = spatial_bundle.get("stats") or {}
    osm_ok = (
        spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
        and b_stats.get("osm_roads", b_stats.get("roads_count", 1)) > 0
    )
    osm_svc_ok = (
        spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
        and b_stats.get("osm_services", b_stats.get("services_count", 1)) > 0
    )

    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
    records: list[dict[str, Any]] = []

    for idx, p_in in enumerate(parcels):
        p_name = str(p_in.get("name") or f"Parcela {chr(65 + idx)}").strip()
        poly_d96 = _clean_polygon(p_in.get("polygon_d96"))
        if poly_d96 is None and p_in.get("polygon_wgs84"):
            from shapely.geometry import shape as _shape

            poly_d96 = _clean_polygon(shapely_transform(to_d96, _shape(p_in["polygon_wgs84"])))
        if poly_d96 is None:
            continue

        total_area_m2 = round(float(poly_d96.area), 1)

        # 1. Exact legal permissibility intersection in EPSG:3794
        isect = intersect_polygon_with_permissibility(
            poly_d96,
            spatial_bundle,
            building_typology=building_typology,
            opn_gdf=opn_gdf,
            min_setback_m=hs.setback_m,
        )
        has_off_opn = bool(isect.get("has_official_opn"))
        zelena_m2 = float(isect.get("zelena_area_m2", 0.0))
        rumena_m2 = float(isect.get("rumena_area_m2", 0.0))
        rdeca_m2 = float(isect.get("rdeca_area_m2", 0.0))
        siva_m2 = float(isect.get("siva_area_m2", 0.0))

        if app_mode == "compliant":
            usable_poly_d96 = isect.get("buildable_zelena_poly_d96") or isect.get("zelena_geom_d96")
            usable_area_m2 = round(float(usable_poly_d96.area), 1) if usable_poly_d96 is not None else 0.0
            is_legally_prohibited = not bool(isect.get("can_generate_mode1", False))
            legal_block_reason = str(isect.get("block_reason_sl") or "")
        else:
            usable_poly_d96 = poly_d96
            usable_area_m2 = total_area_m2
            is_legally_prohibited = False
            legal_block_reason = ""

        # Permissibility label & required verification count
        if not has_off_opn:
            perm_label = "SIVA — Manjka uradni OPN"
        elif zelena_m2 >= total_area_m2 * 0.5 and not is_legally_prohibited:
            perm_label = "ZELENA — Dopustno"
        elif zelena_m2 > 0 and not is_legally_prohibited:
            perm_label = f"DELNO ZELENA ({isect['zelena_pct']:.0f} %)"
        elif rumena_m2 > 0:
            perm_label = "RUMENA — Pogojno / soglasja"
        else:
            perm_label = "RDEČA — Prepovedano"

        extra_checks: list[str] = []
        if rumena_m2 > 0:
            extra_checks.append("Pogojni pravni režimi / soglasja (RUMENA)")
        if siva_m2 > 0 or not has_off_opn:
            extra_checks.append("Uradni OPN / lokacijska informacija")
        if not (bool(spatial_bundle.get("flood_is_official")) or "uradni" in str(spatial_bundle.get("flood_provenance") or "").lower()):
            extra_checks.append("Uradna poplavna karta (DRSV)")
        if not (bool(spatial_bundle.get("landslide_is_official")) or "uradni" in str(spatial_bundle.get("landslide_provenance") or "").lower()):
            extra_checks.append("Uradna karta plazljivosti (GeoZS)")
        if p_in.get("manual_utilities_eur") is None:
            extra_checks.append("Komunalni priključki (GJI)")
        if not osm_ok and p_in.get("manual_road_distance_m") is None:
            extra_checks.append("Dostop do javne ceste (OSM nedosegljiv)")

        # 2. Sample real D96/TM rasters inside parcel
        mean_slope = _sample_raster_mean_in_poly(rasters.get("slope_deg"), poly_d96, mg)
        mean_solar = _sample_raster_mean_in_poly(rasters.get("solar_index"), poly_d96, mg)
        flood_raw = _sample_raster_mean_in_poly(rasters.get("flood_hazard_score"), poly_d96, mg)
        land_raw = _sample_raster_mean_in_poly(rasters.get("landslide_hazard_score"), poly_d96, mg)
        dist_builtup = _sample_raster_mean_in_poly(rasters.get("dist_builtup_m"), poly_d96, mg)

        if p_in.get("manual_road_distance_m") is not None:
            dist_roads: float | None = max(0.0, float(p_in["manual_road_distance_m"]))
        elif osm_ok:
            dist_roads = _sample_raster_mean_in_poly(rasters.get("dist_roads_m"), poly_d96, mg)
        else:
            dist_roads = None

        dist_services = _sample_raster_mean_in_poly(rasters.get("dist_services_m"), poly_d96, mg) if osm_svc_ok else None

        # Normalize hazard safety score [0..100]
        f100 = (float(flood_raw) * 100.0 if float(flood_raw) <= 1.0 else float(flood_raw)) if flood_raw is not None else 0.0
        l100 = (float(land_raw) * 100.0 if float(land_raw) <= 1.0 else float(land_raw)) if land_raw is not None else 0.0
        hazard_safety_sc = round(max(0.0, min(100.0, 100.0 - max(f100, l100))), 1)

        # 3. 2D preliminary earthworks estimate (from parcel mean slope & footprint BEFORE 3D placement)
        if mean_slope is not None:
            tan_s = math.tan(math.radians(max(0.0, float(mean_slope))))
            est_cut_2d = round(0.125 * hs.footprint_m2 * hs.width_m * tan_s, 1)
            est_fill_2d = est_cut_2d
        else:
            est_cut_2d = None
            est_fill_2d = None

        cost_2d = estimate_parcel_costs(
            total_area_m2=total_area_m2,
            usable_area_m2=usable_area_m2,
            cut_m3=est_cut_2d,
            fill_m3=est_fill_2d,
            mean_slope_deg=mean_slope,
            max_cut_depth_m=None,
            house_width_m=hs.width_m,
            road_distance_m=dist_roads,
            asking_price_eur=p_in.get("asking_price_eur"),
            price_per_m2_eur=p_in.get("price_per_m2_eur"),
            price_mode=str(p_in.get("price_mode") or "total"),
            manual_driveway_eur=p_in.get("manual_driveway_eur"),
            manual_utilities_eur=p_in.get("manual_utilities_eur"),
            unit_assumptions=unit_assumptions,
        )

        shape_2d_sc, compactness_pp, min_width_m = _shape_score_2d(
            usable_poly_d96 if usable_poly_d96 is not None else poly_d96,
            usable_area_m2,
        )

        # 4. 3D exact identical-house placement & optimization
        place_3d = place_house_on_parcel_3d(
            poly_d96,
            usable_poly_d96,
            spatial_bundle,
            hs,
            is_legally_prohibited=is_legally_prohibited,
            legal_block_reason=legal_block_reason,
            app_mode=app_mode,
        )

        # 4b. DEM least-cost driveway route from nearest OSM road (honestly 'missing_data' if OSM offline)
        ent_pt = place_3d["house_poly_d96"].centroid if place_3d["fits"] else poly_d96.representative_point()
        driveway_route = compute_driveway_route((float(ent_pt.x), float(ent_pt.y)), spatial_bundle)
        eff_road_dist_3d = (
            float(p_in["manual_road_distance_m"])
            if p_in.get("manual_road_distance_m") is not None
            else (
                float(driveway_route["route_length_m"])
                if (driveway_route.get("status") == "ok" and driveway_route.get("route_length_m") is not None)
                else dist_roads
            )
        )

        # Recompute financial costs with exact 3D DEM cut/fill, retaining wall depth & least-cost driveway length
        cost_3d = estimate_parcel_costs(
            total_area_m2=total_area_m2,
            usable_area_m2=usable_area_m2,
            cut_m3=place_3d["cut_m3"] if place_3d["fits"] else est_cut_2d,
            fill_m3=place_3d["fill_m3"] if place_3d["fits"] else est_fill_2d,
            mean_slope_deg=mean_slope,
            max_cut_depth_m=place_3d["max_cut_depth_m"] if place_3d["fits"] else None,
            house_width_m=hs.width_m,
            road_distance_m=eff_road_dist_3d,
            asking_price_eur=p_in.get("asking_price_eur"),
            price_per_m2_eur=p_in.get("price_per_m2_eur"),
            price_mode=str(p_in.get("price_mode") or "total"),
            manual_driveway_eur=p_in.get("manual_driveway_eur"),
            manual_utilities_eur=p_in.get("manual_utilities_eur"),
            unit_assumptions=unit_assumptions,
        )

        # 5. Criterion scores (0..100) for 2D and 3D (cost criterion filled right after loop)
        slope_2d_sc = _score_slope(mean_slope)
        solar_2d_sc = round(max(0.0, min(100.0, float(mean_solar))), 1) if mean_solar is not None else 50.0
        util_sc = _score_distance(dist_builtup, 120.0, 1000.0)
        roads_sc = _score_distance(dist_roads, 30.0, 400.0)
        services_sc = _score_distance(dist_services, 400.0, 2200.0)

        if place_3d["fits"]:
            slope_3d_sc = _score_slope_3d(mean_slope, float(place_3d["total_earthworks_m3"]), float(place_3d["max_cut_depth_m"]))
            solar_3d_sc = _score_solar_3d(float(place_3d["actual_solar_hours"]), float(place_3d["orient_score"]), hs.season)
            # 3D shape/usability score: rewards generous usable garden (>= 400 m² = 100) + fit margin
            garden_sc = min(100.0, max(10.0, (float(place_3d["usable_garden_m2"]) / 450.0) * 100.0))
            shape_3d_sc = round(0.40 * shape_2d_sc + 0.60 * garden_sc, 1)
        else:
            slope_3d_sc = slope_2d_sc
            solar_3d_sc = solar_2d_sc
            shape_3d_sc = 0.0

        conf = compute_parcel_data_confidence(
            spatial_bundle,
            has_official_opn=has_off_opn,
            has_asking_price=cost_3d["base"]["purchase_price_eur"] is not None,
            has_manual_utilities=p_in.get("manual_utilities_eur") is not None,
        )

        records.append(
            {
                "name": p_name,
                "polygon_d96": poly_d96,
                "usable_poly_d96": usable_poly_d96,
                "total_area_m2": total_area_m2,
                "usable_area_m2": usable_area_m2,
                "compactness_pp": compactness_pp,
                "min_width_m": min_width_m,
                "mean_slope_deg": round(float(mean_slope), 1) if mean_slope is not None else None,
                "mean_solar_2d": round(float(mean_solar), 1) if mean_solar is not None else None,
                "dist_roads_m": round(float(eff_road_dist_3d), 0) if eff_road_dist_3d is not None else None,
                "dist_services_m": round(float(dist_services), 0) if dist_services is not None else None,
                "dist_builtup_m": round(float(dist_builtup), 0) if dist_builtup is not None else None,
                "permissibility_label_sl": perm_label,
                "is_legally_prohibited": is_legally_prohibited,
                "legal_block_reason_sl": legal_block_reason,
                "extra_checks_list": extra_checks,
                "extra_checks_count": len(extra_checks),
                "intersection": isect,
                "cost_2d": cost_2d,
                "cost_3d": cost_3d,
                "placement_3d": place_3d,
                "driveway_route": driveway_route,
                "data_confidence": conf,
                "criteria_2d": {
                    "slope": slope_2d_sc,
                    "solar": solar_2d_sc,
                    "hazards": hazard_safety_sc,
                    "utilities": util_sc,
                    "roads": roads_sc,
                    "services": services_sc,
                    "shape": shape_2d_sc,
                    "costs": 50.0,
                },
                "criteria_3d": {
                    "slope": slope_3d_sc,
                    "solar": solar_3d_sc,
                    "hazards": hazard_safety_sc,
                    "utilities": util_sc,
                    "roads": roads_sc,
                    "services": services_sc,
                    "shape": shape_3d_sc,
                    "costs": 50.0,
                },
            }
        )

    # 6. Compute relative cost criterion scores across all parcels.
    # CRITICAL: Never treat an unknown purchase price (None) as 0 €!
    # If >= 2 parcels have a known purchase price, compare total_cost_eur ONLY among those parcels
    # (parcels with unknown purchase price are excluded from total purchase cost comparison and get neutral 50.0).
    # Otherwise, compare strictly on site-preparation cost (prep_cost_eur) so comparison stays apples-to-apples.
    def _known_total(c_obj: dict[str, Any]) -> float | None:
        b = c_obj["base"]
        if b.get("purchase_price_eur") is not None and b.get("total_cost_eur") is not None:
            return float(b["total_cost_eur"])
        return None

    def _known_prep(c_obj: dict[str, Any]) -> float | None:
        b = c_obj["base"]
        if b.get("prep_cost_eur") is not None and float(b["prep_cost_eur"]) > 0:
            return float(b["prep_cost_eur"])
        return None

    totals_2d = [_known_total(r["cost_2d"]) for r in records]
    totals_3d = [_known_total(r["cost_3d"]) for r in records]
    priced_count = sum(1 for v in totals_3d if v is not None)
    if priced_count >= 2:
        cost_sc_2d = _normalize_relative_cost_scores(totals_2d)
        cost_sc_3d = _normalize_relative_cost_scores(totals_3d)
        cost_basis_sl = (
            f"Primerjava skupnih stroškov (nakup + priprava) med {priced_count} parcelami z znano nakupno ceno; "
            "parcele brez vnesene cene so izključene iz primerjave skupnih nakupnih stroškov (nevtralna ocena 50/100)."
        )
    else:
        cost_sc_2d = _normalize_relative_cost_scores([_known_prep(r["cost_2d"]) for r in records])
        cost_sc_3d = _normalize_relative_cost_scores([_known_prep(r["cost_3d"]) for r in records])
        cost_basis_sl = (
            "Primerjava le stroškov priprave zemljišča (nakupna cena ni vnesena za vsaj 2 parceli — "
            "manjkajoča cena ni obravnavana kot 0 €)."
        )

    for rec, cs2, cs3 in zip(records, cost_sc_2d, cost_sc_3d):
        rec["purchase_price_known"] = rec["cost_3d"]["base"].get("purchase_price_eur") is not None
        rec["excluded_from_purchase_cost_comparison"] = not rec["purchase_price_known"]
        rec["criteria_2d"]["costs"] = cs2
        rec["criteria_3d"]["costs"] = cs3
        # Incorporate actual driveway slope penalty in 3D roads score when OSM route is available
        dr_r = rec.get("driveway_route") or {}
        if dr_r.get("status") == "ok" and dr_r.get("max_slope_pct") is not None:
            ms_pct = float(dr_r["max_slope_pct"])
            slope_pen = max(0.0, (ms_pct - 10.0) * 3.5)
            rec["criteria_3d"]["roads"] = round(max(5.0, min(100.0, rec["criteria_3d"]["roads"] - slope_pen)), 1)
        rec["score_2d"] = round(sum(norm_w[k] * rec["criteria_2d"][k] for k in PARCEL_CRITERIA_KEYS), 2)
        rec["score_3d"] = round(sum(norm_w[k] * rec["criteria_3d"][k] for k in PARCEL_CRITERIA_KEYS), 2)
        rec["weighted_2d"] = {k: round(norm_w[k] * rec["criteria_2d"][k], 2) for k in PARCEL_CRITERIA_KEYS}
        rec["weighted_3d"] = {k: round(norm_w[k] * rec["criteria_3d"][k], 2) for k in PARCEL_CRITERIA_KEYS}
        rec["eligible_2d"] = not rec["is_legally_prohibited"]
        rec["eligible_3d"] = (not rec["is_legally_prohibited"]) and bool(rec["placement_3d"]["fits"])

    # 7. Strict, mathematically consistent ranking for 2D and 3D (hard exclusions NEVER beat eligible parcels)
    def _sort_key_2d(r: dict[str, Any]) -> tuple[int, float, float, str]:
        tot_c = r["cost_2d"]["base"]["total_cost_eur"]
        return (0 if r["eligible_2d"] else 1, -r["score_2d"], tot_c if tot_c is not None else 1e12, r["name"])

    def _sort_key_3d(r: dict[str, Any]) -> tuple[int, float, float, str]:
        tot_c = r["cost_3d"]["base"]["total_cost_eur"]
        return (0 if r["eligible_3d"] else 1, -r["score_3d"], tot_c if tot_c is not None else 1e12, r["name"])

    order_2d = sorted(records, key=_sort_key_2d)
    rk2 = 0
    for r in order_2d:
        if r["eligible_2d"]:
            rk2 += 1
            r["rank_2d"] = rk2
        else:
            r["rank_2d"] = None

    order_3d = sorted(records, key=_sort_key_3d)
    rk3 = 0
    for r in order_3d:
        if r["eligible_3d"]:
            rk3 += 1
            r["rank_3d"] = rk3
        else:
            r["rank_3d"] = None

    # 8. Rank changes & concrete numeric reasons for change
    rank_changes: list[dict[str, Any]] = []
    for r in order_3d:
        r2 = r["rank_2d"]
        r3 = r["rank_3d"]
        if r2 is not None and r3 is not None:
            delta = r2 - r3  # positive = improved (e.g. #2 -> #1 = +1)
            sign = f"+{delta}" if delta > 0 else str(delta)
            chg_txt = f"{r['name']}: #{r2} → #{r3} ({sign})"
        elif r2 is not None and r3 is None:
            delta = None
            chg_txt = f"{r['name']}: #{r2} → Ni mogoče umestiti"
        else:
            delta = None
            chg_txt = f"{r['name']}: Pravna prepoved / ne ustreza"

        # Top criterion shifts from 2D -> 3D
        shifts = [
            (k, round(r["weighted_3d"][k] - r["weighted_2d"][k], 2))
            for k in PARCEL_CRITERIA_KEYS
        ]
        shifts.sort(key=lambda t: abs(t[1]), reverse=True)
        reason_parts: list[str] = []
        if not r["eligible_3d"]:
            reason_parts.append(r["placement_3d"]["non_fit_reason_sl"] or r["legal_block_reason_sl"])
        else:
            p3 = r["placement_3d"]
            c3 = r["cost_3d"]["base"]
            reason_parts.append(
                f"3D izkop/nasip: {p3['cut_m3']:.0f}/{p3['fill_m3']:.0f} m³ (skupaj {p3['total_earthworks_m3']:.0f} m³)"
            )
            sol_d = p3.get("solstice") or {}
            if sol_d.get("winter_sun_hours") is not None and sol_d.get("summer_sun_hours") is not None:
                reason_parts.append(
                    f"sonce zima/poletje: {sol_d['winter_sun_hours']:.1f} / {sol_d['summer_sun_hours']:.1f} h"
                )
            else:
                reason_parts.append(f"dejanska osončenost: {p3['actual_solar_hours']:.1f} h/dan")
            dr_d = r.get("driveway_route") or {}
            if dr_d.get("status") == "ok" and dr_d.get("route_length_m") is not None:
                reason_parts.append(f"dovoz: {dr_d['route_length_m']:.0f} m (maks. {dr_d.get('max_slope_pct', 0.0):.1f} %)")
            reason_parts.append(f"uporabni vrt: {p3['usable_garden_m2']:.0f} m²")
            if c3["prep_cost_eur"] is not None:
                reason_parts.append(f"priprava (srednji): {fmt_eur(c3['prep_cost_eur'])}")
            top_k, top_d = shifts[0]
            if abs(top_d) >= 0.3:
                reason_parts.append(
                    f"največji vpliv 2D→3D: {PARCEL_CRITERIA_META[top_k]['short_sl']} ({top_d:+.1f} točk)"
                )

        r["rank_delta"] = delta
        r["rank_change_sl"] = chg_txt
        r["change_reason_sl"] = "; ".join(reason_parts)
        sc2_rc = f"{float(r['score_2d']):.1f}" if (r.get("score_2d") is not None and np.isfinite(float(r["score_2d"]))) else "—"
        sc3_rc = (
            f"{float(r['score_3d']):.1f}"
            if (r.get("eligible_3d") and r.get("score_3d") is not None and np.isfinite(float(r["score_3d"])))
            else "—"
        )
        rank_changes.append(
            {
                "Parcela": r["name"],
                "Začetni rang (2D)": f"#{r2}" if r2 is not None else "—",
                "Ocena 2D": sc2_rc,
                "Končni rang (3D)": f"#{r3}" if r3 is not None else "Ni mogoče umestiti",
                "Ocena 3D": sc3_rc,
                "Sprememba uvrstitve": chg_txt,
                "Razlogi za spremembo": r["change_reason_sl"],
            }
        )

    # 9. Build Interactive Comparison Table DataFrame (all 14 required indicators!)
    table_rows: list[dict[str, Any]] = []
    for r in order_3d:
        p3 = r["placement_3d"]
        c3 = r["cost_3d"]["base"]
        ew_txt = (
            f"{p3['cut_m3']:.0f} / {p3['fill_m3']:.0f} m³ ({p3['total_earthworks_m3']:.0f} m³)"
            if p3["fits"]
            else "Ni mogoče umestiti"
        )
        solar_txt = (
            f"{p3['actual_solar_hours']:.1f} h/dan ({r['mean_solar_2d']:.0f}/100)"
            if (p3["fits"] and r["mean_solar_2d"] is not None)
            else (f"{r['mean_solar_2d']:.0f}/100" if r["mean_solar_2d"] is not None else "Neznano")
        )
        sol_d = p3.get("solstice") or {}
        w_sun_h = sol_d.get("winter_sun_hours") if p3["fits"] else None
        s_sun_h = sol_d.get("summer_sun_hours") if p3["fits"] else None
        table_rows.append(
            {
                "Parcela": r["name"],
                "Površina parcele [m²]": r["total_area_m2"],
                "Uporabna površina [m²]": r["usable_area_m2"],
                "Nakupna cena [€]": c3["purchase_price_eur"],
                "Povprečni naklon [°]": r["mean_slope_deg"],
                "Osončenost": solar_txt,
                "Zimsko sonce (21. 12.) [h]": w_sun_h,
                "Poletno sonce (21. 6.) [h]": s_sun_h,
                "Dopustnost gradnje": r["permissibility_label_sl"],
                "Št. dodatnih preveritev": r["extra_checks_count"],
                "Količina izkopa in nasipa": ew_txt,
                "Stroški priprave zemljišča [€]": c3["prep_cost_eur"],
                "Skupni ocenjeni stroški [€]": c3["total_cost_eur"],
                "Možnost umestitve želene hiše": p3["fit_status_sl"],
                "Ocena 2D-analize": r["score_2d"],
                "Ocena po 3D-modeliranju": r["score_3d"] if r["eligible_3d"] else None,
                "Končna uvrstitev": f"#{r['rank_3d']}" if r["rank_3d"] is not None else "Ni mogoče umestiti",
                # Hidden numeric helper columns for exact sorting/highlighting
                "_solar_num": float(p3["actual_solar_hours"]) if p3["fits"] else (float(r["mean_solar_2d"] or 0.0) / 15.0),
                "_ew_num": float(p3["total_earthworks_m3"]) if p3["fits"] else None,
                "_rank_num": r["rank_3d"] if r["rank_3d"] is not None else 999,
            }
        )
    comparison_df = pd.DataFrame(table_rows)

    # Cost difference summary between feasible winner and other parcels
    winner = next((r for r in order_3d if r["eligible_3d"]), None)
    cost_diffs: list[dict[str, Any]] = []
    if winner is not None and winner["cost_3d"]["base"]["total_cost_eur"] is not None:
        w_tot = float(winner["cost_3d"]["base"]["total_cost_eur"])
        for r in order_3d:
            if r["name"] == winner["name"]:
                continue
            o_tot = r["cost_3d"]["base"]["total_cost_eur"]
            if o_tot is not None:
                diff = round(float(o_tot) - w_tot, 2)
                cost_diffs.append(
                    {
                        "primerjava": f"{winner['name']} vs. {r['name']}",
                        "razlika_eur": diff,
                        "opis_sl": (
                            f"{winner['name']} je skupno cenejša za {fmt_eur(abs(diff))}"
                            if diff > 0
                            else (f"{winner['name']} je skupno dražja za {fmt_eur(abs(diff))}" if diff < 0 else "Enaki skupni ocenjeni stroški")
                        ),
                    }
                )

    methodology_sl = (
        "**Razlika med 2D in 3D ocenjevanjem:**\n"
        "- **Ocena 2D** ($S_{2D} = \\sum_{i=1}^{8} w_i c_i^{(2D)}$) temelji na prostorskih lastnostih celotne parcele "
        "(povprečni naklon DMR, indeks osončenosti terena, nevarnosti, komunala, ceste, storitve, kompaktnost/širina oblike in predhodna ocena stroškov).\n"
        "- **Ocena 3D** ($S_{3D} = \\sum_{i=1}^{8} w_i c_i^{(3D)}$) na vsako parcelo postavi **enako hišo** "
        f"({hs.width_m:.0f} × {hs.length_m:.0f} m, {hs.floors} et., odmik {hs.setback_m:.1f} m) z optimizacijo lege in orientacije ter posodobi 4 kriterije: "
        "(1) *Naklon* iz točne 3D bilance izkopa/nasipa in globine opornega zidu, (2) *Osončenost* iz dejanskih urnih sončnih žarkov s senčenjem, "
        "(3) *Oblika/uporabnost* iz izvedljivosti umestitve in preostalega uporabnega vrta, (4) *Stroški* iz posodobljenih 3D zemeljskih del in podpornih zidov. "
        "Parcele s pravno prepovedjo (Način 1) ali brez možnosti umestitve hiše ne morejo zasesti zmagovalnega mesta."
    )

    result = {
        "parcels_ordered_2d": order_2d,
        "parcels_ordered_3d": order_3d,
        "winner": winner,
        "weights_normalized": norm_w,
        "weights_pct": w_pct,
        "preset_key": preset_key,
        "house_spec": hs.to_dict(),
        "app_mode": app_mode,
        "rank_changes": rank_changes,
        "rank_changes_df": pd.DataFrame(rank_changes),
        "comparison_df": comparison_df,
        "cost_differences": cost_diffs,
        "cost_basis_sl": cost_basis_sl,
        "rank_flipped": bool(
            winner is not None and winner.get("rank_2d") is not None and winner["rank_2d"] != 1
        ),
        "methodology_sl": methodology_sl,
        "disclaimer_sl": INFORMATIVE_DISCLAIMER_SL,
    }
    result["recommendation"] = generate_parcel_recommendation(result, spatial_bundle)
    return result


# ---------------------------------------------------------------------------
# 7. Comprehensive Human-Readable Slovenian Recommendation Engine
# ---------------------------------------------------------------------------
def generate_parcel_recommendation(
    comparison_result: dict[str, Any],
    spatial_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Generate a factual, human-readable Slovenian recommendation strictly from actual computed parcel values."""
    ordered_3d: list[dict[str, Any]] = comparison_result.get("parcels_ordered_3d") or []
    winner: dict[str, Any] | None = comparison_result.get("winner")
    hs = comparison_result.get("house_spec") or {}
    h_dim = f"{float(hs.get('width_m', 12)):.0f} × {float(hs.get('length_m', 10)):.0f} m"

    # Case 0: NO parcel meets requirements
    if winner is None:
        per_parcel = []
        for r in ordered_3d:
            reason = r["legal_block_reason_sl"] if r["is_legally_prohibited"] else r["placement_3d"]["non_fit_reason_sl"]
            per_parcel.append(f"- **{r['name']}:** {reason or 'Ne izpolnjuje prostorskih ali geometrijskih pogojev.'}")
        summary = (
            f"Nobena izmed {len(ordered_3d)} primerjanih parcel trenutno ne izpolnjuje zahtev za umestitev "
            f"izbrane hiše ({h_dim})."
        )
        checklist = [
            "Pridobitev uradne lokacijske informacije pri občini za preveritev dejanske namenske rabe in PIP.",
            "Preveritev možnosti zmanjšanja tlorisnih dimenzij hiše ali prilagoditve odmikov v skladu z občinskim OPN.",
            "Geodetska izmera dejanskih meja parcele in preveritev morebitnih služnosti.",
        ]
        missing = sorted({item for r in ordered_3d for item in r["data_confidence"]["missing_items_sl"]})
        return {
            "has_winner": False,
            "headline_sl": "🚫 Nobena parcela ne izpolnjuje pogojev za umestitev izbrane hiše",
            "narrative_md": summary + "\n\n" + "\n".join(per_parcel),
            "slabosti_sl": ["Nobena izmed primerjanih parcel ne omogoča skladne umestitve zahtevanega objekta."],
            "manjkajoci_podatki_sl": missing or ["Ni zaznanih manjkajočih slojev."],
            "preveritve_pred_nakupom_sl": checklist,
        }

    # Case 1: Feasible winning parcel exists
    w_name = winner["name"]
    w_p3 = winner["placement_3d"]
    w_c3 = winner["cost_3d"]["base"]
    runner_up = next((r for r in ordered_3d if r["name"] != w_name and r["eligible_3d"]), None)
    non_fit_others = [r for r in ordered_3d if not r["eligible_3d"]]

    paragraphs: list[str] = []
    if winner.get("rank_2d") and winner["rank_2d"] != 1:
        paragraphs.append(
            f"Na podlagi celovite 2D in 3D analize je priporočena izbira **{w_name}** "
            f"(končna 3D ocena **{winner['score_3d']:.1f}/100**), ki se je po umestitvi konkretne hiše ({h_dim}) "
            f"povzpela z **#{winner['rank_2d']} mesta (2D)** na **#1 mesto (3D)**."
        )
    else:
        slope_str = f"{winner['mean_slope_deg']:.1f}°" if winner["mean_slope_deg"] is not None else "Neznano"
        paragraphs.append(
            f"Na podlagi celovite 2D in 3D analize je najboljša izbira **{w_name}** "
            f"(2D ocena **{winner['score_2d']:.1f}/100**, končna 3D ocena **{winner['score_3d']:.1f}/100**, "
            f"uporabna površina **{winner['usable_area_m2']:.0f} m²**, povprečni naklon **{slope_str}**)."
        )

    if runner_up is not None:
        r_name = runner_up["name"]
        r_p3 = runner_up["placement_3d"]
        r_c3 = runner_up["cost_3d"]["base"]

        comp_bits: list[str] = []
        wp, rp = w_c3["purchase_price_eur"], r_c3["purchase_price_eur"]
        wt, rt = w_c3["total_cost_eur"], r_c3["total_cost_eur"]
        if wp is not None and rp is not None:
            dp = wp - rp
            if dp > 0:
                comp_bits.append(f"je njena nakupna cena za **{fmt_eur(dp)}** višja od parcele **{r_name}** ({fmt_eur(wp)} vs. {fmt_eur(rp)})")
            elif dp < 0:
                comp_bits.append(f"je že nakupna cena za **{fmt_eur(abs(dp))}** nižja od parcele **{r_name}** ({fmt_eur(wp)} vs. {fmt_eur(rp)})")
        if w_p3["total_earthworks_m3"] is not None and r_p3["total_earthworks_m3"] is not None:
            dew = r_p3["total_earthworks_m3"] - w_p3["total_earthworks_m3"]
            if dew > 10.0:
                comp_bits.append(
                    f"zahteva kar **{dew:.0f} m³** manj izkopov in nasipov ({w_p3['total_earthworks_m3']:.0f} m³ vs. {r_p3['total_earthworks_m3']:.0f} m³)"
                )
            elif dew < -10.0:
                comp_bits.append(
                    f"ima sicer **{abs(dew):.0f} m³** več zemeljskih del ({w_p3['total_earthworks_m3']:.0f} m³ vs. {r_p3['total_earthworks_m3']:.0f} m³)"
                )
        if wt is not None and rt is not None:
            dt = rt - wt
            if dt > 0:
                comp_bits.append(
                    f"skupni ocenjeni stroški nakupa in priprave so nižji za **{fmt_eur(dt)}** ({fmt_eur(wt)} vs. {fmt_eur(rt)})"
                )
            elif dt < 0:
                comp_bits.append(
                    f"skupni ocenjeni stroški so višji za **{fmt_eur(abs(dt))}** ({fmt_eur(wt)} vs. {fmt_eur(rt)}), vendar to odtehtajo prostorske prednosti"
                )
        dsun = float(w_p3["actual_solar_hours"] or 0.0) - float(r_p3["actual_solar_hours"] or 0.0)
        if dsun >= 0.2:
            comp_bits.append(
                f"omogoča boljšo orientacijo in **+{dsun:.1f} h/dan** več sonca ({w_p3['actual_solar_hours']:.1f} vs. {r_p3['actual_solar_hours']:.1f} h/dan)"
            )
        dgard = float(w_p3["usable_garden_m2"]) - float(r_p3["usable_garden_m2"])
        if dgard >= 25.0:
            comp_bits.append(
                f"ohrani **{dgard:.0f} m²** več uporabnega vrta ({w_p3['usable_garden_m2']:.0f} vs. {r_p3['usable_garden_m2']:.0f} m²)"
            )

        if comp_bits:
            lead = f"Čeprav {comp_bits[0]}, " if (wp is not None and rp is not None and wp > rp) else f"V primerjavi s parcelo **{r_name}** ({runner_up['score_3d']:.1f}/100): "
            rest = "; ".join(comp_bits[1:] if (wp is not None and rp is not None and wp > rp) else comp_bits)
            paragraphs.append(lead + (rest + "." if rest else f"dosega višjo končno 3D oceno ({winner['score_3d']:.1f} vs. {runner_up['score_3d']:.1f}/100)."))

    if non_fit_others:
        nf_txt = "; ".join(
            f"**{r['name']}** ({r['legal_block_reason_sl'] if r['is_legally_prohibited'] else r['placement_3d']['non_fit_reason_sl']})"
            for r in non_fit_others
        )
        paragraphs.append(f"Izločene / neustrezne parcele: {nf_txt}.")

    # Weaknesses of recommended parcel (derived strictly from actual metrics)
    slabosti: list[str] = []
    if winner["mean_slope_deg"] is not None and winner["mean_slope_deg"] > 10.0:
        slabosti.append(f"Zmeren do strmejši naklon terena ({winner['mean_slope_deg']:.1f}°), ki povečuje obseg zemeljskih del ({w_p3['total_earthworks_m3']:.0f} m³).")
    if winner["cost_3d"]["retaining_wall_needed"]:
        slabosti.append(f"Tveganje potrebe po podpornem zidu ({w_p3['retaining_wall_risk_sl']}).")
    if winner["dist_services_m"] is not None and winner["dist_services_m"] > 1200.0:
        slabosti.append(f"Večja oddaljenost od javnih storitev ({winner['dist_services_m']:.0f} m).")
    if winner["dist_roads_m"] is not None and winner["dist_roads_m"] > 100.0:
        slabosti.append(f"Daljša ureditev dovoza do javne ceste ({winner['dist_roads_m']:.0f} m).")
    if winner["intersection"].get("rumena_area_m2", 0.0) > 0.0:
        slabosti.append("Del parcele sega v pogojno območje (RUMENA) — potrebna so dodatna soglasja.")
    if runner_up is not None and w_c3["purchase_price_eur"] is not None and runner_up["cost_3d"]["base"]["purchase_price_eur"] is not None:
        if w_c3["purchase_price_eur"] > runner_up["cost_3d"]["base"]["purchase_price_eur"]:
            slabosti.append(
                f"Višja začetna nakupna cena za {fmt_eur(w_c3['purchase_price_eur'] - runner_up['cost_3d']['base']['purchase_price_eur'])} v primerjavi s parcelo {runner_up['name']}."
            )
    if not slabosti:
        lowest_k = min(PARCEL_CRITERIA_KEYS, key=lambda k: winner["criteria_3d"][k])
        slabosti.append(
            f"Relativno najšibkejši kriterij priporočene parcele je {PARCEL_CRITERIA_META[lowest_k]['label_sl'].lower()} "
            f"({winner['criteria_3d'][lowest_k]:.0f}/100)."
        )

    # Missing data list
    missing_all = list(dict.fromkeys(
        list(winner["data_confidence"]["missing_items_sl"])
        + list(winner["cost_3d"]["missing_cost_items_sl"])
    ))
    if not missing_all:
        missing_all = ["Vsi ključni prostorski in stroškovni podatki so bili zagotovljeni; za pravno zavezujoče pogoje je vseeno potreben uradni občinski PIP."]

    # Pre-purchase checklist
    checklist = [
        "Pridobitev uradne **lokacijske informacije** na občini (potrditev PNRP, EUP in veljavnih tekstualnih PIP: FZ, FI, odmiki, oblika strehe).",
        "Preveritev dejanskega poteka in zmogljivosti komunalnih vodov (**GJI** — vodovod, kanalizacija, elektrika, telekomunikacije) ter višine komunalnega prispevka.",
        "Preveritev uradnih kart poplavne nevarnosti (**DRSV**) in plazljivosti (**GeoZS**) ter po potrebi naročilo geološko-geomehanskega poročila.",
        "Geodetska ureditev parcelnih mej in preveritev vpisanih **služnosti dostopa** ter bremen v zemljiški knjigi.",
        "Pridobitev projektnih pogojev upravljavca javne ceste za cestni priključek in morebitnih kulturnovarstvenih/naravovarstvenih soglasij.",
    ]

    return {
        "has_winner": True,
        "winner_name": w_name,
        "headline_sl": f"🏆 Priporočena izbira: {w_name} (3D ocena {winner['score_3d']:.1f}/100)",
        "narrative_md": "\n\n".join(paragraphs),
        "slabosti_sl": slabosti,
        "manjkajoci_podatki_sl": missing_all,
        "preveritve_pred_nakupom_sl": checklist,
    }


def build_parcel_criteria_impact_figure(comparison_result: dict[str, Any]) -> Any:
    """Build a Plotly stacked horizontal bar chart comparing weighted 2D vs. 3D criterion contributions per parcel."""
    import plotly.graph_objects as go

    ordered = comparison_result.get("parcels_ordered_3d") or []
    palette = {
        "slope": "#0F766E",
        "solar": "#F59E0B",
        "hazards": "#EF4444",
        "utilities": "#6366F1",
        "roads": "#3B82F6",
        "services": "#8B5CF6",
        "shape": "#10B981",
        "costs": "#0EA5E9",
    }
    labels: list[str] = []
    for r in ordered:
        labels.append(f"{r['name']} (2D)")
        labels.append(f"{r['name']} (3D)")

    fig = go.Figure()
    for k in PARCEL_CRITERIA_KEYS:
        vals: list[float] = []
        for r in ordered:
            vals.append(float(r["weighted_2d"][k]))
            vals.append(float(r["weighted_3d"][k]) if r["eligible_3d"] else 0.0)
        fig.add_trace(
            go.Bar(
                name=PARCEL_CRITERIA_META[k]["short_sl"],
                y=labels,
                x=vals,
                orientation="h",
                marker_color=palette.get(k, "#64748B"),
                hovertemplate="%{y}<br>" + PARCEL_CRITERIA_META[k]["label_sl"] + ": %{x:.1f} točk<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        title="Vpliv posameznih kriterijev na 2D in 3D oceno (uteženi prispevki)",
        xaxis_title="Skupna utežena ocena [0–100]",
        yaxis={"autorange": "reversed"},
        height=max(300, 75 * len(ordered) + 120),
        margin={"l": 10, "r": 16, "t": 48, "b": 42},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.28, "x": 0.0},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
    )
    return fig


# ---------------------------------------------------------------------------
# 8. 3D Line-of-Sight Viewshed, Privacy & Winter vs. Summer Solstice Solar
# ---------------------------------------------------------------------------
def _extract_existing_buildings_d96(
    spatial_bundle: dict[str, Any],
    center_xy: tuple[float, float],
    max_radius_m: float,
    *,
    default_height_m: float = 8.0,
    exclude_poly: Polygon | None = None,
) -> tuple[list[tuple[Polygon, float, bool]], bool]:
    """Return nearby existing OSM buildings in EPSG:3794 as (poly_d96, height_m, used_default_height)."""
    raw_bldgs = (spatial_bundle.get("vectors") or {}).get("buildings") or []
    if not raw_bldgs:
        return [], False

    cx, cy = float(center_xy[0]), float(center_xy[1])
    search_box = box(cx - max_radius_m, cy - max_radius_m, cx + max_radius_m, cy + max_radius_m)
    to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform

    out: list[tuple[Polygon, float, bool]] = []
    any_default_h = False
    for eb in raw_bldgs:
        ep = eb.get("poly_d96")
        if ep is None and eb.get("geometry") is not None:
            try:
                g_raw = eb["geometry"]
                ep = shape(g_raw) if isinstance(g_raw, dict) else g_raw
                # Heuristic: if bounds look like WGS84 lon/lat, transform to D96/TM
                if ep is not None and not ep.is_empty and abs(ep.bounds[0]) <= 180.0 and abs(ep.bounds[1]) <= 90.0:
                    ep = shapely_transform(to_d96, ep)
            except Exception:
                ep = None
        if ep is None and eb.get("polygon"):
            try:
                ep = Polygon([to_d96(pt[0], pt[1]) for pt in eb["polygon"]])
            except Exception:
                ep = None
        if ep is None or not isinstance(ep, BaseGeometry) or ep.is_empty:
            continue
        if not ep.is_valid:
            ep = shapely_make_valid(ep)
        if ep is None or ep.is_empty:
            continue
        # Unwrap MultiPolygon / GeometryCollection into single Polygon parts so shadow projection never fails on .exterior
        poly_parts: list[Polygon] = []
        if ep.geom_type == "Polygon":
            poly_parts = [ep]
        elif ep.geom_type in ("MultiPolygon", "GeometryCollection"):
            for sub in getattr(ep, "geoms", []):
                if sub.geom_type == "Polygon" and not sub.is_empty:
                    poly_parts.append(sub)
                elif sub.geom_type == "MultiPolygon":
                    poly_parts.extend([p for p in sub.geoms if p.geom_type == "Polygon" and not p.is_empty])
        if not poly_parts:
            continue

        h_raw = eb.get("height_m") if isinstance(eb, dict) else None
        used_def = False
        if h_raw is not None and np.isfinite(float(h_raw)) and float(h_raw) > 1.5:
            h_val = float(h_raw)
        else:
            h_val = float(default_height_m)
            used_def = True
            any_default_h = True
        for pp_part in poly_parts:
            if not pp_part.intersects(search_box):
                continue
            if exclude_poly is not None and pp_part.intersects(exclude_poly) and pp_part.intersection(exclude_poly).area > 0.5 * pp_part.area:
                continue
            out.append((pp_part, h_val, used_def))
    return out, any_default_h


def compute_parcel_viewshed_and_privacy(
    house_center_d96: tuple[float, float],
    pad_z_m: float,
    spatial_bundle: dict[str, Any],
    *,
    eye_height_m: float = 4.5,
    max_dist_m: float = 400.0,
    azimuth_step_deg: int = 5,
    default_bldg_height_m: float = 8.0,
    house_poly_d96: Polygon | None = None,
) -> dict[str, Any]:
    """Cast 3D radial line-of-sight rays (eye level ~4.5 m) across D96/TM DEM and nearby OSM buildings.

    Computes open view share (> 150 m), southern open view share (135°–225°), privacy score
    based on close buildings and direct sightline hits within 40 m, and dominant vista direction.
    """
    cx, cy = float(house_center_d96[0]), float(house_center_d96[1])
    eye_z = float(pad_z_m) + float(eye_height_m)
    mg = spatial_bundle["master_grid"]
    elev_arr = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)
    interp, fb_z = _build_dem_interpolator(elev_arr, mg)

    # Extract nearby OSM buildings + base DEM elevation for each
    near_bldgs, any_default_h = _extract_existing_buildings_d96(
        spatial_bundle,
        (cx, cy),
        max_dist_m + 25.0,
        default_height_m=default_bldg_height_m,
        exclude_poly=house_poly_d96,
    )
    bldg_items: list[tuple[Polygon, float, float]] = []  # (poly, top_z, dist_m)
    center_pt = Point(cx, cy)
    for bp, bh, _ud in near_bldgs:
        bc = bp.centroid
        b_base = float(_sample_dem_points(interp, np.array([bc.x]), np.array([bc.y]), fb_z)[0])
        b_dist = float(center_pt.distance(bp))
        bldg_items.append((bp, b_base + bh, b_dist))

    close_40m = [b for b in bldg_items if b[2] <= 40.0]
    nearest_bldg_m = round(min(b[2] for b in bldg_items), 1) if bldg_items else None

    # Pre-sample radial distances for DEM horizon ray-marching
    step_deg = max(5, min(15, int(azimuth_step_deg)))
    azimuths = list(range(0, 360, step_deg))
    ray_dists = np.arange(20.0, float(max_dist_m) + 0.1, 10.0, dtype=np.float64)
    tan_thresh = math.tan(math.radians(2.0))  # Obstacles rising > 2° above eye level obstruct the view

    profile: list[dict[str, Any]] = []
    building_hits_40m = 0

    for az in azimuths:
        az_rad = math.radians(float(az))
        ux = math.sin(az_rad)
        uy = math.cos(az_rad)

        # 1. DEM terrain occlusion along ray
        rx = cx + ux * ray_dists
        ry = cy + uy * ray_dists
        zs = _sample_dem_points(interp, rx, ry, fb_z)
        terr_blocked = np.where(zs > (eye_z + ray_dists * tan_thresh))[0]
        terr_dist = float(ray_dists[int(terr_blocked[0])]) if terr_blocked.size > 0 else float(max_dist_m)

        # 2. Existing OSM building occlusion along ray
        bldg_dist = float(max_dist_m)
        if bldg_items:
            ray_line = LineString([(cx, cy), (cx + ux * max_dist_m, cy + uy * max_dist_m)])
            for bp, b_top_z, _bd in bldg_items:
                if not ray_line.intersects(bp):
                    continue
                inter = ray_line.intersection(bp)
                if inter.is_empty:
                    continue
                d_hit = float(center_pt.distance(inter))
                if d_hit < 1.0:
                    continue
                blocks_view = (b_top_z > eye_z + d_hit * tan_thresh) or (d_hit <= 40.0 and b_top_z >= eye_z - 0.5)
                if blocks_view and d_hit < bldg_dist:
                    bldg_dist = d_hit

        if bldg_dist < terr_dist and bldg_dist < max_dist_m:
            eff_dist = round(bldg_dist, 1)
            blocker = "building"
            if eff_dist <= 40.0:
                building_hits_40m += 1
        elif terr_dist < max_dist_m:
            eff_dist = round(terr_dist, 1)
            blocker = "terrain"
        else:
            eff_dist = round(float(max_dist_m), 1)
            blocker = "open"

        profile.append(
            {
                "azimuth_deg": az,
                "unobstructed_dist_m": eff_dist,
                "blocker_type": blocker,
                "is_open_150m": eff_dist >= 150.0,
            }
        )

    n_az = max(1, len(profile))
    open_pct = round(100.0 * sum(1 for p in profile if p["is_open_150m"]) / n_az, 1)
    south_pts = [p for p in profile if 135 <= p["azimuth_deg"] <= 225]
    south_open_pct = round(100.0 * sum(1 for p in south_pts if p["is_open_150m"]) / max(1, len(south_pts)), 1)

    # Privacy score (0–100): penalizes close buildings (<= 40 m) and direct sightline hits
    priv_sc = 100.0
    priv_sc -= min(45.0, len(close_40m) * 10.0)
    priv_sc -= min(35.0, (building_hits_40m / n_az) * 140.0)
    if nearest_bldg_m is not None and nearest_bldg_m < 20.0:
        priv_sc -= (20.0 - nearest_bldg_m) * 1.2
    priv_sc = round(max(0.0, min(100.0, priv_sc)), 1)
    if priv_sc >= 80.0:
        priv_lbl = "Visoka zasebnost"
    elif priv_sc >= 55.0:
        priv_lbl = "Srednja zasebnost"
    else:
        priv_lbl = "Znižana zasebnost (blizu sosednjih stavb)"

    # Dominant unobstructed compass octants (Slovenian compass abbreviations)
    octants = [
        ("S", 337.5, 22.5),
        ("SV", 22.5, 67.5),
        ("V", 67.5, 112.5),
        ("JV", 112.5, 157.5),
        ("J", 157.5, 202.5),
        ("JZ", 202.5, 247.5),
        ("Z", 247.5, 292.5),
        ("SZ", 292.5, 337.5),
    ]
    oct_scores: list[tuple[str, float]] = []
    for name_o, lo, hi in octants:
        if lo > hi:
            pts_o = [p["unobstructed_dist_m"] for p in profile if p["azimuth_deg"] >= lo or p["azimuth_deg"] < hi]
        else:
            pts_o = [p["unobstructed_dist_m"] for p in profile if lo <= p["azimuth_deg"] < hi]
        oct_scores.append((name_o, float(np.mean(pts_o)) if pts_o else 0.0))
    open_octs = [o for o in sorted(oct_scores, key=lambda t: t[1], reverse=True) if o[1] >= 150.0]
    if open_octs:
        dominant_vista = " / ".join(o[0] for o in open_octs[:2])
    else:
        dominant_vista = "Omejen razgled (< 150 m)"

    note_parts = [f"Višina oči: {eye_height_m:.1f} m nad koto pritličja (doseg {max_dist_m:.0f} m, korak {step_deg}°)."]
    if any_default_h:
        note_parts.append(f"Za sosednje OSM stavbe brez podatka o višini je uporabljena privzeta višina {default_bldg_height_m:.1f} m.")
    elif not bldg_items:
        note_parts.append("V radiju 400 m ni evidentiranih OSM stavb (upoštevan je relief DMR).")

    return {
        "odprt_razgled_pct": open_pct,
        "juzni_razgled_pct": south_open_pct,
        "zasebnost_ocena": priv_sc,
        "zasebnost_opis_sl": priv_lbl,
        "dominant_vista_sl": dominant_vista,
        "close_buildings_40m": len(close_40m),
        "building_hits_40m": building_hits_40m,
        "nearest_bldg_dist_m": nearest_bldg_m,
        "azimuth_profile": profile,
        "max_dist_m": float(max_dist_m),
        "eye_height_m": float(eye_height_m),
        "default_bldg_height_used_m": float(default_bldg_height_m) if any_default_h else None,
        "notes_sl": " ".join(note_parts),
    }


def compute_solstice_sun_hours(
    house_poly_d96: Polygon,
    pad_z_m: float,
    spatial_bundle: dict[str, Any],
    *,
    house_height_m: float = 7.5,
    step_hours: float = 0.5,
) -> dict[str, Any]:
    """Compute half-hourly (06:00–20:00) direct sun availability for Winter (21. 12.) and Summer (21. 6.) solstices.

    Accounts for true astronomical sun elevation/azimuth at parcel latitude (~46° N), D96/TM DEM terrain
    horizon masking, and shadow projection from nearby existing OSM buildings.
    """
    mg = spatial_bundle["master_grid"]
    lat_deg = float(mg.get("center_lat", 46.05))
    elev_arr = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)

    hc = house_poly_d96.centroid
    center_arr = np.array([[float(hc.x), float(hc.y)]], dtype=np.float64)
    mid_z_arr = np.array([float(pad_z_m) + 0.5 * float(house_height_m)], dtype=np.float64)
    house_area = max(1.0, float(house_poly_d96.area))

    near_bldgs, _any_def = _extract_existing_buildings_d96(
        spatial_bundle,
        (float(hc.x), float(hc.y)),
        180.0,
        default_height_m=8.0,
        exclude_poly=house_poly_d96,
    )

    dt = max(0.25, min(1.0, float(step_hours)))
    hours = np.arange(6.0, 20.0 + 1e-6, dt, dtype=np.float64)

    def _run_season(season_key: str) -> tuple[float, float, list[dict[str, Any]]]:
        total_sun = 0.0
        max_possible = 0.0
        curve: list[dict[str, Any]] = []
        for hr in hours:
            hr_f = float(hr)
            h_int = int(math.floor(hr_f))
            m_int = int(round((hr_f - h_int) * 60.0))
            lbl = f"{h_int:02d}:{m_int:02d}"
            alt_d, az_d = compute_sun_position(season_key, hr_f, lat_deg)
            if alt_d <= 3.0:
                curve.append(
                    {
                        "hour": round(hr_f, 2),
                        "hour_label": lbl,
                        "sun_alt_deg": round(float(alt_d), 1),
                        "sun_az_deg": round(float(az_d), 1),
                        "unshaded_pct": 0.0,
                        "direct_sun": False,
                    }
                )
                continue

            max_possible += dt
            terr_f = float(_compute_terrain_horizon_factors(center_arr, mid_z_arr, alt_d, az_d, elev_arr, mg)[0])

            bldg_shadows: list[Polygon] = []
            for ep, eh, _ud in near_bldgs:
                sh = _project_shadow_polygon(ep, eh, alt_d, az_d, max_len_m=150.0)
                if sh is not None and not sh.is_empty and sh.intersects(house_poly_d96):
                    bldg_shadows.append(sh)
            if bldg_shadows:
                sh_u = unary_union(bldg_shadows)
                shaded_frac = min(1.0, float(house_poly_d96.intersection(sh_u).area) / house_area)
            else:
                shaded_frac = 0.0

            unshaded = max(0.0, min(1.0, terr_f * (1.0 - shaded_frac)))
            total_sun += unshaded * dt
            curve.append(
                {
                    "hour": round(hr_f, 2),
                    "hour_label": lbl,
                    "sun_alt_deg": round(float(alt_d), 1),
                    "sun_az_deg": round(float(az_d), 1),
                    "unshaded_pct": round(unshaded * 100.0, 1),
                    "direct_sun": unshaded >= 0.5,
                }
            )
        return round(total_sun, 2), round(max_possible, 2), curve

    w_hrs, w_max, w_curve = _run_season("winter")
    s_hrs, s_max, s_curve = _run_season("summer")

    winter_warn = (
        f"Opozorilo: na zimski solsticij (21. 12.) ima parcela le {w_hrs:.1f} h neposrednega sonca (< 2,0 h) — "
        "okoliški relief ali sosednji objekti povzročajo izrazito zimsko senčenje."
        if w_hrs < 2.0
        else ""
    )
    summer_note = (
        f"Poleti (21. 6.) parcela prejme {s_hrs:.1f} h sonca — priporočljiva so zunanja senčila na J/JZ fasadi za preprečevanje pregrevanja."
        if s_hrs >= 10.5
        else ""
    )

    return {
        "lat_deg": round(lat_deg, 3),
        "winter_sun_hours": w_hrs,
        "summer_sun_hours": s_hrs,
        "winter_max_possible_hours": w_max,
        "summer_max_possible_hours": s_max,
        "hourly_winter": w_curve,
        "hourly_summer": s_curve,
        "winter_shadow_warning_sl": winter_warn,
        "summer_overheating_note_sl": summer_note,
    }


def build_viewshed_polar_figure(viewshed_res: dict[str, Any], parcel_name: str = "") -> Any:
    """Build a compact Plotly polar rose chart showing open view vs. terrain/building occlusion by azimuth."""
    import plotly.graph_objects as go

    prof = viewshed_res.get("azimuth_profile") or []
    max_d = float(viewshed_res.get("max_dist_m", 400.0))

    fig = go.Figure()
    color_map = {
        "open": ("Odprt razgled", "#10B981"),
        "terrain": ("Zastor reliefa (DMR)", "#F59E0B"),
        "building": ("Zastor sosednjih stavb", "#EF4444"),
    }
    for btype, (lbl, col) in color_map.items():
        pts = [p for p in prof if p["blocker_type"] == btype]
        if not pts:
            continue
        fig.add_trace(
            go.Barpolar(
                r=[p["unobstructed_dist_m"] for p in pts],
                theta=[p["azimuth_deg"] for p in pts],
                name=lbl,
                marker_color=col,
                opacity=0.85,
                hovertemplate="Azimut %{theta}°<br>Vidljivost: %{r:.0f} m<br>" + lbl + "<extra></extra>",
            )
        )

    title_s = f"3D razgled in zastori — {parcel_name}" if parcel_name else "3D razgled in zastori"
    fig.update_layout(
        title=title_s,
        polar={
            "angularaxis": {
                "direction": "clockwise",
                "rotation": 90,
                "tickmode": "array",
                "tickvals": [0, 45, 90, 135, 180, 225, 270, 315],
                "ticktext": ["S", "SV", "V", "JV", "J", "JZ", "Z", "SZ"],
            },
            "radialaxis": {"range": [0, max_d], "ticksuffix": " m", "tickfont": {"size": 9}},
            "bgcolor": "#F8FAFC",
        },
        height=360,
        margin={"l": 24, "r": 24, "t": 48, "b": 48},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.22, "x": 0.0},
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_solstice_comparison_figure(solstice_res: dict[str, Any], parcel_name: str = "") -> Any:
    """Plot Winter (21. 12.) vs. Summer (21. 6.) solstice direct solar curves side by side in Plotly."""
    import plotly.graph_objects as go

    hw = solstice_res.get("hourly_winter") or []
    hs = solstice_res.get("hourly_summer") or []
    w_h = float(solstice_res.get("winter_sun_hours", 0.0))
    s_h = float(solstice_res.get("summer_sun_hours", 0.0))

    fig = go.Figure()
    if hs:
        fig.add_trace(
            go.Scatter(
                x=[p["hour_label"] for p in hs],
                y=[p["unshaded_pct"] for p in hs],
                mode="lines+markers",
                name=f"Poletni solsticij 21. 6. ({s_h:.1f} h)",
                line={"color": "#F59E0B", "width": 2.6},
                fill="tozeroy",
                fillcolor="rgba(245, 158, 11, 0.16)",
                hovertemplate="Ura %{x}<br>Poletje neosenčeno: %{y:.0f} %<extra></extra>",
            )
        )
    if hw:
        fig.add_trace(
            go.Scatter(
                x=[p["hour_label"] for p in hw],
                y=[p["unshaded_pct"] for p in hw],
                mode="lines+markers",
                name=f"Zimski solsticij 21. 12. ({w_h:.1f} h)",
                line={"color": "#2563EB", "width": 2.6},
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.22)",
                hovertemplate="Ura %{x}<br>Zima neosenčeno: %{y:.0f} %<extra></extra>",
            )
        )

    title_s = f"Zimski vs. poletni solsticij — {parcel_name}" if parcel_name else "Zimski vs. poletni solsticij"
    fig.update_layout(
        title=title_s,
        xaxis_title="Ura dneva",
        yaxis_title="Neposredna osončenost [%]",
        yaxis={"range": [0, 108]},
        height=360,
        margin={"l": 16, "r": 16, "t": 48, "b": 48},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.26, "x": 0.0},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
    )
    return fig


# ---------------------------------------------------------------------------
# 9. DEM-Based Least-Cost Driveway / Access Route (Dijkstra) & Break-Even
# ---------------------------------------------------------------------------
def _normalize_road_lines(raw_roads: Any, to_d96: Any) -> list[LineString]:
    """Safely extract valid D96/TM LineStrings from LineString, MultiLineString, GeometryCollection, dicts, or None."""
    if raw_roads is None:
        return []
    # Support GeoDataFrame / GeoSeries gracefully
    if hasattr(raw_roads, "geometry"):
        items = list(raw_roads.geometry)
    elif isinstance(raw_roads, (list, tuple)):
        items = list(raw_roads)
    else:
        items = [raw_roads]

    out: list[LineString] = []

    def _collect(g_obj: Any) -> None:
        if g_obj is None or not isinstance(g_obj, BaseGeometry) or g_obj.is_empty:
            return
        if not g_obj.is_valid:
            try:
                g_obj = shapely_make_valid(g_obj)
            except Exception:
                return
        if g_obj is None or g_obj.is_empty:
            return
        if g_obj.geom_type == "LineString":
            out.append(g_obj)
        elif g_obj.geom_type in ("MultiLineString", "GeometryCollection"):
            for sub in getattr(g_obj, "geoms", []):
                _collect(sub)

    for item in items:
        if item is None:
            continue
        g = item.get("geom_d96", item.get("geometry", item)) if isinstance(item, dict) else item
        if isinstance(g, dict):
            try:
                g = shape(g)
            except Exception:
                continue
        if not isinstance(g, BaseGeometry) or g.is_empty:
            continue
        try:
            b = g.bounds
            if len(b) == 4 and abs(b[0]) <= 180.0 and abs(b[1]) <= 90.0 and abs(b[2]) <= 180.0 and abs(b[3]) <= 90.0:
                g = shapely_transform(to_d96, g)
            _collect(g)
        except Exception:
            continue
    return out


def _find_nearest_osm_road_point_d96(
    target_pt: Point,
    spatial_bundle: dict[str, Any],
    max_search_m: float = 800.0,
) -> Point | None:
    """Find nearest point on an OSM road geometry in EPSG:3794; return None if OSM roads are unavailable."""
    from shapely.ops import nearest_points

    stats = spatial_bundle.get("stats") or {}
    osm_ok = (
        spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True)) is not False
        and stats.get("osm_roads", stats.get("roads_count", 1)) > 0
    )
    if not osm_ok:
        return None

    raw_roads = (spatial_bundle.get("vectors") or {}).get("roads") or []
    best_pt: Point | None = None
    best_d = float(max_search_m)

    if raw_roads:
        to_d96 = Transformer.from_crs(EPSG_WGS84, EPSG_D96TM, always_xy=True).transform
        clean_lines = _normalize_road_lines(raw_roads, to_d96)
        for line in clean_lines:
            try:
                d = float(target_pt.distance(line))
                if d < best_d:
                    best_d = d
                    best_pt = nearest_points(target_pt, line)[1]
            except Exception:
                continue
        return best_pt

    # Fallback ONLY if OSM is available & roads_carriageway_mask raster exists with road pixels
    rasters = spatial_bundle.get("rasters") or {}
    rmask = rasters.get("roads_carriageway_mask")
    if rmask is not None:
        arr = np.asarray(rmask.values, dtype=np.float32)
        ys_idx, xs_idx = np.where(arr > 0.5)
        if xs_idx.size > 0:
            mg = spatial_bundle["master_grid"]
            xs = np.asarray(mg["x_coords"], dtype=np.float64)[xs_idx]
            ys = np.asarray(mg["y_coords"], dtype=np.float64)[ys_idx]
            d2 = (xs - float(target_pt.x)) ** 2 + (ys - float(target_pt.y)) ** 2
            j = int(np.argmin(d2))
            if math.sqrt(float(d2[j])) <= max_search_m:
                return Point(float(xs[j]), float(ys[j]))
    return None


def compute_driveway_route(
    target_xy_d96: tuple[float, float],
    spatial_bundle: dict[str, Any],
    *,
    max_search_m: float = 800.0,
) -> dict[str, Any]:
    """Compute a least-cost / gentlest-slope driveway path on the D96/TM DEM from nearest OSM road to house entrance.

    Uses ``scipy.sparse.csgraph.dijkstra`` on an 8-connected local DEM sub-grid with strong steep-slope
    penalties so the route naturally winds around steep walls/embankments. Returns ``status='missing_data'``
    honestly when OSM road data is unavailable.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    tx, ty = float(target_xy_d96[0]), float(target_xy_d96[1])
    target_pt = Point(tx, ty)
    road_pt = _find_nearest_osm_road_point_d96(target_pt, spatial_bundle, max_search_m=max_search_m)

    if road_pt is None:
        return {
            "status": "missing_data",
            "route_coords_d96": [],
            "route_coords_wgs84": [],
            "route_geojson_wgs84": None,
            "route_length_m": None,
            "straight_line_m": None,
            "avg_slope_pct": None,
            "max_slope_pct": None,
            "profile_dist_m": [],
            "profile_elev_m": [],
            "profile_slope_pct": [],
            "slope_warning_level": "missing_data",
            "slope_warning_sl": "Ni podatka (OSM cestno omrežje ni dosegljivo ali ceste ni v radiju 800 m)",
        }

    rx, ry = float(road_pt.x), float(road_pt.y)
    straight_m = math.hypot(tx - rx, ty - ry)

    mg = spatial_bundle["master_grid"]
    elev_arr = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)
    interp, fb_z = _build_dem_interpolator(elev_arr, mg)

    # Very short driveway (< 8 m): direct segment
    if straight_m < 8.0:
        pts_d96 = [(rx, ry), (tx, ty)]
    else:
        pad_m = max(35.0, min(90.0, straight_m * 0.45))
        minx = min(rx, tx) - pad_m
        maxx = max(rx, tx) + pad_m
        miny = min(ry, ty) - pad_m
        maxy = max(ry, ty) + pad_m

        span_x = max(10.0, maxx - minx)
        span_y = max(10.0, maxy - miny)
        step = max(3.0, min(8.0, max(span_x, span_y) / 48.0))
        nx = max(5, min(64, int(math.ceil(span_x / step)) + 1))
        ny = max(5, min(64, int(math.ceil(span_y / step)) + 1))
        gx = np.linspace(minx, maxx, nx, dtype=np.float64)
        gy = np.linspace(miny, maxy, ny, dtype=np.float64)
        XX, YY = np.meshgrid(gx, gy)  # shape (ny, nx)
        ZZ = _sample_dem_points(interp, XX.ravel(), YY.ravel(), fb_z).reshape((ny, nx))

        # Build 8-connected sparse graph weighted by distance + steep slope penalty
        n_nodes = ny * nx
        row_list: list[np.ndarray] = []
        col_list: list[np.ndarray] = []
        w_list: list[np.ndarray] = []

        dx_step = float(gx[1] - gx[0])
        dy_step = float(gy[1] - gy[0])
        r_idx = np.arange(ny, dtype=np.int32)[:, None]
        c_idx = np.arange(nx, dtype=np.int32)[None, :]
        node_ids = r_idx * nx + c_idx

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            r0 = max(0, -dr)
            r1 = ny - max(0, dr)
            c0 = max(0, -dc)
            c1 = nx - max(0, dc)
            if r1 <= r0 or c1 <= c0:
                continue
            u = node_ids[r0:r1, c0:c1].ravel()
            v = node_ids[r0 + dr : r1 + dr, c0 + dc : c1 + dc].ravel()
            dist_e = math.hypot(dc * dx_step, dr * dy_step)
            dz = np.abs(ZZ[r0 + dr : r1 + dr, c0 + dc : c1 + dc] - ZZ[r0:r1, c0:c1]).ravel()
            slope_f = dz / max(1e-6, dist_e)
            # Strong non-linear penalty for steep grades (> 10% and > 15% walls)
            excess_10 = np.maximum(0.0, slope_f - 0.10)
            excess_15 = np.maximum(0.0, slope_f - 0.15)
            cost_e = dist_e * (1.0 + 22.0 * (slope_f ** 2) + 180.0 * (excess_10 ** 2) + 900.0 * (excess_15 ** 2))
            row_list.append(u)
            col_list.append(v)
            w_list.append(cost_e)

        graph = csr_matrix((np.concatenate(w_list), (np.concatenate(row_list), np.concatenate(col_list))), shape=(n_nodes, n_nodes))
        sr = int(np.argmin(np.abs(gy - ry)))
        sc = int(np.argmin(np.abs(gx - rx)))
        er = int(np.argmin(np.abs(gy - ty)))
        ec = int(np.argmin(np.abs(gx - tx)))
        start_id = sr * nx + sc
        end_id = er * nx + ec

        _dists, preds = dijkstra(graph, directed=True, indices=start_id, return_predecessors=True)
        path_ids: list[int] = []
        cur = end_id
        guard = 0
        while cur != -9999 and cur != start_id and guard <= n_nodes:
            path_ids.append(int(cur))
            cur = int(preds[cur])
            guard += 1
        if cur == start_id:
            path_ids.append(start_id)
            path_ids.reverse()
            raw_pts = [(float(gx[nid % nx]), float(gy[nid // nx])) for nid in path_ids]
            # Snap exact endpoints
            pts_d96 = [(rx, ry)] + raw_pts[1:-1] + [(tx, ty)]
        else:
            pts_d96 = [(rx, ry), (tx, ty)]

    # Compute exact cumulative distance, DEM elevation & segment slope [%]
    arr_x = np.array([p[0] for p in pts_d96], dtype=np.float64)
    arr_y = np.array([p[1] for p in pts_d96], dtype=np.float64)
    arr_z = _sample_dem_points(interp, arr_x, arr_y, fb_z)

    seg_dx = np.diff(arr_x)
    seg_dy = np.diff(arr_y)
    seg_dz = np.diff(arr_z)
    seg_len = np.hypot(seg_dx, seg_dy)
    valid_seg = seg_len > 0.25
    seg_slope_pct = np.where(valid_seg, (np.abs(seg_dz) / np.maximum(seg_len, 1e-6)) * 100.0, 0.0)

    cum_dist = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len_m = round(float(cum_dist[-1]), 1)
    avg_slope_pct = (
        round(float(np.sum(seg_slope_pct * seg_len) / max(1e-6, float(np.sum(seg_len)))), 1)
        if seg_len.size > 0
        else 0.0
    )
    max_slope_pct = round(float(np.max(seg_slope_pct)), 1) if seg_slope_pct.size > 0 else 0.0

    if max_slope_pct > 15.0:
        warn_lvl = "critical"
        warn_sl = f"Kritičen naklon dovoza ({max_slope_pct:.1f} % > 15 %) — otežen dostop, potrebna serpentina ali vkop!"
    elif max_slope_pct > 12.0:
        warn_lvl = "warning"
        warn_sl = f"Strm zimski dovoz ({max_slope_pct:.1f} % > 12 %) — priporočljivo ogrevanje/posipanje ali daljša trasa."
    else:
        warn_lvl = "ok"
        warn_sl = f"Ugoden naklon dovoza (maks. {max_slope_pct:.1f} % ≤ 12 %)."

    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    coords_wgs_latlon: list[list[float]] = []
    coords_wgs_lonlat: list[list[float]] = []
    for px, py in pts_d96:
        lon, lat = to_wgs(px, py)
        coords_wgs_latlon.append([round(float(lat), 6), round(float(lon), 6)])
        coords_wgs_lonlat.append([round(float(lon), 6), round(float(lat), 6)])

    prof_slopes = [0.0] + [round(float(v), 1) for v in seg_slope_pct]
    return {
        "status": "ok",
        "route_coords_d96": [[round(float(x), 2), round(float(y), 2)] for x, y in pts_d96],
        "route_coords_wgs84": coords_wgs_latlon,
        "route_geojson_wgs84": {"type": "LineString", "coordinates": coords_wgs_lonlat},
        "route_length_m": total_len_m,
        "straight_line_m": round(float(straight_m), 1),
        "avg_slope_pct": avg_slope_pct,
        "max_slope_pct": max_slope_pct,
        "profile_dist_m": [round(float(d), 1) for d in cum_dist],
        "profile_elev_m": [round(float(z), 2) for z in arr_z],
        "profile_slope_pct": prof_slopes,
        "slope_warning_level": warn_lvl,
        "slope_warning_sl": warn_sl,
    }


def build_driveway_profile_figure(driveway_res: dict[str, Any], parcel_name: str = "") -> Any:
    """Plot DEM elevation and gradient [%] profile along the least-cost driveway route in Plotly."""
    import plotly.graph_objects as go

    dists = driveway_res.get("profile_dist_m") or []
    elevs = driveway_res.get("profile_elev_m") or []
    slopes = driveway_res.get("profile_slope_pct") or []

    fig = go.Figure()
    if dists and elevs:
        fig.add_trace(
            go.Scatter(
                x=dists,
                y=elevs,
                mode="lines+markers",
                name="Nadmorska višina dovoza [m]",
                line={"color": "#0F766E", "width": 2.8},
                fill="tozeroy",
                fillcolor="rgba(15, 118, 110, 0.14)",
                customdata=slopes,
                hovertemplate="Razdalja: %{x:.1f} m<br>Višina: %{y:.2f} m<br>Naklon odseka: %{customdata:.1f} %<extra></extra>",
            )
        )
    max_s = driveway_res.get("max_slope_pct")
    len_m = driveway_res.get("route_length_m")
    sub_s = f" ({len_m:.0f} m · maks. naklon {max_s:.1f} %)" if (len_m is not None and max_s is not None) else ""
    fig.update_layout(
        title=f"Vzdolžni profil dovoza — {parcel_name}{sub_s}",
        xaxis_title="Razdalja od javne ceste [m]",
        yaxis_title="Nadmorska višina DMR [m]",
        height=300,
        margin={"l": 16, "r": 16, "t": 44, "b": 40},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
    )
    return fig


def compute_parcel_breakeven(
    comparison_result: dict[str, Any],
    *,
    parameter: str = "excavation",
    unit_assumptions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact cost break-even ('Točka preloma') across compared parcels as a function of earthworks or retaining wall unit cost.

    - ``parameter='excavation'``: varies earthworks unit cost ``x`` [€/m³] (5–120 €/m³) applied to ``cut_m3 + fill_m3``.
    - ``parameter='retaining_wall'``: varies retaining wall unit cost ``x`` [€/m²] (80–700 €/m²) applied to ``retaining_wall_m2``.
    """
    cfg = dict(DEFAULT_UNIT_COST_ASSUMPTIONS)
    if unit_assumptions:
        cfg.update(unit_assumptions)

    is_wall = parameter == "retaining_wall"
    x_min, x_max = (80.0, 700.0) if is_wall else (5.0, 120.0)
    cur_x = float(cfg["retaining_wall_eur_m2"] if is_wall else cfg["excavation_eur_m3"])
    unit_lbl = "€/m²" if is_wall else "€/m³"
    param_lbl_sl = "Cena podpornega zidu [€/m²]" if is_wall else "Cena izkopa / zemeljskih del [€/m³]"

    ordered = comparison_result.get("parcels_ordered_3d") or []
    x_grid = np.linspace(x_min, x_max, 48, dtype=np.float64)

    series: list[dict[str, Any]] = []
    for r in ordered:
        c3 = r["cost_3d"]
        b = c3["base"]
        if b["purchase_price_eur"] is None:
            continue
        p3 = r["placement_3d"]
        if is_wall:
            coeff = float(c3.get("retaining_wall_m2") or 0.0)
            var_base = float(b["retaining_wall_eur"] or 0.0)
        else:
            ew_m3 = float(p3["total_earthworks_m3"]) if (p3["fits"] and p3.get("total_earthworks_m3") is not None) else 0.0
            coeff = ew_m3
            var_base = float(b["earthworks_cut_fill_eur"] or 0.0)

        fixed_eur = float(b["total_cost_eur"] or b["purchase_price_eur"]) - var_base
        y_vals = [round(fixed_eur + coeff * float(x), 1) for x in x_grid]
        series.append(
            {
                "name": r["name"],
                "fixed_eur": round(fixed_eur, 2),
                "coeff": round(coeff, 2),
                "purchase_price_eur": float(b["purchase_price_eur"]),
                "y_vals": y_vals,
            }
        )

    if len(series) < 2:
        return {
            "status": "insufficient_data",
            "parameter": parameter,
            "param_label_sl": param_lbl_sl,
            "unit_label": unit_lbl,
            "current_x": cur_x,
            "x_grid": [round(float(x), 1) for x in x_grid],
            "series": series,
            "crossings": [],
            "summary_sl": "Za izračun točke preloma vnesite nakupno ceno vsaj za 2 primerjani parceli.",
        }

    # Exact analytical pairwise crossings x* = (fixed_a - fixed_b) / (coeff_b - coeff_a)
    crossings: list[dict[str, Any]] = []
    for i in range(len(series)):
        for j in range(i + 1, len(series)):
            sa, sb = series[i], series[j]
            dc = sb["coeff"] - sa["coeff"]
            if abs(dc) < 1e-6:
                continue
            x_star = (sa["fixed_eur"] - sb["fixed_eur"]) / dc
            if x_min <= x_star <= x_max:
                y_star = sa["fixed_eur"] + sa["coeff"] * x_star
                # Identify which parcel has lower coeff (flatter / becomes cheaper above x_star)
                flatter, steeper = (sa, sb) if sa["coeff"] < sb["coeff"] else (sb, sa)
                noun = "podpornega zidu" if is_wall else "izkopa / zemeljskih del"
                msg = (
                    f"Pri ceni {noun} nad **{x_star:.1f} {unit_lbl}** postane dražja ravnejša **{flatter['name']}** "
                    f"skupno cenejša od cenejše strmejše **{steeper['name']}** (presečišče pri {fmt_eur(y_star)})."
                )
                crossings.append(
                    {
                        "parcel_flatter": flatter["name"],
                        "parcel_steeper": steeper["name"],
                        "breakeven_x": round(float(x_star), 2),
                        "breakeven_cost_eur": round(float(y_star), 1),
                        "message_sl": msg,
                    }
                )

    crossings.sort(key=lambda c: c["breakeven_x"])
    if crossings:
        summary_sl = crossings[0]["message_sl"]
    else:
        # Check which parcel is cheapest across the entire range
        mid_idx = len(x_grid) // 2
        cheapest = min(series, key=lambda s: s["y_vals"][mid_idx])
        summary_sl = (
            f"V celotnem realističnem razponu ({x_min:.0f}–{x_max:.0f} {unit_lbl}) ostaja **{cheapest['name']}** "
            "skupno najcenejša izbira (liniji stroškov se v tem razponu ne sekata)."
        )

    return {
        "status": "ok",
        "parameter": parameter,
        "param_label_sl": param_lbl_sl,
        "unit_label": unit_lbl,
        "current_x": cur_x,
        "x_grid": [round(float(x), 1) for x in x_grid],
        "series": series,
        "crossings": crossings,
        "summary_sl": summary_sl,
    }


def build_breakeven_figure(breakeven_res: dict[str, Any]) -> Any:
    """Build an interactive Plotly break-even chart showing total parcel cost vs. earthworks or retaining wall unit price."""
    import plotly.graph_objects as go

    x_grid = breakeven_res.get("x_grid") or []
    series = breakeven_res.get("series") or []
    crossings = breakeven_res.get("crossings") or []
    unit_lbl = breakeven_res.get("unit_label", "€/m³")
    cur_x = breakeven_res.get("current_x")

    palette = ["#0F766E", "#2563EB", "#D97706", "#7C3AED", "#DC2626"]
    fig = go.Figure()
    for idx, s in enumerate(series):
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=s["y_vals"],
                mode="lines",
                name=s["name"],
                line={"color": palette[idx % len(palette)], "width": 2.8},
                hovertemplate=f"{s['name']}<br>%{{x:.1f}} {unit_lbl} → %{{y:,.0f}} €<extra></extra>",
            )
        )

    if cur_x is not None and x_grid and x_grid[0] <= float(cur_x) <= x_grid[-1]:
        fig.add_vline(
            x=float(cur_x),
            line_dash="dot",
            line_color="#64748B",
            annotation_text=f"Trenutna predpostavka ({cur_x:.0f} {unit_lbl})",
            annotation_position="top right",
            annotation_font_size=10,
        )

    for cr in crossings[:2]:
        bx = float(cr["breakeven_x"])
        by = float(cr["breakeven_cost_eur"])
        fig.add_vline(x=bx, line_dash="dash", line_color="#DC2626")
        fig.add_trace(
            go.Scatter(
                x=[bx],
                y=[by],
                mode="markers+text",
                name=f"Točka preloma ({bx:.1f} {unit_lbl})",
                marker={"color": "#DC2626", "size": 11, "symbol": "diamond"},
                text=[f"Prelom: {bx:.1f} {unit_lbl}"],
                textposition="top center",
                hovertemplate=f"Točka preloma<br>{bx:.1f} {unit_lbl}<br>{fmt_eur(by)}<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"Točka preloma — Skupni ocenjeni stroški glede na {breakeven_res.get('param_label_sl', '').lower()}",
        xaxis_title=breakeven_res.get("param_label_sl", "Enotna cena"),
        yaxis_title="Skupni ocenjeni stroški [€]",
        height=350,
        margin={"l": 16, "r": 16, "t": 48, "b": 48},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.26, "x": 0.0},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
    )
    return fig



