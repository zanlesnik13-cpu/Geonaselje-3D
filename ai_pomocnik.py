"""
ai_pomocnik.py — AI Pomočnik for GeoNaselje 3D (Gemini 4 Hydrogen + Free->Paid Failover).

Preserves the modern Gemini engine:
- Model priority chain: ``gemini-4-hydrogen`` -> ``gemini-3.8-flash`` -> ``gemini-3.6-flash``
- Dual API key automatic failover: ``GEMINI_API_KEY_FREE`` -> ``GEMINI_API_KEY_PAID``
- Safe ``st.secrets`` + ``os.environ`` resolution without crashing when ``secrets.toml`` is absent

Orchestrates GeoNaselje 3D spatial analyses in Slovenian D96/TM (``EPSG:3794``):
- ``route_geonaselje_message``: intent routing + place/layer/radius extraction (Gemini + local fallback)
- ``execute_geonaselje_plan``: runs ``prostorski_podatki.load_all_spatial_factors`` or reuses loaded data
- ``generate_geonaselje_reply``: writes structured, geodetically accurate Slovenian urban-planning reports
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from typing import Any, Callable

import requests

from kartografija import get_elaborat_municipality_slug
from mcda_primernost import (
    CRITERIA_KEYS,
    CRITERIA_META,
    DEFAULT_CONSTRAINTS,
    DEFAULT_WEIGHTS,
    MCDA_PRESETS,
    run_mcda_analysis,
    run_mcda_sensitivity_analysis,
)
from model_3d import (
    SEASON_SPECS,
    SettlementDesignParams,
    benchmark_top5_sites_in_3d,
    evaluate_settlement_concepts,
    export_settlement_to_cityjson,
    generate_settlement_concepts,
    run_topological_validation,
)
from opn_primerjava import render_geonaselje_print_map, run_opn_comparison
from parcelna_analiza import (
    DEFAULT_UNIT_COST_ASSUMPTIONS,
    INFORMATIVE_DISCLAIMER_SL,
    PARCEL_PRESET_SCENARIOS,
    HouseSpec,
    compare_parcels_2d_vs_3d,
    fmt_eur,
)
from prostorski_podatki import (
    MUNICIPALITY_PROFILES,
    SLOVENIA_PRESETS,
    SPATIAL_LAYER_SPECS,
    fetch_slovenian_municipality_boundary,
    geocode_slovenia_place,
    load_all_spatial_factors,
    match_municipality_profile,
    match_slovenia_preset,
)

# ---------------------------------------------------------------------------
# Gemini Model Priority Chain & Constants (Preserved 100%)
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_MODEL: str = "gemini-4-helium"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)
GEMINI_MODELS_LIST_URL: str = "https://generativelanguage.googleapis.com/v1beta/models"

GEMINI_MODEL_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-4-helium",
        "label_sl": "4 Helium (Privzeto)",
        "label_en": "4 Helium (Default)",
    },
    {
        "id": "gemini-4-hydrogen",
        "label_sl": "4 Hydrogen",
        "label_en": "4 Hydrogen",
    },
    {
        "id": "gemini-3.8-flash",
        "label_sl": "3.8 Flash",
        "label_en": "3.8 Flash",
    },
    {
        "id": "gemini-3.6-flash",
        "label_sl": "3.6 Flash",
        "label_en": "3.6 Flash",
    },
    {
        "id": "custom",
        "label_sl": "Po meri",
        "label_en": "Custom",
    },
)

# Per-API-key cached live model lists (keyed by sha256 prefix, ttl=3600s; never stores raw keys)
_LIVE_MODELS_CACHE: dict[str, tuple[float, list[str]]] = {}


def build_model_priority_chain(selected_model: str | None = None) -> list[str]:
    """Build ordered modern Gemini model fallback chain (never silently downgrades to 2.x)."""
    sel = resolve_gemini_model_id(selected_model)
    if sel == "gemini-4-helium":
        return ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
    if sel == "gemini-4-hydrogen":
        return ["gemini-4-hydrogen", "gemini-4-helium", "gemini-3.8-flash", "gemini-3.6-flash"]
    if sel == "gemini-3.8-flash":
        return ["gemini-3.8-flash", "gemini-4-helium", "gemini-4-hydrogen", "gemini-3.6-flash"]
    if sel == "gemini-3.6-flash":
        return ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-helium", "gemini-4-hydrogen"]
    chain = [sel]
    for fb in FALLBACK_GEMINI_MODELS:
        if fb not in chain:
            chain.append(fb)
    return chain


def resolve_gemini_model_id(choice: str | None, custom_id: str | None = None) -> str:
    """Resolve a preset selector value, live-discovered model ID, or custom model ID to a clean Gemini model name."""
    raw = str(choice or DEFAULT_GEMINI_MODEL).strip()
    if raw.lower() == "custom":
        raw = str(custom_id or "").strip()
    if raw.startswith("models/"):
        raw = raw[len("models/") :].strip()
    if not raw:
        return DEFAULT_GEMINI_MODEL
    return raw


def build_gemini_endpoint(model_id: str | None = None) -> str:
    """Build the Gemini REST API generateContent URL for any selected or custom model ID."""
    clean = resolve_gemini_model_id(model_id)
    return f"https://generativelanguage.googleapis.com/v1beta/models/{clean}:generateContent"


def list_available_gemini_models(api_key: str, timeout: int = 10) -> list[str]:
    """Query Google AI Studio REST API and return exact model IDs supporting ``generateContent``."""
    clean_key = str(api_key or "").strip()
    if not clean_key:
        raise ValueError("API key is empty.")

    resp = requests.get(
        GEMINI_MODELS_LIST_URL,
        params={"key": clean_key, "pageSize": 100},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw_models = payload.get("models") or []

    out: list[str] = []
    seen: set[str] = set()
    for entry in raw_models:
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        name = str(entry.get("name") or "").strip()
        if name.startswith("models/"):
            name = name[len("models/") :]
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def resolve_available_model_id(api_key: str, preferred_id: str) -> str:
    """Match ``preferred_id`` against cached live Gemini model IDs (exact or prefix match, ttl=3600s)."""
    clean_pref = resolve_gemini_model_id(preferred_id)
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return clean_pref
    try:
        key_hash = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16]
        now_ts = time.time()
        cached = _LIVE_MODELS_CACHE.get(key_hash)
        if cached and (now_ts - cached[0]) < 3600.0:
            live_models = cached[1]
        else:
            live_models = list_available_gemini_models(clean_key, timeout=6)
            _LIVE_MODELS_CACHE[key_hash] = (now_ts, live_models)
        if clean_pref in live_models:
            return clean_pref
        prefix_matches = [m for m in live_models if m.startswith(clean_pref + "-") or m.startswith(clean_pref)]
        if prefix_matches:
            prefix_matches.sort(key=len)
            return prefix_matches[0]
    except Exception:
        pass
    return clean_pref


def verify_gemini_api_connection(
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 10,
) -> dict[str, Any]:
    """Verify whether ``api_key`` is valid and whether ``model`` is reachable on that key."""
    clean_model = resolve_gemini_model_id(model)
    live_models = list_available_gemini_models(api_key, timeout=timeout)
    resolved_live = resolve_available_model_id(api_key, clean_model)
    model_found = (clean_model in live_models) or (resolved_live in live_models)
    fallback = next(
        (m for m in FALLBACK_GEMINI_MODELS if m in live_models),
        live_models[0] if live_models else DEFAULT_GEMINI_MODEL,
    )
    return {
        "ok": True,
        "model": resolved_live if model_found else clean_model,
        "model_found": model_found,
        "total_models": len(live_models),
        "fallback": fallback,
    }


GEMINI_ENDPOINT: str = build_gemini_endpoint(DEFAULT_GEMINI_MODEL)


# ---------------------------------------------------------------------------
# Dual API Key Discovery & Failover (Free -> Paid)
# ---------------------------------------------------------------------------
def _normalize_ascii(text: str) -> str:
    """Lowercase and strip diacritics for robust Slovenian/English keyword matching."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower().replace("–", "-").replace("—", "-").strip()


def get_gemini_api_keys(
    free_key: str | None = None,
    paid_key: str | None = None,
) -> dict[str, Any]:
    """Resolve dual Gemini API keys: Primary Free Tier key + Fallback Paid Tier key.

    Safe when ``.streamlit/secrets.toml`` is missing or outside Streamlit runtime.
    """
    st_mod = None
    try:
        import streamlit as _st

        st_mod = _st
    except Exception:
        st_mod = None

    def _from_session(k: str) -> str:
        if st_mod is None:
            return ""
        try:
            return str(st_mod.session_state.get(k) or "").strip()
        except Exception:
            return ""

    def _from_secrets(k: str) -> str:
        if st_mod is None:
            return ""
        try:
            if k in st_mod.secrets:
                return str(st_mod.secrets.get(k) or "").strip()
        except Exception:
            pass
        return ""

    resolved_free = ""
    free_src = "none"
    for val, src in (
        (str(free_key or "").strip(), "session"),
        (_from_session("gemini_api_key_free"), "session"),
        (_from_secrets("GEMINI_API_KEY_FREE"), "secrets"),
        (_from_secrets("GEMINI_API_KEY"), "secrets"),
        (str(os.environ.get("GEMINI_API_KEY_FREE") or "").strip(), "env"),
        (str(os.environ.get("GEMINI_API_KEY") or "").strip(), "env"),
    ):
        if val:
            resolved_free = val
            free_src = src
            break

    resolved_paid = ""
    paid_src = "none"
    for val, src in (
        (str(paid_key or "").strip(), "session"),
        (_from_session("gemini_api_key_paid"), "session"),
        (_from_secrets("GEMINI_API_KEY_PAID"), "secrets"),
        (str(os.environ.get("GEMINI_API_KEY_PAID") or "").strip(), "env"),
    ):
        if val:
            resolved_paid = val
            paid_src = src
            break

    if resolved_paid and resolved_paid == resolved_free:
        resolved_paid = ""
        paid_src = "none"

    return {
        "free_key": resolved_free or None,
        "free_source": free_src,
        "paid_key": resolved_paid or None,
        "paid_source": paid_src,
        "has_free": bool(resolved_free),
        "has_paid": bool(resolved_paid),
    }


def get_active_gemini_api_key(user_key: str | None = None) -> tuple[str | None, str]:
    """Resolve primary active Gemini API key (Free first, falling back to Paid if only Paid is set)."""
    keys = get_gemini_api_keys(free_key=user_key)
    if keys["free_key"]:
        return keys["free_key"], str(keys["free_source"])
    if keys["paid_key"]:
        return keys["paid_key"], str(keys["paid_source"])
    return None, "none"


def _extract_gemini_text(body: dict[str, Any]) -> str:
    """Safely join ALL non-thought text parts returned by Gemini 2.5 / 3.x / 4 REST API."""
    candidates = body.get("candidates") or []
    if not candidates:
        return ""
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    non_thought = [
        str(p.get("text", ""))
        for p in parts
        if isinstance(p, dict) and p.get("text") and not p.get("thought")
    ]
    joined = "".join(non_thought).strip()
    if joined:
        return joined
    fallback_all = [
        str(p.get("text", ""))
        for p in parts
        if isinstance(p, dict) and p.get("text")
    ]
    return "".join(fallback_all).strip()


def _call_gemini_with_failover(
    payload: dict[str, Any],
    *,
    free_api_key: str | None = None,
    paid_api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 30,
    request_fn: Callable[..., Any] | None = None,
    resolve_live_ids: bool = True,
) -> dict[str, Any]:
    """Centralized Gemini REST caller with Free-to-Paid API key failover and modern model priority chain.

    Execution order:
    1. Try preferred ``model`` on the **Free API key** first.
    2. If Free fails (429/quota/503/busy/404/timeout) and a **Paid API key** is configured,
       immediately retry the **SAME** preferred ``model`` on the Paid key BEFORE downgrading models.
    3. If preferred ``model`` fails on all configured keys, iterate through the ordered model priority
       chain (``gemini-4-hydrogen`` -> ``gemini-3.8-flash`` -> ``gemini-3.6-flash``), trying Free first
       and Paid second for each model.
    """
    keys = get_gemini_api_keys(free_key=free_api_key, paid_key=paid_api_key)
    free_k = keys["free_key"]
    paid_k = keys["paid_key"]
    key_tiers: list[tuple[str, str]] = []
    if free_k:
        key_tiers.append(("free", free_k))
    if paid_k:
        key_tiers.append(("paid", paid_k))
    if not key_tiers:
        raise RuntimeError("No Gemini API key configured (Free or Paid).")

    req_model = resolve_gemini_model_id(model)
    model_chain = build_model_priority_chain(req_model)
    post_fn = request_fn or requests.post

    last_err_summary = "unknown error"
    switched_to_paid_from_free = False

    for m_idx, cand_model in enumerate(model_chain):
        for tier_name, cur_key in key_tiers:
            actual_model = (
                resolve_available_model_id(cur_key, cand_model)
                if (resolve_live_ids and request_fn is None)
                else cand_model
            )
            try:
                resp = post_fn(
                    build_gemini_endpoint(actual_model),
                    params={"key": cur_key},
                    json=payload,
                    timeout=timeout,
                )
                resp.raise_for_status()
                body = resp.json()
                text = _extract_gemini_text(body)
                if not text:
                    raise ValueError("Empty text response from Gemini candidate.")
                cands_raw = body.get("candidates") or []
                finish_reason = str(cands_raw[0].get("finishReason") or "").strip().upper() if cands_raw else ""

                notes_sl: list[str] = []
                notes_en: list[str] = []
                if tier_name == "paid" and switched_to_paid_from_free:
                    notes_sl.append("Free API zaseden/kvota → uporabljen Paid API")
                    notes_en.append("Free API busy/quota → switched to Paid API")
                if m_idx > 0:
                    notes_sl.append(f"Model `{req_model}` ni bil dosegljiv → preklop na `{actual_model}`")
                    notes_en.append(f"Model `{req_model}` unavailable → switched to `{actual_model}`")

                return {
                    "text": text,
                    "finish_reason": finish_reason,
                    "used_model": actual_model,
                    "api_tier": tier_name,
                    "failover_note_sl": " · ".join(notes_sl),
                    "failover_note_en": " · ".join(notes_en),
                }
            except Exception as exc:
                status_c = getattr(getattr(exc, "response", None), "status_code", None)
                last_err_summary = f"HTTP {status_c}" if status_c else type(exc).__name__
                if tier_name == "free" and paid_k:
                    switched_to_paid_from_free = True
                continue

    raise RuntimeError(f"All Gemini models/keys failed for {req_model} ({last_err_summary}).")


def _call_gemini_rest_with_fallback(
    payload: dict[str, Any],
    *,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 30,
) -> tuple[str, str, str, str]:
    """Backward-compatible wrapper around ``_call_gemini_with_failover``."""
    res = _call_gemini_with_failover(
        payload,
        free_api_key=api_key,
        model=model,
        timeout=timeout,
    )
    return (
        str(res["text"]),
        str(res["used_model"]),
        str(res.get("failover_note_sl") or ""),
        str(res.get("failover_note_en") or ""),
    )


def format_model_tier_badge(used_model: str | None, api_tier: str | None) -> str:
    """Format a compact status badge like ``⚡ gemini-4-hydrogen · 🆓 Free API``."""
    m = str(used_model or "Lokalni analizator").strip()
    if api_tier == "free":
        return f"⚡ {m} · 🆓 Free API"
    if api_tier == "paid":
        return f"⚡ {m} · 💳 Paid API"
    return f"🧭 {m}"


# ---------------------------------------------------------------------------
# GeoNaselje 3D Intent Router (Gemini + Deterministic Local Fallback)
# ---------------------------------------------------------------------------
VALID_GEONASELJE_ACTIONS: tuple[str, ...] = (
    "load_spatial_factors",
    "run_mcda",
    "sensitivity_mcda",
    "compare_opn",
    "model_3d",
    "compare_cadastral_parcels",
    "rerank_parcels_3d",
    "compare_parcels",
    "check_house_fit",
    "optimize_house_orientation",
    "compare_slope_vs_flat",
    "topological_check",
    "benchmark_top5_3d",
    "export_cityjson",
    "generate_map",
    "ask_clarification",
    "chat_qa",
)

_GEONASELJE_ROUTER_PROMPT = """You are the intent router for **GeoNaselje 3D**, a Slovenian spatial-suitability and 3D residential neighborhood planning assistant operating in Slovenian D96/TM (EPSG:3794).

Analyze the user's message, conversation context, and currently loaded municipality (if any), and return ONLY a strict JSON object with these exact keys:
{
  "action": "load_spatial_factors" | "run_mcda" | "sensitivity_mcda" | "compare_opn" | "model_3d" | "compare_cadastral_parcels" | "rerank_parcels_3d" | "compare_parcels" | "check_house_fit" | "optimize_house_orientation" | "compare_slope_vs_flat" | "topological_check" | "benchmark_top5_3d" | "export_cityjson" | "generate_map" | "ask_clarification" | "chat_qa",
  "place_name": "<Slovenian municipality/town name if mentioned, else empty string>",
  "radius_m": <integer 1000..5000 or null if not specified>,
  "focus_layer": "elevation_m" | "slope_deg" | "aspect_deg" | "solar_index" | "ndvi" | "worldcover" | "dist_roads_m" | "dist_services_m" | "flood_hazard_score" | "landslide_hazard_score" | "rgb",
  "preset_name": "balanced" | "solar_safety" | "compact_city" | "forest_protection" | null,
  "weights_override": {"slope": number, "solar": number, "roads": number, "services": number, "utilities": number, "landcover": number, "hazards": number} or {},
  "constraints_override": {"exclude_forest": boolean, "max_slope_deg": number} or {},
  "language": "sl" | "en"
}

Routing rules:
- "load_spatial_factors": User asks to load, inspect, or analyze individual factors (terrain, elevation, slope, solar exposure, vegetation/land cover, roads/services accessibility, or flood/landslide constraints) without asking for combined suitability ranking.
- "run_mcda": User asks for multi-criteria suitability analysis, finding the best locations or a suitable parcel for building a family house/neighborhood in a municipality, adjusting weights, or excluding forests/slopes and recalculating suitability (MCDA / večkriterijska analiza / primernost / poišči primerno parcelo / najboljše lokacije / izključi gozdove).
- "rerank_parcels_3d": User asks to place the same house on candidate parcels and perform 3D re-ranking comparing 2D rank vs. 3D rank (3D prerazvrstitev / Rang 2D vs. Rang 3D / postavi enako hišo na parcelah).
- "compare_parcels": User asks to compare specific parcels (e.g. 2 or 3 parcels) and find which has the lowest total cost or highest overall score (primerjaj te tri parcele / primerjava parcel / najnižji skupni stroški).
- "check_house_fit": User asks whether a concrete house size (e.g. 12 × 10 m) can fit on a parcel (ali lahko na tej parceli postavim hišo 12 x 10 m).
- "optimize_house_orientation": User asks how to rotate/orient a house on a parcel for maximum solar exposure (kako moram obrniti hišo, da bo najbolje osončena).
- "compare_slope_vs_flat": User asks whether it is better/cheaper to buy a cheaper parcel on a slope vs. a more expensive flat parcel (cenejša parcela na pobočju ali dražja na ravnini).
- "sensitivity_mcda": User asks to run sensitivity analysis on MCDA weights or check rank stability (analiza občutljivosti / stabilnost ranga / OAT ±20%).
- "compare_opn": User asks to compare results against municipal zoning (OPN / namenska raba prostora / stavbna zemljišča).
- "model_3d": User asks to generate a 3D neighborhood layout, buildings, or 3D visualization (3D zasnova naselja / 3D model / postavitev stavb).
- "topological_check": User asks to run topological validation on the 3D settlement (topološka kontrola / prekrivanje stavb / odmiki / dostop do ceste).
- "benchmark_top5_3d": User asks to compare all Top-5 MCDA locations in 3D or test whether 2D #1 remains #1 after 3D placement (primerjaj vseh 5 lokacij v 3D / 2D vs 3D / dodana vrednost 3D).
- "export_cityjson": User asks to export the 3D settlement model to CityJSON v2.0 (.city.json / Ninja).
- "generate_map": User asks for a printable 300 DPI PNG/PDF report map.
- "ask_clarification": Genuinely vague request with no area loaded yet and no location named.
- "chat_qa": User asks a conceptual/methodological question OR asks a follow-up question about the ALREADY loaded municipality/results without requesting new data or recalculation.

Return ONLY valid JSON without markdown code fences or commentary.
"""


def _detect_focus_layer(norm_msg: str) -> str:
    if any(k in norm_msg for k in ("osoncen", "sonc", "solar", "ekspozic", "jug")):
        return "solar_index"
    if any(k in norm_msg for k in ("poplav", "vodotok", "reka", "flood", "drsv")):
        return "flood_hazard_score"
    if any(k in norm_msg for k in ("plaz", "geozs", "landslide")):
        return "landslide_hazard_score"
    if any(k in norm_msg for k in ("storite", "storitv", "sola", "vrtec", "trgovin", "zdravst", "avtobus", "service")):
        return "dist_services_m"
    if any(k in norm_msg for k in ("cest", "promet", "dostop", "road")):
        return "dist_roads_m"
    if any(k in norm_msg for k in ("naklon", "strm", "ravn", "slope")):
        return "slope_deg"
    if any(k in norm_msg for k in ("visin", "relief", "dmr", "lidar", "teren", "dem")):
        return "elevation_m"
    if any(k in norm_msg for k in ("ndvi", "vegetac", "zelen")):
        return "ndvi"
    if any(k in norm_msg for k in ("pokrovn", "gozd", "kmetij", "worldcover", "raba")):
        return "worldcover"
    if any(k in norm_msg for k in ("rgb", "satelit", "posnetek", "ortofoto")):
        return "rgb"
    return "solar_index"


def _extract_radius_m(norm_msg: str) -> int | None:
    m_km = re.search(r"(\d+(?:[.,]\d+)?)\s*km\b", norm_msg)
    if m_km:
        val = int(round(float(m_km.group(1).replace(",", ".")) * 1000.0))
        return max(1000, min(5000, val))
    m_m = re.search(r"(\d{3,4})\s*m\b", norm_msg)
    if m_m:
        val = int(m_m.group(1))
        if 1000 <= val <= 5000:
            return val
    return None


def _extract_mcda_overrides_local(norm_msg: str) -> tuple[str | None, dict[str, float], dict[str, Any]]:
    """Extract optional MCDA scenario preset, boosted criterion weights, and constraint overrides."""
    preset_name: str | None = None
    weights_override: dict[str, float] = {}
    constraints_override: dict[str, Any] = {}

    # Detect exclusion / constraint directives
    if any(
        k in norm_msg
        for k in (
            "izkljuci gozd",
            "izkljuciti gozd",
            "izkljucitvijo gozd",
            "izkljucitev gozd",
            "brez gozd",
            "ohrani gozd",
            "varstvo gozd",
            "preserve forest",
            "exclude forest",
        )
    ):
        constraints_override["exclude_forest"] = True
        preset_name = "forest_protection"
    elif any(k in norm_msg for k in ("vkljuci gozd", "dovoljuj gozd", "include forest")):
        constraints_override["exclude_forest"] = False

    m_slope = re.search(r"(?:naklon|slope)[^0-9]{0,18}(\d{1,2})\s*(?:°|stopinj|deg)?", norm_msg)
    if m_slope:
        slp_v = float(m_slope.group(1))
        if 5.0 <= slp_v <= 35.0:
            constraints_override["max_slope_deg"] = slp_v

    # Detect explicit scenario presets
    if any(k in norm_msg for k in ("kompaktn", "blizina storit", "mesto in storit")):
        preset_name = preset_name or "compact_city"
    elif any(k in norm_msg for k in ("soncna lega", "soncn", "varnost pred poplav")) and "poudarek" not in norm_msg:
        preset_name = preset_name or "solar_safety"
    elif any(k in norm_msg for k in ("uravnotez", "trajnostn")):
        preset_name = preset_name or "balanced"

    # Explicit percentage weight cues (e.g. "daj 35 % teže osončenosti")
    m_pct = re.search(r"\b(\d{1,2})\s*%", norm_msg)
    explicit_pct = float(m_pct.group(1)) if m_pct and 5 <= int(m_pct.group(1)) <= 70 else None

    # Detect weight emphasis cues ("večji poudarek na ...", "pomembna je ...", "prednost ...", "daj 35 % ...")
    has_emphasis = (explicit_pct is not None) or any(
        k in norm_msg
        for k in ("poudar", "pomembn", "utez", "teze", "prednost", "vecj", "fokus", "weight", "priorit", "focus", "more")
    )
    if has_emphasis:
        if any(k in norm_msg for k in ("osoncen", "sonc", "solar", "jug")):
            weights_override["solar"] = explicit_pct or 32.0
        if any(k in norm_msg for k in ("poplav", "plaz", "varnost", "nevarn", "hazard", "flood")):
            weights_override["hazards"] = explicit_pct or 30.0
        if any(k in norm_msg for k in ("storite", "storitv", "sola", "vrtec", "trgovin", "service")):
            weights_override["services"] = explicit_pct or 30.0
        if any(k in norm_msg for k in ("cest", "promet", "dostop", "road")):
            weights_override["roads"] = explicit_pct or 28.0
        if any(k in norm_msg for k in ("naklon", "ravn", "slope", "flat")):
            weights_override["slope"] = explicit_pct or 30.0
        if any(k in norm_msg for k in ("komunal", "pozidav", "infrastruktur", "utilit")):
            weights_override["utilities"] = explicit_pct or 25.0
        if any(k in norm_msg for k in ("gozd", "narav", "vegetac", "raba tal", "landcover")):
            weights_override["landcover"] = explicit_pct or 25.0

    return preset_name, weights_override, constraints_override


def _extract_place_from_message(message: str) -> dict[str, Any] | None:
    """Detect a Slovenian municipality or town mentioned in a natural-language prompt."""
    norm = _normalize_ascii(message)
    prof = match_municipality_profile(norm)
    if prof is not None:
        return {
            "name": prof["name"],
            "lat": float(prof["lat"]),
            "lon": float(prof["lon"]),
            "municipality_key": prof["key"],
            "default_radius_m": int(prof["default_radius_m"]),
        }

    preset = match_slovenia_preset(norm)
    if preset is not None:
        return {
            "name": preset["name"],
            "lat": float(preset["lat"]),
            "lon": float(preset["lon"]),
            "municipality_key": None,
            "default_radius_m": int(preset["default_radius_m"]),
        }

    m = re.search(
        r"\b(?:v\s+obcini|za\s+obcino|obcina|obcini|v|na|za|pri|in|for)\s+([A-ZČŠŽ][a-zčšžA-ZČŠŽ\-–]+(?:\s+(?:na|pri|ob|v|pod|nad)\s+[A-ZČŠŽ][a-zčšžA-ZČŠŽ\-–]+|\s+[A-ZČŠŽ][a-zčšžA-ZČŠŽ\-–]+)?)",
        str(message or ""),
    )
    if m:
        cand = m.group(1).strip(" .,?!;:")
        stop_words = {
            "Slovenija", "Sloveniji", "D96", "OPN", "MCDA", "DRSV", "GeoZS", "ARSO", "OSM", "Sentinel",
        }
        if cand and cand not in stop_words and len(cand) >= 3:
            geo = geocode_slovenia_place(cand)
            if geo is not None:
                return geo
    return None


def parse_cadastral_parcel_requirements(text: str) -> dict[str, Any]:
    """Extract structured cadastral parcel & house requirements from natural-language Slovenian/English prompts.

    Parses: ``min_area_m2``, ``max_area_m2``, ``house_width_m``, ``house_length_m``,
    ``floors``, ``setback_m``, ``min_garden_m2``, and ``max_slope_deg``.
    """
    raw = str(text or "")
    norm = _normalize_ascii(raw)
    out: dict[str, Any] = {
        "min_area_m2": None,
        "max_area_m2": None,
        "house_width_m": None,
        "house_length_m": None,
        "floors": None,
        "setback_m": None,
        "min_garden_m2": None,
        "max_slope_deg": None,
    }

    # 1. Parcel area range: "500–900 m²", "500-900 m2", "od 500 do 900 m²"
    m_range = re.search(
        r"(?:od\s+)?(\d{3,5})\s*(?:-|do)\s*(\d{3,5})\s*(?:m2|m²|kvadrat\w*)",
        norm,
    )
    if m_range:
        a1, a2 = float(m_range.group(1)), float(m_range.group(2))
        if 100.0 <= min(a1, a2) <= 50000.0 and 150.0 <= max(a1, a2) <= 100000.0:
            out["min_area_m2"] = min(a1, a2)
            out["max_area_m2"] = max(a1, a2)
    else:
        m_min_a = re.search(r"(?:parcel\w*[^0-9]{0,16})?(?:vsaj|min\.?|najmanj)\s*(\d{3,5})\s*(?:m2|m²)(?!\s*vrt)", norm)
        if m_min_a:
            v = float(m_min_a.group(1))
            if 100.0 <= v <= 50000.0:
                out["min_area_m2"] = v
        m_max_a = re.search(r"(?:parcel\w*[^0-9]{0,16})?(?:do|maks\.?|najvec)\s*(\d{3,5})\s*(?:m2|m²)(?!\s*vrt)", norm)
        if m_max_a:
            v = float(m_max_a.group(1))
            if 150.0 <= v <= 100000.0:
                out["max_area_m2"] = v

    # 2. House footprint: "12 × 10 m", "12x10 metrov", "12 krat 10"
    m_hdim = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(?:×|x|\*|krat)\s*(\d+(?:[.,]\d+)?)\s*(?:m\b|metr\w*)?",
        norm,
    )
    if m_hdim:
        try:
            w_v = float(m_hdim.group(1).replace(",", "."))
            l_v = float(m_hdim.group(2).replace(",", "."))
            if 4.0 <= w_v <= 35.0 and 4.0 <= l_v <= 35.0:
                out["house_width_m"] = w_v
                out["house_length_m"] = l_v
        except Exception:
            pass

    # 3. Floors: "2 etaži", "2 etazi", "P+1", "P+2", "3 etaže", "1 etaža"
    m_fl = re.search(r"\b([1-4])\s*etaz\w*\b", norm)
    if m_fl:
        out["floors"] = int(m_fl.group(1))
    elif "p+3" in norm:
        out["floors"] = 4
    elif "p+2" in norm:
        out["floors"] = 3
    elif "p+1" in norm:
        out["floors"] = 2
    elif re.search(r"\bpritlicn\w*\b", norm):
        out["floors"] = 1

    # 4. Setback: "odmik 4 m", "odmiki 4,5 m", "minimalni odmik od parcelnih mej 4 m"
    m_sb = re.search(r"odmik\w*[^0-9]{0,28}(\d+(?:[.,]\d+)?)\s*(?:m\b|metr\w*)", norm)
    if m_sb:
        try:
            sb = float(m_sb.group(1).replace(",", "."))
            if 1.0 <= sb <= 15.0:
                out["setback_m"] = sb
        except Exception:
            pass

    # 5. Garden / green area: "vsaj 150 m² vrta", "vrt 150 m²", "150 m2 vrta", "zelenih površin 200 m²"
    m_g1 = re.search(r"(\d{2,4})\s*(?:m2|m²)\s*(?:uporabn\w*\s+)?(?:vrt\w*|zelen\w*)", norm)
    m_g2 = re.search(r"(?:vrt\w*|zelen\w*\s+povrsin\w*)[^0-9]{0,16}(\d{2,4})\s*(?:m2|m²)", norm)
    m_g = m_g1 or m_g2
    if m_g:
        try:
            gv = float(m_g.group(1))
            if 20.0 <= gv <= 10000.0:
                out["min_garden_m2"] = gv
        except Exception:
            pass

    # 6. Optional max slope: "naklon do 15°"
    m_sl = re.search(r"naklon\w*[^0-9]{0,12}(\d{1,2})\s*(?:°|stopinj|deg)", norm)
    if m_sl:
        try:
            sv = float(m_sl.group(1))
            if 3.0 <= sv <= 35.0:
                out["max_slope_deg"] = sv
        except Exception:
            pass

    return out


def parse_min_candidate_area_ha(text: str) -> float | None:
    """Extract requested minimum candidate area in hectares supporting both comma ('0,2 ha') and dot ('0.2 ha')."""
    norm = _normalize_ascii(text)
    patterns = (
        r"(?:min(?:imaln\w*)?\.?\s+(?:povrsin\w*|velikost\w*)\s*(?:kandidat\w*(?:\s+obmocj\w*)?)?[^0-9]{0,12})(\d+(?:[.,]\d+)?)\s*ha\b",
        r"(?:kandidat\w*\s+obmocj\w*[^0-9]{0,18})(\d+(?:[.,]\d+)?)\s*ha\b",
        r"(?:vsaj|nad|>=|najmanj)\s*(\d+(?:[.,]\d+)?)\s*ha\b",
        r"(?:povrsin\w*|velikost\w*|sklop\w*)[^0-9]{0,16}(\d+(?:[.,]\d+)?)\s*ha\b",
    )
    for pat in patterns:
        m = re.search(pat, norm)
        if m:
            try:
                val = float(m.group(1).replace(",", "."))
                if 0.04 <= val <= 25.0:
                    return round(val, 2)
            except Exception:
                continue
    return None


def _route_geonaselje_local(
    message: str,
    active_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic Slovenian/English intent router used when no API key is set or Gemini fails."""
    norm = _normalize_ascii(message)
    focus_layer = _detect_focus_layer(norm)
    radius_m = _extract_radius_m(norm)
    preset_name, weights_override, constraints_override = _extract_mcda_overrides_local(norm)

    lang = "en" if (
        any(w in norm.split() for w in ("analyze", "suitability", "housing", "slope", "solar", "explain", "what"))
        and not any(w in norm for w in ("analizir", "primernost", "naselj", "obcin", "osoncen", "naklon", "kje", "kak", "izkljuci"))
    ) else "sl"

    detected_place = _extract_place_from_message(message)
    active_label = (
        str(active_bundle.get("master_grid", {}).get("municipality_label") or "")
        if isinstance(active_bundle, dict)
        else ""
    )
    same_place_loaded = bool(
        active_bundle
        and (
            detected_place is None
            or _normalize_ascii(detected_place["name"]) == _normalize_ascii(active_label)
        )
    )

    mcda_triggers = (
        "mcda",
        "veckriterij",
        "utez",
        "primernost",
        "novo stanovanjsko",
        "novo naselj",
        "najboljse lokacij",
        "najprimernejs",
        "kandidatn",
        "izkljuci gozd",
        "ponovno izracun",
        "suitability",
        "candidate site",
        "best location",
    )

    map_export_triggers = (
        "300 dpi",
        "300dpi",
        "karto za porocilo",
        "karta za porocilo",
        "pdf kart",
        "png kart",
        "izvozi kart",
        "natisni kart",
        "pripravi kart",
        "naredi kart",
        "export map",
        "print map",
    )

    cityjson_triggers = ("cityjson", "city.json", "city json", "ninja.cityjson", "izvozi 3d model", "izvozi city")
    topology_triggers = ("topolosk", "topologij", "prekrivanj", "topology", "validacij 3d", "kontrola odmikov")
    benchmark_triggers = (
        "vseh 5 lokacij",
        "top 5 lokacij",
        "top5 lokacij",
        "primerjaj vseh 5",
        "2d vs 3d",
        "2d vs. 3d",
        "dodano vrednost 3d",
        "dodana vrednost 3d",
        "se vedno najboljs",
        "še vedno najboljša",
        "benchmark",
    )
    sensitivity_triggers = (
        "obcutljivost",
        "stabilnost",
        "oat",
        "tornado",
        "sensitivity",
        "spremenimo utez",
    )

    # Extract concrete parcel & house requirements (area range, 12x10 m, floors, setback, garden)
    parsed_parcel_reqs = parse_cadastral_parcel_requirements(message)
    house_width_m = parsed_parcel_reqs.get("house_width_m")
    house_length_m = parsed_parcel_reqs.get("house_length_m")

    # Detect 8-criteria parcel preset scenario if requested
    parcel_preset = "uravnotezena_izbira"
    if any(k in norm for k in ("najnizj", "strosk", "cenejs", "budget", "cena")):
        parcel_preset = "najnizji_skupni_stroski"
    elif any(k in norm for k in ("druzina z otrok", "otrok", "vrtec", "sola")):
        parcel_preset = "druzina_z_otroki"
    elif any(k in norm for k in ("najvecj", "osoncen", "sonc", "obrnit")):
        parcel_preset = "najvecja_osoncenost"
    elif any(k in norm for k in ("narav", "mir", "gozd")):
        parcel_preset = "bivanje_v_naravi"
    elif any(k in norm for k in ("sredisc", "center", "centr", "mestn")):
        parcel_preset = "blizina_mestnega_sredisca"

    is_slope_vs_flat = (
        any(k in norm for k in ("pobocj", "breg", "strm"))
        and any(k in norm for k in ("ravnin", "ravn"))
        and any(k in norm for k in ("splaca", "cenejs", "drazj", "strosk", "boljs", "kupit"))
    )
    is_orient_solar = (
        any(k in norm for k in ("obrnit", "obrnjen", "orientac", "smer his", "kako obrn"))
        and any(k in norm for k in ("osoncen", "sonc", "his", "stavb", "objekt", "jug"))
    )
    is_rerank_parcels_3d = (
        any(
            k in norm
            for k in (
                "prerazvrst",
                "rang 2d",
                "rang 3d",
                "postavi enako his",
                "umesti enako his",
                "enako hiso",
                "3d prerazvrst",
            )
        )
        or (
            any(k in norm for k in ("2d vs", "2d in 3d", "2d proti 3d"))
            and any(k in norm for k in ("parcel", "his"))
        )
    )
    is_full_pipeline = bool(
        any(k in norm for k in ("celotno analizo", "celovito analizo", "celoten postopek", "vse korake", "od zacetka do konca"))
        or (
            is_rerank_parcels_3d
            and any(k in norm for k in ("opn", "namensk", "mcda", "primernost", "obcin"))
            and any(k in norm for k in ("katastrsk", "gurs", "kn ", "kn)", "parcel"))
        )
    )
    is_compare_cadastral = (
        not is_rerank_parcels_3d
        and (
            any(k in norm for k in ("katastrsk", "gurs", "kn parcel", "nalozene parcel", "nalozenih parcel", "zemljiskoknjiz"))
            or (
                any(k in norm for k in ("parcel", "zemljisc"))
                and (
                    parsed_parcel_reqs.get("min_area_m2") is not None
                    or parsed_parcel_reqs.get("max_area_m2") is not None
                    or parsed_parcel_reqs.get("min_garden_m2") is not None
                    or parsed_parcel_reqs.get("setback_m") is not None
                )
                and any(k in norm for k in ("primerj", "poisci", "najdi", "razvrst", "ocen", "analiz", "preveri"))
            )
        )
    )
    is_house_fit = (
        not is_compare_cadastral
        and not is_rerank_parcels_3d
        and (
            (house_width_m is not None and house_length_m is not None)
            or (
                any(k in norm for k in ("ali lahko", "ali gre", "ali pase", "postavim his", "umestim his"))
                and any(k in norm for k in ("parcel", "his"))
            )
        )
    )
    is_compare_parcels = (
        not is_compare_cadastral
        and not is_rerank_parcels_3d
        and any(k in norm for k in ("parcel", "zemljisc"))
        and any(k in norm for k in ("primerj", "tri ", "dve ", "katera ima", "katero parcel", "skupne strosk", "najnizje strosk"))
        and not any(k in norm for k in ("opn", "namensk"))
    )
    is_find_parcel_in_muni = (
        not is_rerank_parcels_3d
        and any(k in norm for k in ("poisci", "najdi", "primerno parcel", "primerna parcel", "kje kupit", "kje gradit"))
        and any(k in norm for k in ("parcel", "his", "gradnj", "obcin", "kraj"))
    )

    if any(k in norm for k in cityjson_triggers):
        action = "export_cityjson"
    elif any(k in norm for k in map_export_triggers):
        action = "generate_map"
    elif any(k in norm for k in topology_triggers):
        action = "topological_check"
    elif is_rerank_parcels_3d:
        action = "rerank_parcels_3d"
    elif any(k in norm for k in benchmark_triggers):
        action = "benchmark_top5_3d"
    elif any(k in norm for k in sensitivity_triggers):
        action = "sensitivity_mcda"
    elif is_slope_vs_flat:
        action = "compare_slope_vs_flat"
    elif is_orient_solar:
        action = "optimize_house_orientation"
    elif is_compare_cadastral:
        action = "compare_cadastral_parcels"
    elif is_house_fit:
        action = "check_house_fit"
    elif is_compare_parcels:
        action = "compare_parcels"
    elif is_find_parcel_in_muni:
        action = "run_mcda"
    elif any(k in norm for k in ("3d", "zasnov", "postavit", "postavi", "modeliraj", "volumen", "vizualizacij", "vrstne his", "vila blok", "enodruzinsk", "izkop")):
        action = "model_3d"
    elif (
        any(k in norm for k in ("opn", "namensk", "stavbn", "zoning", "skladnost", "neizkoriscen", "konflikt"))
        and not (
            any(k in norm for k in ("brez opn", "brez upostevanja opn", "z uradnim opn", "z upostevanjem uradnega opn", "nacin 1", "nacin 2"))
            and any(k in norm for k in ("mcda", "primernost", "analiz", "ponovi"))
            and "primerj" not in norm
        )
    ) or (
        "primerj" in norm and "lokacij" not in norm
    ):
        action = "compare_opn"
    elif any(k in norm for k in mcda_triggers) or bool(weights_override) or ("exclude_forest" in constraints_override):
        action = "run_mcda"
    elif any(
        k in norm
        for k in (
            "analizir",
            "nalozi",
            "preglej",
            "oceni",
            "prikazi",
            "pokazi",
            "teren",
            "osoncen",
            "naklon",
            "poplav",
            "plaz",
            "infrastruktur",
            "storite",
            "storitv",
            "cest",
            "omejitv",
            "dejavnik",
            "analyze",
            "inspect",
            "load",
        )
    ):
        is_question_about_loaded = (
            same_place_loaded
            and detected_place is None
            and any(k in norm for k in ("kaksn", "koliko", "zakaj", "pojasni", "razlozi", "kateri", "what", "how", "why"))
            and not any(k in norm for k in ("nalozi", "osvezi", "nov", "reload"))
        )
        action = "chat_qa" if is_question_about_loaded else "load_spatial_factors"
    elif detected_place is not None and not same_place_loaded:
        action = "load_spatial_factors"
    else:
        action = "chat_qa"

    # Vague request with NO active bundle and NO specified location -> ask_clarification!
    vague_triggers = ("naredi analiz", "izvedi analiz", "primerjaj lokacij", "poisci lokacij", "izvedi mcda", "kaksne so lokacij", "do analysis")
    if (
        active_bundle is None
        and detected_place is None
        and action not in ("compare_parcels", "check_house_fit", "optimize_house_orientation", "compare_slope_vs_flat")
        and (
            any(k in norm for k in vague_triggers)
            or (action in ("load_spatial_factors", "run_mcda", "compare_opn", "model_3d") and len(norm.split()) <= 4)
        )
    ):
        action = "ask_clarification"

    map_type = "opn" if any(k in norm for k in ("opn", "skladnost", "odstopanj")) else "mcda"

    include_mixed_cu = not any(k in norm for k in ("brez cu", "izkljuci cu", "brez centraln", "exclude cu"))
    m_thr = re.search(r"(?:prag|threshold)[^0-9]{0,12}(\d{2})", norm)
    suitability_threshold = float(m_thr.group(1)) if m_thr and 40 <= int(m_thr.group(1)) <= 90 else 65.0

    # Part 4 3D parameters
    m_cand = re.search(r"(?:kandidat|obmocj|lokacij)[^0-9]{0,8}#?([1-5])\b", norm)
    candidate_rank = int(m_cand.group(1)) if m_cand else 1

    m_units = re.search(
        r"\b(\d{1,3})\s*(?:stanovan\w*|enot\w*|units|vrstn\w*\s+his\w*|enodruzin\w*\s+his\w*|"
        r"prostostojec\w*\s+his\w*|individualn\w*\s+his\w*|druzinsk\w*\s+his\w*|enostanovanjsk\w*\s+his\w*|"
        r"his\w*|vila\s*blok\w*|vecstanovan\w*|blok\w*|"
        r"row[\s-]+house\w*|terraced\s+house\w*|detached\s+house\w*|single[\s-]+family\s+house\w*|house\w*)",
        norm,
    )
    target_units: int | None = int(m_units.group(1)) if m_units and 1 <= int(m_units.group(1)) <= 250 else None

    floors_override = "auto"
    if "p+3" in norm or "4 etaz" in norm:
        floors_override = "P+3"
    elif "p+2" in norm or "3 etaz" in norm:
        floors_override = "P+2"
    elif "p+1" in norm or "2 etaz" in norm:
        floors_override = "P+1"
    elif re.search(r"\b1 etaz\b", norm):
        floors_override = "P"

    lod_level: str | None = None
    if "lod 0" in norm or "lod0" in norm:
        lod_level = "LoD 0"
    elif "lod 1" in norm or "lod1" in norm:
        lod_level = "LoD 1"
    elif "lod 2" in norm or "lod2" in norm:
        lod_level = "LoD 2"

    building_typology: str | None = None
    if any(k in norm for k in ("vrstn", "row house", "row-house", "terraced", "zasnova b", "tip b", "tipologija b")):
        building_typology = "B"
    elif any(k in norm for k in ("vila blok", "vilablok", "vecstanovan", "apartment", "blok", "zasnova c", "tip c", "tipologija c")):
        building_typology = "C"
    elif any(k in norm for k in ("enodruzin", "druzinsk", "enostanovanjsk", "prostostojec", "individualn", "detached", "single-family", "zasnova a", "tip a", "tipologija a")):
        building_typology = "A"

    # Explicit single-house request ("1 hiša", "ena hiša", "eno enodružinsko hišo", "individualna hiša")
    _has_multi_settlement_cue = any(
        k in norm for k in ("naselj", "sosesk", "vrstn", "vila blok", "vecstanovan", "blok", "zasnova b", "zasnova c")
    )
    _is_explicit_single_house = (
        (target_units == 1 and building_typology in (None, "A"))
        or (
            target_units is None
            and not _has_multi_settlement_cue
            and (
                bool(
                    re.search(
                        r"\b(?:en[aoe]|samostojn\w*|enodruzin\w*|individualn\w*|enostanovanjsk\w*|druzinsk\w*|single|one)\s+"
                        r"(?:(?:enodruzin\w*|individualn\w*|enostanovanjsk\w*|druzinsk\w*|stanovanjsk\w*|prostostojec\w*)\s+)?his[aoe]\b",
                        norm,
                    )
                )
                or any(k in norm for k in ("1 hisa", "1 hiso", "1 enodruzinsk", "1 individualn", "ena hisa", "eno hiso", "single house", "one house"))
            )
        )
    )
    if _is_explicit_single_house:
        building_typology = "A"
        target_units = 1

    preferred_concept: str | None = building_typology
    if preferred_concept is None:
        if "zasnova c" in norm or ("vila blok" in norm and "zasnova a" not in norm and "vrstn" not in norm):
            preferred_concept = "C"
        elif "zasnova b" in norm or ("vrstn" in norm and "zasnova a" not in norm and "vila blok" not in norm):
            preferred_concept = "B"
        elif "zasnova a" in norm:
            preferred_concept = "A"

    season = "winter"
    if any(k in norm for k in ("polet", "junij", "summer")):
        season = "summer"
    elif any(k in norm for k in ("enakonoc", "pomlad", "jesen", "marec", "equinox")):
        season = "equinox"

    # Always prefer the true administrative municipality boundary polygon whenever a place is requested
    # without an explicit custom radius (never fall back to a rectangular square box unless boundary lookup fails).
    full_municipality = (
        radius_m is None
        and (
            detected_place is not None
            or any(k in norm for k in ("celotna obcin", "celotno obcin", "celotni obcin", "vsa obcin", "meja obcin", "obcina ", "obcino ", "obcini "))
        )
    )

    place_name = detected_place["name"] if detected_place else (active_label or "Šempeter–Vrtojba")
    return {
        "action": action,
        "place": detected_place,
        "place_name": place_name,
        "radius_m": radius_m,
        "full_municipality": bool(full_municipality),
        "map_type": map_type,
        "focus_layer": focus_layer,
        "preset_name": preset_name,
        "parcel_preset": parcel_preset,
        "parcel_requirements": parsed_parcel_reqs,
        "is_full_pipeline": is_full_pipeline,
        "min_area_ha": parse_min_candidate_area_ha(message),
        "house_width_m": house_width_m,
        "house_length_m": house_length_m,
        "weights_override": weights_override,
        "constraints_override": constraints_override,
        "suitability_threshold": suitability_threshold,
        "include_mixed_cu": include_mixed_cu,
        "candidate_rank": candidate_rank,
        "building_typology": building_typology,
        "preferred_concept": preferred_concept,
        "target_units": target_units,
        "floors_override": floors_override,
        "lod_level": lod_level,
        "season": season,
        "language": lang,
        "router_engine": "local",
        "used_model": "Lokalni usmerjevalnik",
        "api_tier": None,
        "failover_note": "",
    }


def route_geonaselje_message(
    message: str,
    *,
    history: list[dict[str, Any]] | None = None,
    active_bundle: dict[str, Any] | None = None,
    free_api_key: str | None = None,
    paid_api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    """Route a user prompt to a GeoNaselje 3D action using Gemini (with Free->Paid failover) or local fallback."""
    local_route = _route_geonaselje_local(message, active_bundle=active_bundle)
    keys = get_gemini_api_keys(free_key=free_api_key, paid_key=paid_api_key)
    if not (keys["has_free"] or keys["has_paid"]):
        return local_route

    active_summary = "None loaded yet."
    if isinstance(active_bundle, dict) and active_bundle.get("master_grid"):
        mg = active_bundle["master_grid"]
        active_summary = (
            f"Loaded municipality: {mg.get('municipality_label')} "
            f"(mode={mg.get('mode')}, radius={mg.get('radius_m')} m, resolution={mg.get('resolution_m')} m)."
        )

    recent_hist = ""
    if history:
        turns = [
            f"{m.get('role', 'user')}: {str(m.get('content') or '')[:220]}"
            for m in history[-4:]
        ]
        recent_hist = "\n".join(turns)

    user_ctx = (
        f"Active workspace state: {active_summary}\n"
        f"Recent conversation:\n{recent_hist or 'None'}\n\n"
        f"Latest user message: {message}"
    )

    payload = {
        "systemInstruction": {"parts": [{"text": _GEONASELJE_ROUTER_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_ctx}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 600,
            "responseMimeType": "application/json",
        },
    }

    try:
        res = _call_gemini_with_failover(
            payload,
            free_api_key=free_api_key,
            paid_api_key=paid_api_key,
            model=model,
            timeout=20,
        )
        raw_txt = res["text"].strip()
        raw_txt = re.sub(r"^```(?:json)?\s*", "", raw_txt)
        raw_txt = re.sub(r"\s*```$", "", raw_txt)
        parsed = json.loads(raw_txt)

        action = str(parsed.get("action") or local_route["action"]).strip()
        if action not in VALID_GEONASELJE_ACTIONS:
            action = local_route["action"]
        # Preserve deterministic parcel-specific actions when local regex strongly matched them
        if local_route["action"] in ("rerank_parcels_3d", "compare_cadastral_parcels", "compare_parcels", "check_house_fit", "optimize_house_orientation", "compare_slope_vs_flat"):
            action = local_route["action"]

        focus_layer = str(parsed.get("focus_layer") or local_route["focus_layer"]).strip()
        if focus_layer not in SPATIAL_LAYER_SPECS:
            focus_layer = local_route["focus_layer"]

        raw_place = str(parsed.get("place_name") or "").strip()
        resolved_place = local_route["place"]
        if raw_place:
            geo = geocode_slovenia_place(raw_place)
            if geo is not None:
                resolved_place = geo

        rad = parsed.get("radius_m")
        try:
            rad_int = max(1000, min(5000, int(rad))) if rad is not None else local_route["radius_m"]
        except Exception:
            rad_int = local_route["radius_m"]

        preset_raw = parsed.get("preset_name")
        preset_name = preset_raw if preset_raw in MCDA_PRESETS else local_route["preset_name"]

        w_over = dict(local_route["weights_override"])
        if isinstance(parsed.get("weights_override"), dict):
            for k, v in parsed["weights_override"].items():
                if k in CRITERIA_KEYS and v is not None:
                    try:
                        w_over[k] = max(0.0, float(v))
                    except Exception:
                        pass

        c_over = dict(local_route["constraints_override"])
        if isinstance(parsed.get("constraints_override"), dict):
            for k, v in parsed["constraints_override"].items():
                if k in DEFAULT_CONSTRAINTS and v is not None:
                    c_over[k] = v

        lang = "en" if str(parsed.get("language") or "sl").lower().startswith("en") else "sl"

        return {
            "action": action,
            "place": resolved_place,
            "place_name": resolved_place["name"] if resolved_place else local_route["place_name"],
            "radius_m": rad_int,
            "focus_layer": focus_layer,
            "preset_name": preset_name,
            "parcel_preset": local_route.get("parcel_preset", "uravnotezena_izbira"),
            "parcel_requirements": local_route.get("parcel_requirements") or {},
            "is_full_pipeline": bool(local_route.get("is_full_pipeline", False)),
            "min_area_ha": local_route.get("min_area_ha"),
            "house_width_m": local_route.get("house_width_m"),
            "house_length_m": local_route.get("house_length_m"),
            "weights_override": w_over,
            "constraints_override": c_over,
            "suitability_threshold": local_route["suitability_threshold"],
            "include_mixed_cu": local_route["include_mixed_cu"],
            "candidate_rank": local_route["candidate_rank"],
            "building_typology": local_route.get("building_typology"),
            "preferred_concept": local_route["preferred_concept"],
            "target_units": local_route.get("target_units"),
            "floors_override": local_route.get("floors_override", "auto"),
            "lod_level": local_route.get("lod_level"),
            "season": local_route["season"],
            "full_municipality": bool(
                rad_int is None and (resolved_place is not None or local_route.get("full_municipality", False))
            ),
            "map_type": local_route.get("map_type", "mcda"),
            "language": lang,
            "router_engine": "gemini",
            "used_model": res["used_model"],
            "api_tier": res["api_tier"],
            "failover_note": res.get("failover_note_sl") or "",
        }
    except Exception:
        return local_route


# ---------------------------------------------------------------------------
# GeoNaselje 3D Plan Executor (Spatial Factors + MCDA + OPN Orchestration)
# ---------------------------------------------------------------------------
def execute_geonaselje_plan(
    route: dict[str, Any],
    *,
    active_bundle: dict[str, Any] | None = None,
    active_mcda: dict[str, Any] | None = None,
    active_opn: dict[str, Any] | None = None,
    active_model_3d: dict[str, Any] | None = None,
    active_sensitivity: dict[str, Any] | None = None,
    active_benchmark: dict[str, Any] | None = None,
    active_design_params: SettlementDesignParams | dict[str, Any] | None = None,
    active_lod_level: str = "LoD 2",
    active_parcels: list[dict[str, Any]] | None = None,
    active_parcel_result: dict[str, Any] | None = None,
    active_unit_assumptions: dict[str, Any] | None = None,
    active_kp_gdf: Any = None,
    active_kp_source_label: str = "",
    active_kp_analysis: dict[str, Any] | None = None,
    opn_gdf: Any = None,
    uploaded_files: dict[str, tuple[str, bytes]] | None = None,
    default_radius_m: float = 2400.0,
    default_resolution_m: float | None = None,
    app_mode: str = "compliant",
    building_typology: str = "A",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Execute a routed GeoNaselje 3D action reusing cached spatial, MCDA, OPN, parcel, and 3D data whenever possible."""
    action = str(route.get("action") or "chat_qa")
    place = route.get("place")

    if action in ("chat_qa", "ask_clarification"):
        return {
            "bundle": active_bundle,
            "mcda_result": active_mcda,
            "opn_result": active_opn,
            "model_3d_result": active_model_3d,
            "sensitivity_result": active_sensitivity,
            "benchmark_result": active_benchmark,
            "topology_result": (active_model_3d or {}).get("topology_report") if isinstance(active_model_3d, dict) else None,
            "parcel_result": active_parcel_result,
            "cityjson_export": None,
            "map_export": None,
            "municipality_boundary": None,
            "cache_hits": ["prostorski podatki (D96/TM)"] if active_bundle is not None else [],
            "reused_cache": bool(active_bundle is not None),
            "loaded_new": False,
            "ran_mcda": False,
            "ran_sensitivity": False,
            "ran_opn": False,
            "ran_model_3d": False,
            "ran_topology": False,
            "ran_benchmark": False,
            "ran_parcel_compare": False,
            "action": action,
            "focus_layer": route.get("focus_layer", "solar_index"),
            "module_note": "",
        }

    # Fast-path for parcel-level actions: strictly reuse loaded bundle & active parcels (no unnecessary downloads!)
    if action in ("compare_parcels", "check_house_fit", "optimize_house_orientation", "compare_slope_vs_flat"):
        eff_typo_pa = str(route.get("building_typology") or building_typology or "A").strip().upper()
        if eff_typo_pa not in ("A", "B", "C"):
            eff_typo_pa = "A"

        # Resolve parcels list: prefer user's active parcels, fallback to top MCDA candidate sites if available
        pa_list: list[dict[str, Any]] = list(active_parcels or [])
        if not pa_list and active_bundle is not None and active_mcda and active_mcda.get("candidate_sites"):
            from pyproj import Transformer as _Tf
            from shapely.geometry import box as _sbox, shape as _sshape
            from shapely.ops import transform as _stran

            to_d96_p = _Tf.from_crs("EPSG:4326", "EPSG:3794", always_xy=True).transform
            for idx_c, cand in enumerate((active_mcda.get("candidate_sites") or [])[:3]):
                pw = cand.get("polygon_wgs84")
                if not pw:
                    continue
                try:
                    g_d = _stran(to_d96_p, _sshape(pw))
                    if not g_d.is_valid:
                        g_d = g_d.buffer(0)
                    if float(g_d.area) > 20000.0:
                        cx, cy = float(g_d.representative_point().x), float(g_d.representative_point().y)
                        sub = g_d.intersection(_sbox(cx - 22.0, cy - 18.0, cx + 22.0, cy + 18.0))
                        if not sub.is_empty and float(sub.area) >= 350.0:
                            g_d = sub
                    pa_list.append({"name": f"Parcela {chr(65 + idx_c)} (MCDA #{cand.get('rank', idx_c + 1)})", "polygon_d96": g_d})
                except Exception:
                    continue

        pa_payload: dict[str, Any] = {"action": action, "needs_clarification": False}
        ran_pa = False
        if active_bundle is None or not pa_list:
            pa_payload["needs_clarification"] = True
            if active_bundle is None:
                pa_payload["clarification_sl"] = (
                    "Za konkreten izračun na resničnem DMR in OPN najprej naložite občino (npr. *»Poišči mi primerno parcelo v občini Šempeter–Vrtojba«*) "
                    "in v **Zavihku 5 → Primerjava parcel** narišite ali uvozite eno ali več parcel."
                )
            else:
                pa_payload["clarification_sl"] = (
                    "V delovnem okolju trenutno ni izbranih parcel za primerjavo. Odprite **Zavihek 5 → 🏡 Primerjava parcel**, "
                    "narišite ali uvozite želene parcele (ter po želji vnesite nakupne cene), nato ponovite vprašanje."
                )
        else:
            preset_k = str(route.get("parcel_preset") or "uravnotezena_izbira")
            if preset_k not in PARCEL_PRESET_SCENARIOS:
                preset_k = "uravnotezena_izbira"
            if action == "compare_parcels":
                preset_k = "najnizji_skupni_stroski" if "strosk" in str(route.get("parcel_preset") or "") else preset_k

            hw = float(route.get("house_width_m") or 12.0)
            hl = float(route.get("house_length_m") or 10.0)
            hs = HouseSpec(width_m=hw, length_m=hl, floors=2, height_m=7.5, setback_m=4.0, season=str(route.get("season") or "winter"))
            eff_targets = pa_list[:1] if action in ("check_house_fit", "optimize_house_orientation") else pa_list

            cmp_res = compare_parcels_2d_vs_3d(
                eff_targets,
                active_bundle,
                weights=PARCEL_PRESET_SCENARIOS[preset_k]["weights"],
                preset_key=preset_k,
                house_spec=hs,
                unit_assumptions=active_unit_assumptions or DEFAULT_UNIT_COST_ASSUMPTIONS,
                app_mode=app_mode,
                building_typology=eff_typo_pa,
                opn_gdf=opn_gdf,
            )
            pa_payload["comparison"] = cmp_res
            pa_payload["house_spec"] = hs.to_dict()
            ran_pa = True

            if action == "optimize_house_orientation":
                # Also compute summer solar hours on the exact same parcel/house for full winter+summer guidance
                hs_sum = HouseSpec(width_m=hw, length_m=hl, floors=2, height_m=7.5, setback_m=4.0, season="summer")
                cmp_sum = compare_parcels_2d_vs_3d(
                    eff_targets,
                    active_bundle,
                    weights=PARCEL_PRESET_SCENARIOS["najvecja_osoncenost"]["weights"],
                    preset_key="najvecja_osoncenost",
                    house_spec=hs_sum,
                    unit_assumptions=active_unit_assumptions or DEFAULT_UNIT_COST_ASSUMPTIONS,
                    app_mode=app_mode,
                    building_typology=eff_typo_pa,
                    opn_gdf=opn_gdf,
                )
                pa_payload["comparison_summer"] = cmp_sum

        return {
            "bundle": active_bundle,
            "mcda_result": active_mcda,
            "permissibility_result": active_mcda.get("permissibility_result") if isinstance(active_mcda, dict) else None,
            "opn_result": active_opn,
            "model_3d_result": active_model_3d,
            "sensitivity_result": active_sensitivity,
            "benchmark_result": active_benchmark,
            "topology_result": (active_model_3d or {}).get("topology_report") if isinstance(active_model_3d, dict) else None,
            "parcel_result": pa_payload,
            "cityjson_export": None,
            "map_export": None,
            "municipality_boundary": None,
            "cache_hits": ["prostorski podatki (D96/TM)"] if active_bundle is not None else [],
            "reused_cache": bool(active_bundle is not None),
            "loaded_new": False,
            "ran_mcda": False,
            "ran_sensitivity": False,
            "ran_opn": False,
            "ran_model_3d": False,
            "ran_topology": False,
            "ran_benchmark": False,
            "ran_parcel_compare": ran_pa,
            "blocked_by_mode1": False,
            "app_mode": app_mode,
            "building_typology": eff_typo_pa,
            "target_units": route.get("target_units"),
            "action": action,
            "focus_layer": route.get("focus_layer", "solar_index"),
            "module_note": "",
        }

    def _same_municipality_match(place_dict: dict[str, Any], cur_bundle: dict[str, Any]) -> bool:
        mg_c = cur_bundle.get("master_grid") or {}
        p_key = str(place_dict.get("municipality_key") or "").strip().lower()
        c_key = str(mg_c.get("municipality_key") or "").strip().lower()
        if p_key and c_key and p_key == c_key:
            return True
        p_norm = _normalize_ascii(str(place_dict.get("name") or "")).replace("obcina ", "").replace("mestna obcina ", "").strip()
        c_norm = _normalize_ascii(str(mg_c.get("municipality_label") or "")).replace("obcina ", "").replace("mestna obcina ", "").strip()
        return bool(p_norm and c_norm and (p_norm == c_norm or p_norm in c_norm or c_norm in p_norm))

    # Reuse active_bundle strictly whenever the same municipality & boundary/radius are already loaded
    want_full_muni = bool(route.get("full_municipality")) or (place is not None and route.get("radius_m") is None)
    need_load = active_bundle is None
    if not need_load and place is not None:
        if not _same_municipality_match(place, active_bundle):
            need_load = True
    if not need_load and want_full_muni and not bool(active_bundle.get("master_grid", {}).get("is_full_municipality")):
        # Only upgrade to full municipality if a new place was explicitly requested (not on follow-ups!)
        if place is not None:
            need_load = True
    if not need_load and route.get("radius_m"):
        cur_rad = float(active_bundle.get("master_grid", {}).get("radius_m") or 0)
        if abs(cur_rad - float(route["radius_m"])) > 150.0:
            need_load = True

    bundle = active_bundle
    loaded_new = False
    loaded_muni_boundary: dict[str, Any] | None = None
    cache_hits: list[str] = []
    if need_load:
        if place is None:
            prof = MUNICIPALITY_PROFILES["sempeter_vrtojba"]
            place = {
                "name": prof["name"],
                "lat": float(prof["lat"]),
                "lon": float(prof["lon"]),
                "municipality_key": prof["key"],
                "default_radius_m": int(prof["default_radius_m"]),
            }
        aoi_poly_d96 = None
        aoi_poly_wgs = None
        eff_res = default_resolution_m
        eff_label = place["name"]
        eff_muni_key = place.get("municipality_key")
        eff_lat = float(place["lat"])
        eff_lon = float(place["lon"])
        # ALWAYS fetch true administrative municipality boundary polygon unless user asked for an explicit radius
        if route.get("radius_m") is None:
            if progress_cb is not None:
                try:
                    progress_cb(0.08, f"Pridobivam uradno upravno mejo občine {place['name']} (poligon D96/TM)...")
                except Exception:
                    pass
            muni_b = fetch_slovenian_municipality_boundary(place["name"])
            if muni_b is not None:
                loaded_muni_boundary = muni_b
                aoi_poly_d96 = muni_b["polygon_d96"]
                aoi_poly_wgs = muni_b["polygon_wgs84"]
                eff_res = muni_b["recommended_res_m"]
                eff_label = muni_b["name"]
                eff_muni_key = muni_b.get("municipality_key") or eff_muni_key
                if muni_b.get("centroid_wgs84"):
                    eff_lat = float(muni_b["centroid_wgs84"][0])
                    eff_lon = float(muni_b["centroid_wgs84"][1])
        rad = float(route.get("radius_m") or place.get("default_radius_m") or default_radius_m)
        bundle = load_all_spatial_factors(
            lat=eff_lat,
            lon=eff_lon,
            radius_m=rad,
            resolution_m=eff_res,
            municipality_key=eff_muni_key,
            place_label=eff_label,
            uploaded_files=uploaded_files,
            progress_cb=progress_cb,
            aoi_polygon_d96=aoi_poly_d96,
            aoi_polygon_wgs84=aoi_poly_wgs,
        )
        loaded_new = True
    else:
        cache_hits.append("prostorski podatki (D96/TM)")
        if progress_cb is not None:
            try:
                cur_lbl = (bundle.get("master_grid") or {}).get("municipality_label", "")
                progress_cb(0.45, f"⚡ Uporabljen predpomnilnik: prostorski sloji za {cur_lbl} so že naloženi.")
            except Exception:
                pass

    mcda_result = active_mcda if not loaded_new else None
    opn_result = active_opn if not loaded_new else None
    model_3d_result = active_model_3d if not loaded_new else None
    sensitivity_result = active_sensitivity if not loaded_new else None
    benchmark_result = active_benchmark if not loaded_new else None
    topology_result = (model_3d_result or {}).get("topology_report") if isinstance(model_3d_result, dict) else None
    cityjson_export: dict[str, Any] | None = None
    ran_mcda = False
    ran_sensitivity = False
    ran_opn = False
    ran_model_3d = False
    ran_topology = False
    ran_benchmark = False
    module_note = ""

    def _build_design_params() -> SettlementDesignParams:
        if isinstance(active_design_params, SettlementDesignParams):
            p = SettlementDesignParams(**active_design_params.to_dict())
        elif isinstance(active_design_params, dict):
            valid_f = set(SettlementDesignParams.__dataclass_fields__.keys())
            p = SettlementDesignParams(**{k: v for k, v in active_design_params.items() if k in valid_f})
        else:
            p = SettlementDesignParams(target_units=40, max_site_area_ha=2.5)
        if route.get("target_units") is not None:
            p.target_units = int(route["target_units"])
        if route.get("floors_override") and route["floors_override"] != "auto":
            p.floors_override = str(route["floors_override"])
        return p.sanitized()

    eff_typology = str(route.get("building_typology") or building_typology or "A").strip().upper()
    if eff_typology not in ("A", "B", "C"):
        eff_typology = "A"
    eff_lod = str(route.get("lod_level") or active_lod_level or "LoD 2")

    req_min_area_ha = float(route["min_area_ha"]) if route.get("min_area_ha") is not None else 1.0
    # Check whether active_mcda matches the requested mode, typology, min_area_ha, and has no new overrides
    has_mcda_overrides = bool(
        route.get("weights_override")
        or route.get("constraints_override")
        or (route.get("preset_name") and mcda_result is not None and route.get("preset_name") != mcda_result.get("preset_key"))
        or (
            route.get("min_area_ha") is not None
            and mcda_result is not None
            and abs(float(mcda_result.get("min_area_ha", 1.0)) - req_min_area_ha) > 0.01
        )
    )
    mcda_mode_matches = bool(
        isinstance(mcda_result, dict)
        and str(mcda_result.get("mode") or app_mode) == str(app_mode)
        and (
            route.get("building_typology") is None
            or str(mcda_result.get("building_typology") or eff_typology).upper() == eff_typology
        )
    )

    if action in {"run_mcda", "sensitivity_mcda", "compare_opn", "model_3d", "topological_check", "benchmark_top5_3d", "export_cityjson"} and bundle is not None:
        need_mcda = (mcda_result is None) or (not mcda_mode_matches) or (action == "run_mcda" and (loaded_new or has_mcda_overrides))
        if need_mcda:
            if progress_cb is not None:
                try:
                    progress_cb(0.84, f"Izvajam večkriterijsko analizo primernosti (MCDA, Tip {eff_typology}, min. {req_min_area_ha:.2g} ha)...")
                except Exception:
                    pass
            preset_key = route.get("preset_name") or "balanced"
            preset = MCDA_PRESETS.get(preset_key, MCDA_PRESETS["balanced"])
            weights = dict(preset["weights"])
            for k, v in (route.get("weights_override") or {}).items():
                if k in CRITERIA_KEYS:
                    weights[k] = float(v)

            constraints = dict(preset["constraints"])
            for k, v in (route.get("constraints_override") or {}).items():
                if k in DEFAULT_CONSTRAINTS:
                    constraints[k] = v

            mcda_result = run_mcda_analysis(
                bundle,
                weights=weights,
                constraints=constraints,
                min_area_ha=req_min_area_ha,
                min_score=70.0,
                top_n=5,
                preset_key=preset_key if not (route.get("weights_override") or route.get("constraints_override")) else "custom",
                mode=app_mode,
                building_typology=eff_typology,
                opn_gdf=opn_gdf,
            )
            ran_mcda = True
            # Invalidate downstream OPN/3D when MCDA was recomputed
            opn_result = None
            model_3d_result = None
        else:
            cache_hits.append("MCDA")
            if action == "run_mcda":
                ran_mcda = True  # Show cached MCDA card cleanly without re-running!
            if progress_cb is not None:
                try:
                    progress_cb(0.84, "⚡ Uporabljen predpomnilnik: obstoječi rezultati MCDA so ponovno uporabljeni.")
                except Exception:
                    pass

    if action == "sensitivity_mcda" and bundle is not None and mcda_result is not None:
        if sensitivity_result is None or ran_mcda:
            if progress_cb is not None:
                try:
                    progress_cb(0.92, "Izvajam analizo občutljivosti MCDA (OAT ±20 % + 4 scenariji)...")
                except Exception:
                    pass
            base_w = mcda_result.get("weights_pct") or DEFAULT_WEIGHTS
            base_c = mcda_result.get("constraints_used") or DEFAULT_CONSTRAINTS
            cands = mcda_result.get("candidate_sites") or []
            sensitivity_result = run_mcda_sensitivity_analysis(
                bundle,
                base_weights=base_w,
                constraints=base_c,
                base_candidates=cands,
                perturbation_pct=20.0,
            )
        else:
            cache_hits.append("občutljivost MCDA")
        ran_sensitivity = True

    elif action == "compare_opn" and bundle is not None and mcda_result is not None:
        req_thr = float(route.get("suitability_threshold", 65.0))
        req_cu = bool(route.get("include_mixed_cu", True))
        opn_matches = bool(
            isinstance(opn_result, dict)
            and not ran_mcda
            and str(opn_result.get("mode") or app_mode) == str(app_mode)
            and abs(float(opn_result.get("suitability_threshold", 65.0)) - req_thr) < 0.5
        )
        if not opn_matches:
            if progress_cb is not None:
                try:
                    progress_cb(0.95, "Izvajam primerjavo skladnosti in odstopanj z občinskim prostorskim načrtom (OPN)...")
                except Exception:
                    pass
            opn_result = run_opn_comparison(
                bundle,
                mcda_result,
                opn_gdf=opn_gdf,
                suitability_threshold=req_thr,
                include_mixed_cu=req_cu,
                mode=app_mode,
            )
        else:
            cache_hits.append("primerjava OPN")
            if progress_cb is not None:
                try:
                    progress_cb(0.95, "⚡ Uporabljen predpomnilnik: obstoječa primerjava z OPN je ponovno uporabljena.")
                except Exception:
                    pass
        ran_opn = True

    blocked_by_mode1 = False
    if action in {"model_3d", "topological_check", "export_cityjson"} and bundle is not None and mcda_result is not None:
        d_params = _build_design_params()
        d_params.app_mode = "evaluate_opn" if app_mode == "evaluate_opn" else "compliant"
        d_params.enforce_pip_limits = d_params.app_mode == "compliant"
        cands_chk = mcda_result.get("candidate_sites") or []
        perm_res = mcda_result.get("permissibility_result") or {}
        if d_params.app_mode == "compliant" and (not cands_chk or not perm_res.get("has_official_opn", True)):
            blocked_by_mode1 = True
            model_3d_result = None
            if not perm_res.get("has_official_opn", True):
                module_note = (
                    "Generiranje 3D zasnove naselja v Načinu 1 (Načrtovanje v skladu s prostorskimi akti) je blokirano: "
                    "uradni občinski OPN ni naložen (celotno območje je označeno kot SIVA — manjkajoči podatki). "
                    "Informativni proxy OPN se v Načinu 1 NE uporablja kot pravna presoja. Naložite uradni OPN ali "
                    "preklopite v Način 2 (Vrednotenje smiselnosti OPN) za raziskovalni scenarij."
                )
            else:
                module_note = mcda_result.get("no_candidate_message") or (
                    "Na izbranem območju glede na preverjene prostorske pogoje in zahteve "
                    "ni bilo mogoče določiti ustrezne lokacije za načrtovano stanovanjsko naselje."
                )
        else:
            req_rank = max(1, int(route.get("candidate_rank", 1)))
            req_season = str(route.get("season") or "winter")
            m3d_matches = False
            if (
                isinstance(model_3d_result, dict)
                and ("gen" in model_3d_result)
                and ("eval" in model_3d_result)
                and not ran_mcda
            ):
                prev_site = model_3d_result.get("site_info") or {}
                prev_dp = model_3d_result.get("design_params") or {}
                prev_rank = int(prev_site.get("rank", 1)) if isinstance(prev_site, dict) else 1
                prev_mode = str(prev_dp.get("app_mode") or (model_3d_result.get("gen") or {}).get("app_mode") or d_params.app_mode)
                prev_units = int(prev_dp.get("target_units", d_params.target_units))
                prev_floors = str(prev_dp.get("floors_override", d_params.floors_override))
                prev_season = str((model_3d_result.get("eval") or {}).get("season") or req_season)
                m3d_matches = (
                    prev_rank == req_rank
                    and prev_mode == d_params.app_mode
                    and prev_units == int(d_params.target_units)
                    and prev_floors == str(d_params.floors_override)
                    and prev_season == req_season
                )
            need_gen = (not m3d_matches) or (model_3d_result is None) or (not isinstance(model_3d_result, dict)) or ("gen" not in model_3d_result)
            if need_gen:
                if progress_cb is not None:
                    try:
                        progress_cb(0.92, "Generiram 3D zasnove naselja (LoD 0–2, urna osončenost, izkopi/nasipi)...")
                    except Exception:
                        pass
                cands = cands_chk
                site_info = cands[min(req_rank - 1, len(cands) - 1)] if cands else None
                site_pip = None
                if d_params.app_mode == "compliant" and site_info is not None and site_info.get("polygon_d96") is not None:
                    try:
                        from opn_primerjava import resolve_site_pip_rule
                        site_pip = resolve_site_pip_rule(site_info["polygon_d96"], bundle, opn_gdf=opn_gdf)
                    except Exception:
                        site_pip = None
                d_params.pip_rule = site_pip
                gen_b = generate_settlement_concepts(
                    site_info,
                    bundle,
                    params=d_params,
                    mcda_result=mcda_result,
                    app_mode=d_params.app_mode,
                    pip_rule=site_pip,
                )
                eval_b = evaluate_settlement_concepts(gen_b, bundle, season=req_season, hour=12.0)
                if int(d_params.target_units) == 1:
                    pref_c = "A"
                else:
                    pref_c = route.get("preferred_concept") or eval_b["recommended_key"]
                if d_params.app_mode == "compliant" and (
                    not gen_b["concepts"][pref_c].get("is_permissible", True)
                    or len(gen_b["concepts"][pref_c].get("proposed_buildings") or []) == 0
                ):
                    perm_cs = [
                        ck for ck in (gen_b.get("permissible_concepts") or [])
                        if len(gen_b["concepts"][ck].get("proposed_buildings") or []) > 0
                    ]
                    if perm_cs and int(d_params.target_units) != 1 and not route.get("preferred_concept"):
                        pref_c = perm_cs[0]
                    else:
                        blocked_by_mode1 = True
                        model_3d_result = None
                        module_note = gen_b["concepts"][pref_c].get("inadmissible_reason_sl") or (
                            "Na izbranem območju nobena lokacija ne izpolnjuje pravnih in prostorskih pogojev "
                            "(OPN/PIP ter odmiki) za postavitev zahtevane tipologije stavbe."
                        )
                if not blocked_by_mode1:
                    topology_result = run_topological_validation(
                        gen_b["concepts"][pref_c],
                        site_info,
                        bundle,
                        d_params,
                        existing_buildings=gen_b.get("existing_buildings"),
                    )
                    model_3d_result = {
                        "gen": gen_b,
                        "eval": eval_b,
                        "active_concept": pref_c,
                        "site_info": site_info,
                        "lod_level": eff_lod,
                        "topology_report": topology_result,
                        "design_params": d_params.to_dict(),
                    }
                    ran_model_3d = True
                    ran_topology = True
            else:
                gen_b = model_3d_result["gen"]
                eval_b = model_3d_result["eval"]
                pref_c = "A" if int(d_params.target_units) == 1 else (
                    route.get("preferred_concept") or model_3d_result.get("active_concept") or eval_b["recommended_key"]
                )
                site_info = model_3d_result.get("site_info")
                eff_lod = str(route.get("lod_level") or model_3d_result.get("lod_level") or eff_lod)
                model_3d_result = dict(model_3d_result)
                model_3d_result["active_concept"] = pref_c
                model_3d_result["lod_level"] = eff_lod
                cache_hits.append("3D zasnova")
                if action == "model_3d":
                    ran_model_3d = True
                if progress_cb is not None:
                    try:
                        progress_cb(0.92, "⚡ Uporabljen predpomnilnik: obstoječa 3D zasnova naselja je ponovno uporabljena.")
                    except Exception:
                        pass

            if not blocked_by_mode1 and action == "topological_check":
                topology_result = run_topological_validation(
                    gen_b["concepts"][pref_c],
                    site_info,
                    bundle,
                    d_params,
                    existing_buildings=gen_b.get("existing_buildings"),
                )
                model_3d_result = dict(model_3d_result)
                model_3d_result["topology_report"] = topology_result
                model_3d_result["active_concept"] = pref_c
                ran_topology = True

            elif not blocked_by_mode1 and action == "export_cityjson":
                if topology_result is None:
                    topology_result = run_topological_validation(
                        gen_b["concepts"][pref_c],
                        site_info,
                        bundle,
                        d_params,
                        existing_buildings=gen_b.get("existing_buildings"),
                    )
                    model_3d_result = dict(model_3d_result)
                    model_3d_result["topology_report"] = topology_result
                    ran_topology = True
                _cj_d, cj_bytes, cj_val = export_settlement_to_cityjson(
                    gen_b["concepts"][pref_c],
                    site_info,
                    bundle,
                    lod_level=eff_lod,
                    include_roads=True,
                    include_green=True,
                    topology_report=topology_result,
                )
                slug = get_elaborat_municipality_slug(bundle)
                lod_slug = eff_lod.lower().replace(" ", "")
                cityjson_export = {
                    "cityjson_bytes": cj_bytes,
                    "validation": cj_val,
                    "filename": f"geonaselje_{slug}_{pref_c}_{lod_slug}.city.json",
                    "concept_key": pref_c,
                    "lod_level": eff_lod,
                }

    elif action == "benchmark_top5_3d" and bundle is not None and mcda_result is not None:
        cands = mcda_result.get("candidate_sites") or []
        if app_mode == "compliant" and not cands:
            blocked_by_mode1 = True
            benchmark_result = None
            module_note = mcda_result.get("no_candidate_message") or (
                "V Načinu 1 ni dopustnih (ZELENIH) kandidatnih lokacij za 3D primerjavo Top-5."
            )
        else:
            if progress_cb is not None:
                try:
                    progress_cb(0.94, "Primerjam enako 3D zasnovo naselja na vseh Top-5 MCDA lokacijah (2D vs. 3D)...")
                except Exception:
                    pass
            d_params = _build_design_params()
            d_params.app_mode = "evaluate_opn" if app_mode == "evaluate_opn" else "compliant"
            ckey = route.get("preferred_concept") or ((model_3d_result or {}).get("active_concept") if isinstance(model_3d_result, dict) else None) or "A"
            season = str(route.get("season") or "winter")
            benchmark_result = benchmark_top5_sites_in_3d(
                cands,
                bundle,
                concept_key=ckey,
                params=d_params,
                season=season,
                mcda_result=mcda_result,
                app_mode=d_params.app_mode,
                opn_gdf=opn_gdf,
            )
            ran_benchmark = True

    map_export: dict[str, Any] | None = None
    if action == "generate_map" and bundle is not None:
        if progress_cb is not None:
            try:
                progress_cb(0.95, "Pripravljam 300 DPI kartografski izpis (PNG + PDF) v D96/TM...")
            except Exception:
                pass
        if mcda_result is None:
            mcda_result = run_mcda_analysis(
                bundle,
                mode=app_mode,
                building_typology=eff_typology,
                opn_gdf=opn_gdf,
            )
            ran_mcda = True
        req_map_type = str(route.get("map_type") or "mcda")
        if req_map_type == "opn" and opn_result is None:
            opn_result = run_opn_comparison(bundle, mcda_result, opn_gdf=opn_gdf, mode=app_mode)
            ran_opn = True
        eff_map_type = "opn" if (req_map_type == "opn" and opn_result is not None) else "mcda"
        png_bytes = render_geonaselje_print_map(
            bundle,
            mcda_result=mcda_result,
            opn_result=opn_result,
            map_type=eff_map_type,
            app_mode=app_mode,
            fmt="png",
        )
        pdf_bytes = render_geonaselje_print_map(
            bundle,
            mcda_result=mcda_result,
            opn_result=opn_result,
            map_type=eff_map_type,
            app_mode=app_mode,
            fmt="pdf",
        )
        slug = get_elaborat_municipality_slug(bundle)
        map_export = {
            "png_bytes": png_bytes,
            "pdf_bytes": pdf_bytes,
            "map_type": eff_map_type,
            "slug": slug,
        }

    cadastral_result: dict[str, Any] | None = None
    ran_cadastral = False
    kp_gdf_out = active_kp_gdf
    kp_source_out = active_kp_source_label
    kp_analysis_out: dict[str, Any] | None = None
    kp_top5_3d_out: dict[str, Any] | None = None

    if action == "compare_cadastral_parcels" and bundle is not None:
        from kataster_parcele import (
            ParcelSearchRequirements,
            analyze_cadastral_parcels,
            build_final_top5_cadastral_report,
            fetch_gurs_cadastral_parcels,
            rerank_top_cadastral_parcels_3d,
        )

        # Ensure MCDA exists so we can focus GURS fetch on top candidate pockets if parcels aren't loaded yet
        if mcda_result is None:
            mcda_result = run_mcda_analysis(
                bundle,
                mode=app_mode,
                building_typology=eff_typology,
                opn_gdf=opn_gdf,
            )
            ran_mcda = True

        mg_kp = bundle["master_grid"]
        aoi_bb = tuple(float(v) for v in mg_kp["bbox_3794"])
        kp_gdf_cur = active_kp_gdf
        kp_src_cur = str(active_kp_source_label or "")
        kp_fetch_warning = ""
        auto_fetched_gurs = False

        # Verify if already-loaded parcels actually overlap the current municipality AOI
        has_valid_loaded = False
        if kp_gdf_cur is not None and getattr(kp_gdf_cur, "empty", True) is False:
            try:
                tb = kp_gdf_cur.total_bounds
                if len(tb) == 4 and (tb[2] >= aoi_bb[0] and tb[0] <= aoi_bb[2] and tb[3] >= aoi_bb[1] and tb[1] <= aoi_bb[3]):
                    has_valid_loaded = True
            except Exception:
                has_valid_loaded = True

        if not has_valid_loaded:
            # Automatically fetch real GURS KN vector parcels around Top candidate pocket(s) or AOI center
            cands_kp = (mcda_result or {}).get("candidate_sites") or []
            if cands_kp:
                e_mins = [float(c["bbox_d96"][0]) for c in cands_kp[:3] if c.get("bbox_d96")]
                n_mins = [float(c["bbox_d96"][1]) for c in cands_kp[:3] if c.get("bbox_d96")]
                e_maxs = [float(c["bbox_d96"][2]) for c in cands_kp[:3] if c.get("bbox_d96")]
                n_maxs = [float(c["bbox_d96"][3]) for c in cands_kp[:3] if c.get("bbox_d96")]
                if e_mins:
                    pad_m = 250.0
                    fetch_bb = (
                        max(aoi_bb[0], min(e_mins) - pad_m),
                        max(aoi_bb[1], min(n_mins) - pad_m),
                        min(aoi_bb[2], max(e_maxs) + pad_m),
                        min(aoi_bb[3], max(n_maxs) + pad_m),
                    )
                else:
                    ce_k, cn_k = float(mg_kp["center_e"]), float(mg_kp["center_n"])
                    fetch_bb = (ce_k - 500.0, cn_k - 500.0, ce_k + 500.0, cn_k + 500.0)
            else:
                ce_k, cn_k = float(mg_kp["center_e"]), float(mg_kp["center_n"])
                fetch_bb = (ce_k - 500.0, cn_k - 500.0, ce_k + 500.0, cn_k + 500.0)

            if progress_cb is not None:
                try:
                    progress_cb(0.88, "Samodejno pridobivam dejanske katastrske parcele (GURS KN) v D96/TM...")
                except Exception:
                    pass
            try:
                gurs_res = fetch_gurs_cadastral_parcels(fetch_bb, max_features=350, timeout_s=12.0)
            except Exception as gurs_exc:
                gurs_res = {
                    "status": "error",
                    "gdf": None,
                    "warning_sl": f"Napaka pri povezavi s strežnikom GURS KN ({type(gurs_exc).__name__}: {gurs_exc}).",
                }
            if gurs_res.get("status") == "ok" and gurs_res.get("gdf") is not None and not gurs_res["gdf"].empty:
                kp_gdf_cur = gurs_res["gdf"]
                kp_src_cur = str(gurs_res.get("source_label") or "GURS KN (samodejni prenos)")
                auto_fetched_gurs = True
            else:
                kp_gdf_cur = None
                kp_fetch_warning = str(
                    gurs_res.get("warning_sl")
                    or "Javni GURS KN vektorski servis ni vrnil parcel za izbrano območje."
                )
        else:
            cache_hits.append("katastrske parcele (GURS KN)")

        pr_dict = route.get("parcel_requirements") or {}
        req_obj = ParcelSearchRequirements(
            building_purpose="enostanovanjska_hisa",
            min_area_m2=float(pr_dict.get("min_area_m2") or 400.0),
            max_area_m2=float(pr_dict.get("max_area_m2") or 5000.0),
            min_usable_area_m2=float(pr_dict.get("min_area_m2") or 300.0) * 0.65,
            max_slope_deg=float(pr_dict.get("max_slope_deg") or 20.0),
            house_width_m=float(pr_dict.get("house_width_m") or 12.0),
            house_length_m=float(pr_dict.get("house_length_m") or 10.0),
            house_floors=int(pr_dict.get("floors") or 2),
            min_setback_m=float(pr_dict.get("setback_m") or 4.0),
            min_garden_m2=float(pr_dict.get("min_garden_m2") or 150.0),
        )

        if kp_gdf_cur is None or getattr(kp_gdf_cur, "empty", True):
            cadastral_result = {
                "fetch_failed": True,
                "warning_sl": kp_fetch_warning or "Katastrskih parcel ni bilo mogoče samodejno pridobiti iz GURS KN.",
                "requirements": pr_dict,
                "source_label": kp_src_cur,
            }
            ran_cadastral = True
        else:
            if progress_cb is not None:
                try:
                    progress_cb(0.92, f"Analiziram {len(kp_gdf_cur)} dejanskih katastrskih parcel (OPN, naklon, zazidljivost {req_obj.house_width_m:.0f}×{req_obj.house_length_m:.0f} m)...")
                except Exception:
                    pass
            eff_preset_kp = str(route.get("parcel_preset") or "uravnotezena_izbira")
            if eff_preset_kp not in PARCEL_PRESET_SCENARIOS:
                eff_preset_kp = "uravnotezena_izbira"
            kp_weights = PARCEL_PRESET_SCENARIOS[eff_preset_kp]["weights"]
            kp_analysis_out = analyze_cadastral_parcels(
                kp_gdf_cur,
                bundle,
                mcda_result=mcda_result,
                requirements=req_obj,
                weights=kp_weights,
                app_mode=app_mode,
                building_typology=eff_typology,
                opn_gdf=opn_gdf,
                check_buildability=True,
            )
            top5_pool = (kp_analysis_out.get("recommended_records") or kp_analysis_out.get("recommended_relaxed_records") or [])[:5]
            if top5_pool:
                if progress_cb is not None:
                    try:
                        progress_cb(0.96, f"Izvajam 3D prerazvrstitev Top {len(top5_pool)} katastrskih parcel (izkop/nasip, zimsko/poletno sonce)...")
                    except Exception:
                        pass
                try:
                    kp_top5_3d_out = rerank_top_cadastral_parcels_3d(
                        kp_analysis_out,
                        bundle,
                        top_n=5,
                        weights=kp_weights,
                        preset_key=eff_preset_kp,
                        unit_assumptions=active_unit_assumptions or DEFAULT_UNIT_COST_ASSUMPTIONS,
                        app_mode=app_mode,
                        building_typology=eff_typology,
                        opn_gdf=opn_gdf,
                    )
                except Exception:
                    kp_top5_3d_out = None
            final_report = build_final_top5_cadastral_report(kp_analysis_out, top5_3d_res=kp_top5_3d_out)
            kp_gdf_out = kp_gdf_cur
            kp_source_out = kp_src_cur
            cadastral_result = {
                "fetch_failed": False,
                "auto_fetched_gurs": auto_fetched_gurs,
                "n_loaded": int(len(kp_gdf_cur)),
                "source_label": kp_src_cur,
                "requirements": pr_dict,
                "analysis": kp_analysis_out,
                "top5_3d": kp_top5_3d_out,
                "final_report": final_report,
            }
            ran_cadastral = True

    elif action == "rerank_parcels_3d" and bundle is not None:
        from kataster_parcele import (
            ParcelSearchRequirements,
            analyze_cadastral_parcels,
            build_final_top5_cadastral_report,
            fetch_gurs_cadastral_parcels,
            rerank_top_cadastral_parcels_3d,
        )

        is_full_pipe = bool(route.get("is_full_pipeline"))
        if is_full_pipe or mcda_result is None:
            mcda_needs_run = (
                mcda_result is None
                or has_mcda_overrides
                or str(mcda_result.get("mode") or app_mode) != str(app_mode)
            )
            if mcda_needs_run:
                if progress_cb is not None:
                    try:
                        progress_cb(0.76, f"Izvajam MCDA + OPN analizo občine (Tip {eff_typology}, min. {req_min_area_ha:.2g} ha)...")
                    except Exception:
                        pass
                mcda_result = run_mcda_analysis(
                    bundle,
                    weights=route.get("weights_override") or None,
                    constraints=route.get("constraints_override") or None,
                    min_area_ha=req_min_area_ha,
                    mode=app_mode,
                    building_typology=eff_typology,
                    opn_gdf=opn_gdf,
                )
                ran_mcda = True
            else:
                cache_hits.append("MCDA analiza")

            if opn_result is None or ran_mcda or str(opn_result.get("mode") or app_mode) != str(app_mode):
                if progress_cb is not None:
                    try:
                        progress_cb(0.82, "Izvajam primerjavo skladnosti in odstopanj z občinskim prostorskim načrtom (OPN)...")
                    except Exception:
                        pass
                try:
                    opn_result = run_opn_comparison(
                        bundle,
                        mcda_result,
                        opn_gdf=opn_gdf,
                        suitability_threshold=float(route.get("suitability_threshold", 65.0)),
                        include_mixed_cu=bool(route.get("include_mixed_cu", True)),
                        mode=app_mode,
                    )
                    ran_opn = True
                except Exception:
                    pass
            else:
                cache_hits.append("primerjava OPN")

        pr_dict = route.get("parcel_requirements") or {}
        hs_w = float(pr_dict.get("house_width_m") or 12.0)
        hs_l = float(pr_dict.get("house_length_m") or 10.0)
        hs_fl = int(pr_dict.get("floors") or 2)
        hs_sb = float(pr_dict.get("setback_m") or 4.0)
        hs_spec = HouseSpec(width_m=hs_w, length_m=hs_l, floors=hs_fl, setback_m=hs_sb).sanitized()

        eff_preset_kp = str(route.get("parcel_preset") or "uravnotezena_izbira")
        if eff_preset_kp not in PARCEL_PRESET_SCENARIOS:
            eff_preset_kp = "uravnotezena_izbira"
        kp_weights = PARCEL_PRESET_SCENARIOS[eff_preset_kp]["weights"]

        kp_gdf_cur = active_kp_gdf
        kp_src_cur = str(active_kp_source_label or "")
        kp_fetch_warning = ""
        auto_fetched_gurs = False

        if (not is_full_pipe) and isinstance(active_kp_analysis, dict) and active_kp_analysis.get("records"):
            kp_analysis_out = active_kp_analysis
            cache_hits.append("analiza katastrskih parcel")
        else:
            mg_kp = bundle["master_grid"]
            aoi_bb = tuple(float(v) for v in mg_kp["bbox_3794"])
            has_valid_loaded = False
            if kp_gdf_cur is not None and getattr(kp_gdf_cur, "empty", True) is False:
                try:
                    tb = kp_gdf_cur.total_bounds
                    if len(tb) == 4 and (tb[2] >= aoi_bb[0] and tb[0] <= aoi_bb[2] and tb[3] >= aoi_bb[1] and tb[1] <= aoi_bb[3]):
                        has_valid_loaded = True
                except Exception:
                    has_valid_loaded = True

            if not has_valid_loaded and not (active_parcels and len(active_parcels) > 0):
                cands_kp = (mcda_result or {}).get("candidate_sites") or []
                if cands_kp and any(c.get("bbox_d96") for c in cands_kp[:3]):
                    e_mins = [float(c["bbox_d96"][0]) for c in cands_kp[:3] if c.get("bbox_d96")]
                    n_mins = [float(c["bbox_d96"][1]) for c in cands_kp[:3] if c.get("bbox_d96")]
                    e_maxs = [float(c["bbox_d96"][2]) for c in cands_kp[:3] if c.get("bbox_d96")]
                    n_maxs = [float(c["bbox_d96"][3]) for c in cands_kp[:3] if c.get("bbox_d96")]
                    pad_m = 250.0
                    fetch_bb = (
                        max(aoi_bb[0], min(e_mins) - pad_m),
                        max(aoi_bb[1], min(n_mins) - pad_m),
                        min(aoi_bb[2], max(e_maxs) + pad_m),
                        min(aoi_bb[3], max(n_maxs) + pad_m),
                    )
                else:
                    ce_k, cn_k = float(mg_kp["center_e"]), float(mg_kp["center_n"])
                    fetch_bb = (ce_k - 500.0, cn_k - 500.0, ce_k + 500.0, cn_k + 500.0)
                if progress_cb is not None:
                    try:
                        progress_cb(0.86, "Samodejno pridobivam dejanske katastrske parcele (GURS KN) v D96/TM...")
                    except Exception:
                        pass
                try:
                    gurs_res = fetch_gurs_cadastral_parcels(fetch_bb, max_features=350, timeout_s=12.0)
                except Exception as gurs_exc:
                    gurs_res = {
                        "status": "error",
                        "gdf": None,
                        "warning_sl": f"Napaka pri povezavi s strežnikom GURS KN ({type(gurs_exc).__name__}: {gurs_exc}).",
                    }
                if gurs_res.get("status") == "ok" and gurs_res.get("gdf") is not None and not gurs_res["gdf"].empty:
                    kp_gdf_cur = gurs_res["gdf"]
                    kp_src_cur = str(gurs_res.get("source_label") or "GURS KN (samodejni prenos)")
                    auto_fetched_gurs = True
                else:
                    kp_gdf_cur = None
                    kp_fetch_warning = str(gurs_res.get("warning_sl") or "Javni GURS KN servis ni vrnil parcel.")

            if kp_gdf_cur is not None and getattr(kp_gdf_cur, "empty", True) is False:
                req_obj = ParcelSearchRequirements(
                    building_purpose="enostanovanjska_hisa",
                    min_area_m2=float(pr_dict.get("min_area_m2") or 400.0),
                    max_area_m2=float(pr_dict.get("max_area_m2") or 5000.0),
                    min_usable_area_m2=float(pr_dict.get("min_area_m2") or 300.0) * 0.65,
                    max_slope_deg=float(pr_dict.get("max_slope_deg") or 20.0),
                    house_width_m=hs_w,
                    house_length_m=hs_l,
                    house_floors=hs_fl,
                    min_setback_m=hs_sb,
                    min_garden_m2=float(pr_dict.get("min_garden_m2") or 150.0),
                )
                kp_analysis_out = analyze_cadastral_parcels(
                    kp_gdf_cur,
                    bundle,
                    mcda_result=mcda_result,
                    requirements=req_obj,
                    weights=kp_weights,
                    app_mode=app_mode,
                    building_typology=eff_typology,
                    opn_gdf=opn_gdf,
                    check_buildability=True,
                )

        if kp_analysis_out is not None:
            if progress_cb is not None:
                try:
                    progress_cb(0.92, f"Izvajam 3D prerazvrstitev (Rang 2D vs. Rang 3D) za hišo {hs_w:.0f} × {hs_l:.0f} m...")
                except Exception:
                    pass
            try:
                kp_top5_3d_out = rerank_top_cadastral_parcels_3d(
                    kp_analysis_out,
                    bundle,
                    top_n=5,
                    weights=kp_weights,
                    preset_key=eff_preset_kp,
                    house_spec=hs_spec,
                    unit_assumptions=active_unit_assumptions or DEFAULT_UNIT_COST_ASSUMPTIONS,
                    app_mode=app_mode,
                    building_typology=eff_typology,
                    opn_gdf=opn_gdf,
                )
            except Exception as rr_exc:
                kp_top5_3d_out = {
                    "status": "error",
                    "message_sl": f"Napaka pri 3D prerazvrstitvi ({type(rr_exc).__name__}: {rr_exc}).",
                    "summary_2d_vs_3d_df": None,
                }
            final_report = build_final_top5_cadastral_report(kp_analysis_out, top5_3d_res=kp_top5_3d_out)
            kp_gdf_out = kp_gdf_cur
            kp_source_out = kp_src_cur
            cadastral_result = {
                "is_rerank_3d": True,
                "is_full_pipeline": is_full_pipe,
                "fetch_failed": False,
                "auto_fetched_gurs": auto_fetched_gurs,
                "n_loaded": int(len(kp_analysis_out.get("records") or [])),
                "source_label": kp_src_cur or "GURS KN (iz seje)",
                "requirements": {
                    **pr_dict,
                    "house_width_m": hs_w,
                    "house_length_m": hs_l,
                    "floors": hs_fl,
                    "setback_m": hs_sb,
                },
                "house_spec": {"width_m": hs_w, "length_m": hs_l, "floors": hs_fl, "setback_m": hs_sb},
                "analysis": kp_analysis_out,
                "top5_3d": kp_top5_3d_out,
                "final_report": final_report,
            }
            ran_cadastral = True
        elif active_parcels and len(active_parcels) > 0:
            # Fallback to manually selected/drawn parcels in Workspace 5
            comp_3d = compare_parcels_2d_vs_3d(
                active_parcels,
                bundle,
                house_spec=hs_spec,
                weights=kp_weights,
                preset_key=eff_preset_kp,
                unit_assumptions=active_unit_assumptions or DEFAULT_UNIT_COST_ASSUMPTIONS,
                app_mode=app_mode,
                building_typology=eff_typology,
                opn_gdf=opn_gdf,
            )
            active_parcel_result = {
                "comparison": comp_3d,
                "recommendation": generate_parcel_recommendation(comp_3d),
                "needs_clarification": False,
            }
            cadastral_result = {
                "is_rerank_3d": True,
                "from_manual_parcels": True,
                "fetch_failed": False,
                "n_loaded": len(active_parcels),
                "source_label": "Ročno izbrane parcele (Zavihek 5)",
                "house_spec": {"width_m": hs_w, "length_m": hs_l, "floors": hs_fl, "setback_m": hs_sb},
                "manual_comparison": comp_3d,
            }
            ran_parcel_compare = True
            ran_cadastral = True
        else:
            cadastral_result = {
                "is_rerank_3d": True,
                "fetch_failed": True,
                "warning_sl": kp_fetch_warning or "V seji ni naloženih parcel za 3D prerazvrstitev.",
                "house_spec": {"width_m": hs_w, "length_m": hs_l, "floors": hs_fl, "setback_m": hs_sb},
                "requirements": pr_dict,
                "source_label": kp_src_cur,
            }
            ran_cadastral = True

    return {
        "bundle": bundle,
        "mcda_result": mcda_result,
        "permissibility_result": mcda_result.get("permissibility_result") if isinstance(mcda_result, dict) else None,
        "opn_result": opn_result,
        "model_3d_result": model_3d_result,
        "sensitivity_result": sensitivity_result,
        "benchmark_result": benchmark_result,
        "topology_result": topology_result,
        "parcel_result": active_parcel_result,
        "cadastral_result": cadastral_result,
        "kp_loaded_gdf": kp_gdf_out,
        "kp_source_label": kp_source_out,
        "kp_analysis_res": kp_analysis_out,
        "kp_top5_3d_res": kp_top5_3d_out,
        "cityjson_export": cityjson_export,
        "map_export": map_export,
        "municipality_boundary": loaded_muni_boundary,
        "cache_hits": cache_hits,
        "reused_cache": bool(cache_hits),
        "loaded_new": loaded_new,
        "ran_mcda": ran_mcda,
        "ran_sensitivity": ran_sensitivity,
        "ran_opn": ran_opn,
        "ran_model_3d": ran_model_3d,
        "ran_topology": ran_topology,
        "ran_benchmark": ran_benchmark,
        "ran_parcel_compare": False,
        "ran_cadastral": ran_cadastral,
        "blocked_by_mode1": blocked_by_mode1,
        "app_mode": app_mode,
        "building_typology": eff_typology,
        "target_units": route.get("target_units"),
        "action": action,
        "focus_layer": route.get("focus_layer", "solar_index"),
        "module_note": module_note,
    }


# ---------------------------------------------------------------------------
# Narrative Report Generator (Gemini 4 Hydrogen + Crisp Local Fallback)
# ---------------------------------------------------------------------------
_GEONASELJE_NARRATIVE_PROMPT = """Si vrhunski slovenski geodet in urbanist v aplikaciji **GeoNaselje 3D** (deluje v uradnem koordinatnem sistemu D96/TM, EPSG:3794).

Pravila pisanja odgovora:
1. Piši jasno, strokovno, jedrnato in strukturirano v **slovenščini** (razen če uporabnik piše v angleščini).
2. **Oblikovanje naslovov:** Uporabljaj IZKLJUČNO `###` in `####` naslove — **NIKOLI** ne uporabljaj ogromnih `#` (H1) ali `##` (H2) naslovov, saj se odgovor prikazuje znotraj klepetalnega mehurčka.
3. **STROGO PREPOVEDANO** je navajanje surovih imen Python spremenljivk ali JSON ključev (npr. `solar_index`, `dist_services_m`, `suitability_score`, `opn_validated_pct`, `jaccard_iou_pct`, `exclude_forest`, `master_grid`). Vedno uporabljaj naravne slovenske geodetske in urbanistične izraze.
4. **Geografsko ozadje:** Vsako analizo začni z 2–3 jedrnatimi stavki o lokalnem geografskem kontekstu občine ali doline (relief, dolinsko dno vs. pobočja, poselitveni vzorec).
5. **Metodološka iskrenost (obvezna opozorila):**
   - Če gozd obsega več kot 45 % območja in gozdovi NISO bili izključeni, na to izrecno opozori in predlagaj ponovitev z ukazom *»Ponovi z izključitvijo gozdov«*.
   - Jasno navedi, ali DMR, poplavna nevarnost, plazljivost in OPN temeljijo na **uradnih slovenskih slojih** ali na **informativnih odprtih modelih** (Copernicus DEM + OSM/WorldCover).
   - Jasno navedi, ali analiza zajema **celotno upravno mejo občine** ali **radialni izsek (polmer X m)**.
6. **Brez podvajanja tabele kandidatov:** Uporabniški vmesnik neposredno pod karto že prikaže interaktivno tabelo vseh 5 kandidatnih območij — zato v besedilu **NE ponavljaj** velike Markdown tabele vseh 5 kandidatov! Namesto tega jedrnato ovrednoti **Top 3 izstopajoča območja** z njihovo lego (npr. **Območje #1 (1,4 km JV od centra)**), prednostmi, kompromisi (naklon vs. osončenost vs. storitve vs. gozd) in konkretnim urbanističnim priporočilom.
7. **Primerjava z OPN:** Jasno predstavi vir OPN (uradni vs. informativni proxy), ključne metrične kazalnike (ha, %, IoU), glavne vzroke konfliktov ter urbanistično interpretacijo odstopanj (K1 kmetijska zemljišča, lastništvo, Natura 2000, kulturna dediščina, strateške prioritete občine).
8. **Naslednji koraki:** Vsak analitični odgovor zaključi z **2–3 konkretnimi predlogi**, kaj lahko uporabnik naslednje vpraša v klepetu — v predlogih **VEDNO** uporabi ime **trenutno analizirane občine** (nikoli ne omenjaj druge občine, npr. Šempeter–Vrtojba, če analiziraš drugo občino!).
"""

_GEONASELJE_FOLLOWUP_PROMPT = """Si vrhunski slovenski geodet in urbanist v aplikaciji **GeoNaselje 3D** (D96/TM, EPSG:3794).
To je **NADALJEVALNO VPRAŠANJE** v istem pogovoru in za isto občino, kjer sta geografski kontekst in splošna metodološka opozorila ŽE bila prikazana!

STROGA PRAVILA ZA NADALJEVALNI ODGOVOR:
1. Odgovori **neposredno, jedrnato in konkretno IZKLJUČNO na novo vprašanje uporabnika** (npr. primerjava z OPN, 3D zasnova naselja, analiza občutljivosti ali podrobnost o izbrani lokaciji).
2. **STROGO NE PONAVLJAJ** uvodnega geografskega konteksta občine/doline, višinskega razpona, splošnega seznama virov podatkov ali dolgih splošnih metodoloških opozoril, ki so že bila povedana v prvem odgovoru!
3. Uporabljaj IZKLJUČNO `###` in `####` naslove (nikoli `#` ali `##`), nikoli ne navajaj surovih imen Python spremenljivk ali JSON ključev in ne ponavljaj velikih tabel, ki so že prikazane v grafičnem vmesniku.
4. Če je aktiven Način 2 (raziskovalni scenarij), dodaj zgolj eno kratko enovrstično opombo, da gre za hipotetični scenarij.
5. Odgovor zaključi z 1–2 kratkima predlogoma za naslednji korak, pri čemer VEDNO uporabi ime trenutno analizirane občine (nikoli ne predlagaj druge občine).
"""


def _geographic_context_sl(place: str, mg: dict[str, Any], st: dict[str, Any]) -> str:
    """Return a concise 2-sentence Slovenian geographic framing for the analyzed area."""
    norm = _normalize_ascii(place)
    elev_min = _fmt_num(st.get("elev_min_m"), 0, "m")
    elev_max = _fmt_num(st.get("elev_max_m"), 0, "m")
    slope_mean = _fmt_num(st.get("slope_mean_deg"), 1, "°")

    if "ravne" in norm and "korosk" in norm:
        return (
            f"**Ozadje območja:** Ravne na Koroškem ležijo v ozki, reliefno razgibani **Mežiški dolini**, "
            f"kjer poselitev in industrija zasedata dolinsko dno ob reki Meži, okoliška predalpska pobočja ({elev_min}–{elev_max}, "
            f"povpr. naklon {slope_mean}) pa so strma in močno gozdnata. Zaradi tega so ravne, dobro osončene terase nad poplavnim pasom prostorsko zelo dragocene."
        )
    if "sempeter" in norm or "vrtojb" in norm:
        return (
            f"**Ozadje območja:** Šempeter–Vrtojba leži v spodnji **Vipavski oz. Goriški ravnini** tik ob državni meji in prometnem koridorju proti Novi Gorici. "
            f"Prevladuje položnejši, nadpovprečno dobro osončen relief ({elev_min}–{elev_max}, povpr. naklon {slope_mean}) s potokom Vrtojbica ter izrazitim prepletom urbanih, infrastrukturnih in rodovitnih kmetijskih površin."
        )
    return (
        f"**Ozadje območja:** Obravnavano območje **{place}** obsega relief v višinskem razponu **{elev_min}–{elev_max}** "
        f"(povprečni naklon **{slope_mean}**), kjer primernost za novo stanovanjsko gradnjo določa ravnovesje med nakloni, "
        f"osončenostjo, naravnimi omejitvami in bližino obstoječe infrastrukture."
    )


def _methodological_caveats_sl(
    bundle: dict[str, Any],
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
) -> list[str]:
    """Build honest, concise methodological caveat bullets (forest, provenance, AOI mode)."""
    mg = bundle.get("master_grid") or {}
    st = bundle.get("stats") or {}
    caveats: list[str] = []

    forest_pct = st.get("forest_pct")
    cused = (mcda_result or {}).get("constraints_used") or {}
    if forest_pct is not None and float(forest_pct) > 45.0 and not bool(cused.get("exclude_forest", False)):
        caveats.append(
            f"**Opozorilo glede gozdov:** Gozd pokriva **{float(forest_pct):.1f} %** območja in v tej analizi **ni bil trdo izključen**, "
            f"zato nekatera večja kandidatna območja vključujejo tudi gozdnata pobočja. Priporočam hiter preizkus z ukazom *»Ponovi z izključitvijo gozdov«*."
        )

    if mg.get("is_full_municipality"):
        aoi_txt = f"celotno upravno mejo občine (**{mg.get('area_km2', 0.0):.1f} km²**, mreža **{mg.get('resolution_m', 10):.0f} m**)"
    else:
        aoi_txt = f"radialni izsek (**polmer {mg.get('radius_m', 2400):.0f} m**, površina **{mg.get('area_ha', 0.0):.1f} ha**, mreža **{mg.get('resolution_m', 10):.0f} m**)"

    dem_lbl = bundle.get("dem_source", "Copernicus DEM")
    fl_lbl = bundle.get("flood_provenance", "informativni model")
    ls_lbl = bundle.get("landslide_provenance", "informativni model")
    opn_note = ""
    if opn_result is not None:
        opn_note = f"; OPN: **{opn_result.get('opn_source_label')}**"
    caveats.append(
        f"**Obseg in viri podatkov:** Analiza pokriva {aoi_txt}. "
        f"DMR: **{dem_lbl}**; poplave: **{fl_lbl}**; plazljivost: **{ls_lbl}**{opn_note}."
    )
    return caveats


def _fmt_num(val: Any, digits: int = 1, unit: str = "") -> str:
    if val is None:
        return "ni podatka"
    try:
        f = float(val)
        return f"{f:.{digits}f}{(' ' + unit) if unit else ''}"
    except Exception:
        return "ni podatka"


def _build_mcda_context_text(mcda_result: dict[str, Any] | None) -> str:
    if not isinstance(mcda_result, dict) or not mcda_result.get("summary"):
        return ""
    s = mcda_result["summary"]
    wpct = mcda_result.get("weights_pct") or {}
    cused = mcda_result.get("constraints_used") or {}
    weights_str = ", ".join(f"{CRITERIA_META[k]['short_sl']}: {wpct.get(k, 0):.1f} %" for k in CRITERIA_KEYS)

    excl_lines = [
        f"  - {b['label_sl']}: {b['area_ha']:.1f} ha ({b['pct_aoi']:.1f} %)"
        for b in (mcda_result.get("exclusion_breakdown") or [])
        if b.get("enabled")
    ]
    cls_lines = [
        f"  - {c['label_sl']}: {c['area_ha']:.1f} ha ({c['pct_aoi']:.1f} %)"
        for c in (mcda_result.get("class_areas") or [])
    ]
    cand_lines = []
    for c in (mcda_result.get("candidate_sites") or [])[:5]:
        loc_h = c.get("location_hint") or ""
        loc_str = f" ({loc_h})" if loc_h else ""
        f_sh = c.get("forest_share_pct")
        f_str = f", delež gozda {f_sh:.0f} %" if f_sh is not None else ""
        cand_lines.append(
            f"  - {c['label']}{loc_str}: površina {c['area_ha']:.2f} ha, povprečna ocena {c['mean_score']:.1f}/100 "
            f"(maks. {c['max_score']:.1f}), naklon {_fmt_num(c.get('mean_slope_deg'), 1, '°')}, "
            f"osončenost {_fmt_num(c.get('mean_solar_index'), 1)}/100, "
            f"oddaljenost do cest {_fmt_num(c.get('mean_dist_roads_m'), 0, 'm')}, "
            f"oddaljenost do storitev {_fmt_num(c.get('mean_dist_services_m'), 0, 'm')}{f_str}"
        )

    return (
        "\nREZULTATI VEČKRITERIJSKE ANALIZE PRIMERNOSITI (MCDA, D96/TM):\n"
        f"Uporabljene uteži: {weights_str}\n"
        f"Gozd trdo izključen: {'DA' if cused.get('exclude_forest') else 'NE'}\n"
        f"Skupaj izključeno: {s['excluded_ha']:.1f} ha ({s['excluded_pct']:.1f} % območja)\n"
        + ("Posamezne trde omejitve:\n" + "\n".join(excl_lines) + "\n" if excl_lines else "")
        + "Razredi primernosti (površine v D96/TM):\n"
        + "\n".join(cls_lines)
        + f"\nPovprečna ocena primernosti neizključenega prostora: {s['mean_score']:.1f} / 100\n"
        + (
            "Najboljša kandidatna območja za novo stanovanjsko naselje:\n" + "\n".join(cand_lines) + "\n"
            if cand_lines
            else "Nobeno povezano območje ne dosega minimalne zahtevane površine.\n"
        )
    )


def _build_opn_context_text(opn_result: dict[str, Any] | None) -> str:
    if not isinstance(opn_result, dict) or not opn_result.get("metrics"):
        return ""
    m = opn_result["metrics"]
    causes = [
        f"  - {c['vzrok']}: {c['area_ha']:.1f} ha ({c['pct_conflict']:.1f} % konfliktov)"
        for c in (opn_result.get("conflict_causes") or [])
        if c["area_ha"] > 0
    ]
    pots = [
        f"  - {z['label']}: {z['area_ha']:.2f} ha, povprečna ocena {z['mean_score']:.1f}/100"
        for z in (opn_result.get("top_potential_zones") or [])[:5]
    ]
    return (
        "\nREZULTATI PRIMERJAVE Z OBČINSKIM PROSTORSKIM NAČRTOM (OPN, D96/TM):\n"
        f"Vir sloja OPN: {opn_result['opn_source_label']} (način: {opn_result['opn_source_mode']})\n"
        f"Prag primernosti modela: {opn_result['suitability_threshold']:.0f}/100\n"
        f"Stanovanjska zemljišča OPN: {m['opn_residential_ha']:.1f} ha; primerno po modelu: {m['model_suitable_ha']:.1f} ha\n"
        f"Skladno (OPN + Model): {m['concordant_ha']:.1f} ha\n"
        f"Neizkoriščen potencial (ni v OPN + model primerno): {m['potential_ha']:.1f} ha\n"
        f"Konflikt / odstopanje (v OPN + model neprimerno/izključeno): {m['conflict_ha']:.1f} ha\n"
        f"Delež stanovanjskih površin OPN, potrjenih z modelom: {m['opn_validated_pct']:.1f} %\n"
        f"Delež najprimernejših površin modela, že zajetih v OPN: {m['model_covered_by_opn_pct']:.1f} %\n"
        f"Indeks prostorskega prekrivanja (IoU): {m['jaccard_iou_pct']:.1f} %\n"
        + ("Glavni vzroki konfliktov:\n" + "\n".join(causes) + "\n" if causes else "")
        + ("Največja območja neizkoriščenega potenciala:\n" + "\n".join(pots) + "\n" if pots else "")
    )


def _build_model_3d_context_text(model_3d_result: dict[str, Any] | None) -> str:
    if not isinstance(model_3d_result, dict) or not model_3d_result.get("eval"):
        return ""
    gen_b = model_3d_result["gen"]
    ev_b = model_3d_result["eval"]
    season_lbl = SEASON_SPECS.get(ev_b.get("season", "winter"), {}).get("label_sl", "Zima")
    lines = [
        "\nREZULTATI 3D ZASNOVE NASELJA IN PRIMERJAVE 3 ZASNOV (D96/TM):",
        f"Izbrano območje: {gen_b['site_label']} (površina {gen_b['site_area_ha']:.2f} ha), sezona senčenja: {season_lbl}",
    ]
    for ck in ("A", "B", "C"):
        e = ev_b["evaluations"][ck]
        cut_m3 = float(e.get("cut_m3", e.get("total_cut_fill_m3", 0.0) * 0.5))
        fill_m3 = float(e.get("fill_m3", e.get("total_cut_fill_m3", 0.0) * 0.5))
        net_m3 = float(e.get("net_balance_m3", cut_m3 - fill_m3))
        sun_h = float(e.get("daily_sun_hours", e.get("direct_sun_hours", 0.0)))
        sun_pct = float(e.get("daily_unshaded_pct", e.get("unshaded_pct", 0.0)))
        lines.append(
            f"  - {e['name_sl']}: {e['n_units']}/{e.get('target_units', e['n_units'])} stanovanj "
            f"({e.get('limiting_factor', 'Cilj dosežen')}), {e.get('total_parking_spaces', 0)} PM, "
            f"BTP {e['total_btp_m2']:.0f} m², FZ {e['fz']:.3f}, FI {e['fi']:.2f}, "
            f"zelene površine (FZP) {e['fzp_pct']:.1f} %, ceste {e['road_length_m']:.0f} m, "
            f"povprečni naklon {e['mean_building_slope_deg']:.1f}°, "
            f"izkop {cut_m3:.0f} m³, nasip {fill_m3:.0f} m³, bilanca {net_m3:+.0f} m³, "
            f"dnevno sonce {sun_h:.1f} h/dan ({sun_pct:.1f} % nezasenčenosti), "
            f"skupna ocena {e['composite_score']:.1f}/100"
        )
    lines.append(f"Priporočena zasnova: {ev_b['recommended_reason_sl']}\n")
    return "\n".join(lines)


def _build_bundle_context_text(
    bundle: dict[str, Any] | None,
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_result: dict[str, Any] | None = None,
) -> str:
    if not isinstance(bundle, dict) or not bundle.get("master_grid"):
        return "Trenutno ni naloženega nobenega prostorskega območja."
    mg = bundle["master_grid"]
    st = bundle.get("stats") or {}
    base = (
        f"Območje: {mg.get('municipality_label')} ({mg.get('mode_label_sl')})\n"
        f"Koordinatni sistem: D96/TM (EPSG:3794), ločljivost mreže: {mg.get('resolution_m'):.0f} m, "
        f"površina območja: {_fmt_num(st.get('area_ha'), 1, 'ha')}\n"
        f"Vir modela reliefa: {bundle.get('dem_source')}\n"
        f"Nadmorska višina: od {_fmt_num(st.get('elev_min_m'), 0, 'm')} do {_fmt_num(st.get('elev_max_m'), 0, 'm')} "
        f"(povprečje {_fmt_num(st.get('elev_mean_m'), 0, 'm n.m.')})\n"
        f"Povprečni naklon terena: {_fmt_num(st.get('slope_mean_deg'), 1, '°')}, "
        f"delež ugodnih naklonov (≤ 12°): {_fmt_num(st.get('pct_buildable_slope_le12'), 1, '%')}\n"
        f"Povprečni indeks osončenosti (0–100): {_fmt_num(st.get('solar_mean'), 1)}, "
        f"delež dobro osončenih površin (≥ 70): {_fmt_num(st.get('pct_high_solar_ge70'), 1, '%')}\n"
        f"Vegetacijski indeks (NDVI): {_fmt_num(st.get('ndvi_mean'), 2)}; "
        f"Pokrovnost (ESA WorldCover): gozd {_fmt_num(st.get('forest_pct'), 1, '%')}, "
        f"kmetijske površine {_fmt_num(st.get('farmland_pct'), 1, '%')}, "
        f"pozidano {_fmt_num(st.get('builtup_pct'), 1, '%')}\n"
        f"OpenStreetMap infrastruktura: {st.get('osm_roads', 0)} cestnih odsekov, "
        f"{st.get('osm_buildings', 0)} stavb, {st.get('osm_services', 0)} javnih storitev\n"
        f"Mediana oddaljenosti do cest: {_fmt_num(st.get('dist_roads_median_m'), 0, 'm')}; "
        f"mediana oddaljenosti do javnih storitev: {_fmt_num(st.get('dist_services_median_m'), 0, 'm')}\n"
        f"Poplavna nevarnost ({bundle.get('flood_provenance')}): "
        f"{_fmt_num(st.get('pct_flood_risk_ge40'), 1, '%')} površine s povišanim tveganjem\n"
        f"Plazljivost ({bundle.get('landslide_provenance')}): "
        f"{_fmt_num(st.get('pct_landslide_risk_ge40'), 1, '%')} površine s povišanim tveganjem\n"
    )
    return (
        base
        + _build_mcda_context_text(mcda_result)
        + _build_opn_context_text(opn_result)
        + _build_model_3d_context_text(model_3d_result)
    )


def _format_parcel_action_reply_sl(
    action: str,
    parcel_result: dict[str, Any] | None,
    route: dict[str, Any],
    bundle: dict[str, Any] | None,
) -> str:
    """Format strictly data-grounded Slovenian replies for parcel comparison, fit check, solar orientation, and slope-vs-flat."""
    pr = parcel_result or {}
    if pr.get("needs_clarification") or not pr.get("comparison"):
        clar = str(pr.get("clarification_sl") or "").strip()
        if action == "compare_slope_vs_flat":
            return (
                "### ⚖️ Cenejša parcela na pobočju vs. dražja parcela na ravnini\n"
                "Odločitev je odvisna od konkretne razlike v **nakupni ceni** in dejanskih **3D stroških priprave zemljišča** na vašem DMR:\n"
                "- **Zemeljska dela (izkop/nasip):** Pri naklonu nad ~12° se volumen izkopa za tipično hišo (`12 × 10 m`) hitro poveča za 80–250 m³, kar prinese dodatnih nekaj tisoč evrov izkopa, nasipa in odvoza.\n"
                "- **Podporne konstrukcije:** Ko globina vkopavanja preseže ~1,2 m, postane potreben oporni zid (`~260 €/m²` — uporabniško nastavljivo), kar pogosto izniči nižjo nakupno ceno strme parcele.\n"
                "- **Osončenost in vrt:** Južno pobočje ima lahko boljši razgled in dobro zimsko osončenost, vendar manj ravne uporabne vrtne površine.\n\n"
                f"#### Kako pridobiti točen izračun v € za vaši parceli?\n"
                f"{clar or 'Odprite **Zavihek 5 → 🏡 Primerjava parcel**, narišite ali uvozite obe parceli ter vnesite nakupni ceni — GeoNaselje 3D bo samodejno izračunal natančno razliko skupnih stroškov (Optimistični / Srednji / Pesimistični) in 2D vs. 3D uvrstitev.'}\n\n"
                f"> *Opomba:* {INFORMATIVE_DISCLAIMER_SL}"
            )
        if action == "optimize_house_orientation":
            return (
                "### ☀️ Optimalna orientacija hiše za največjo osončenost v Sloveniji (~46° SŠ)\n"
                "Ker v delovnem okolju še ni izbrane konkretne parcele, podajam osnovno astronomsko pravilo za Slovenijo:\n"
                "- **Daljša glavna fasada z bivalnimi prostori:** obrnjena proti **jugu (azimut 180°, orientacija osi objekta V–Z = 0°)** ali rahlo proti **jugovzhodu / jugozahodu (±15°)**.\n"
                "- **Zimski solsticij (21. dec.):** Sonce doseže največjo višino le ~20,5° nad južnim obzorjem — južni odmik pred sosednjimi objekti in pobočjem je ključen za pasivne solarne dobitke.\n\n"
                f"#### Za natančen 3D izračun urne osončenosti (`h/dan`) na vaši parceli:\n"
                f"{clar or 'Dodajte parcelo v **Zavihku 5 → 🏡 Primerjava parcel** in ponovite vprašanje.'}"
            )
        active_muni = (
            ((bundle or {}).get("master_grid") or {}).get("municipality_label")
            or route.get("place_name")
            or "izbrani občini"
        )
        return (
            "### 📍 Manjkajo podatki o parceli za natančen izračun\n"
            f"{clar or 'Prosim naložite občino in v **Zavihku 5 → 🏡 Primerjava parcel** narišite ali uvozite želene parcele (ter po želji vnesite nakupne cene), da lahko izračunam resnične vrednosti brez ugibanja.'}\n\n"
            "#### Predlagani naslednji koraki\n"
            f"- *»Poišči mi primerno parcelo za gradnjo družinske hiše za območje {active_muni}.«*\n"
            "- Odprite **Zavihek 5 → 🏡 Primerjava parcel** in dodajte 2 ali 3 parcele."
        )

    cmp_res = pr["comparison"]
    ordered_3d = cmp_res.get("parcels_ordered_3d") or []
    rec = cmp_res.get("recommendation") or {}
    hs = cmp_res.get("house_spec") or {}
    h_dim = f"{float(hs.get('width_m', 12)):.0f} × {float(hs.get('length_m', 10)):.0f} m"

    # 1. check_house_fit
    if action == "check_house_fit" and ordered_3d:
        r0 = ordered_3d[0]
        p3 = r0["placement_3d"]
        c3 = r0["cost_3d"]["base"]
        if p3["fits"]:
            lines = [
                f"### ✅ Da — hišo velikosti **{h_dim}** je mogoče umestiti na **{r0['name']}**",
                f"- **Površina / uporabna površina:** {r0['total_area_m2']:,.0f} m² / {r0['usable_area_m2']:,.0f} m² (dopustnost: **{r0['permissibility_label_sl']}**).",
                f"- **Optimalna orientacija tlorisa:** **{p3['orientation_deg']:.0f}°** (odmik od mej: {float(hs.get('setback_m', 4.0)):.1f} m).",
                f"- **3D zemeljska dela (DMR):** izkop **{p3['cut_m3']:.0f} m³**, nasip **{p3['fill_m3']:.0f} m³** (skupaj **{p3['total_earthworks_m3']:.0f} m³**, maks. globina izkopa {p3['max_cut_depth_m']:.2f} m).",
                f"- **Tveganje podpornega zidu:** {p3['retaining_wall_risk_sl']}.",
                f"- **Dejanska osončenost ({hs.get('season', 'winter')}):** **{p3['actual_solar_hours']:.1f} h/dan** ({p3['daily_unshaded_pct']:.0f} % neosenčeno).",
                f"- **Preostali uporabni vrt:** **{p3['usable_garden_m2']:.0f} m²**.",
                f"- **Okvirni stroški priprave (Srednji scenarij):** **{fmt_eur(c3['prep_cost_eur'])}** (skupni stroški z nakupom: **{fmt_eur(c3['total_cost_eur'])}**).",
            ]
        else:
            reason = r0["legal_block_reason_sl"] if r0["is_legally_prohibited"] else p3["non_fit_reason_sl"]
            lines = [
                f"### 🚫 Ne — hiše velikosti **{h_dim}** na **{r0['name']}** ni mogoče umestiti",
                f"- **Status umestitve:** `{p3['fit_status_sl']}`",
                f"- **Razlog:** {reason}",
                f"- **Površina parcele / uporabni del:** {r0['total_area_m2']:,.0f} m² / {r0['usable_area_m2']:,.0f} m² (najmanjša širina: {r0['min_width_m']:.1f} m).",
                "- **Priporočilo:** Preverite možnost ožjega tlorisa hiše, manjšega odmika (če to dopušča občinski OPN/PIP) ali izberite drugo parcelo.",
            ]
        lines.extend(["", f"> *Opomba:* {INFORMATIVE_DISCLAIMER_SL}"])
        return "\n".join(lines)

    # 2. optimize_house_orientation
    if action == "optimize_house_orientation" and ordered_3d:
        r0 = ordered_3d[0]
        p3 = r0["placement_3d"]
        sum_cmp = pr.get("comparison_summer") or {}
        sum_r0 = (sum_cmp.get("parcels_ordered_3d") or [None])[0]
        sum_h = (
            f"{sum_r0['placement_3d']['actual_solar_hours']:.1f} h/dan"
            if (sum_r0 and sum_r0["placement_3d"]["fits"])
            else "ni izračunano"
        )
        if not p3["fits"]:
            return (
                f"### ☀️ Orientacija hiše na **{r0['name']}**\n"
                f"Hiše velikosti **{h_dim}** na tej parceli ni bilo mogoče umestiti ({p3['non_fit_reason_sl'] or r0['legal_block_reason_sl']}). "
                "Za splošno pravilo v Sloveniji velja orientacija daljše bivalne fasade proti **jugu (V–Z os = 0°)** z odmikom od severne meje."
            )
        ang = float(p3["orientation_deg"])
        dev = min(ang, 180.0 - ang)
        smer = "daljša fasada neposredno proti jugu (os V–Z)" if dev <= 15 else (
            "daljša fasada proti JZ / JV (zmeren zasuk)" if dev <= 45 else "daljša fasada proti V / Z (pogojeno z obliko parcele ali nagibom terena)"
        )
        return "\n".join(
            [
                f"### ☀️ Optimalna 3D orientacija hiše ({h_dim}) na **{r0['name']}**",
                f"- **Optimalni zasuk tlorisa:** **{ang:.0f}°** — {smer}.",
                f"- **Zimska osončenost (21. dec.):** **{p3['actual_solar_hours']:.1f} h/dan** ({p3['daily_unshaded_pct']:.0f} % neosenčenosti ob upoštevanju reliefa DMR in sosednjih objektov).",
                f"- **Poletna osončenost (21. jun.):** **{sum_h}**.",
                f"- **Zemeljska dela pri tej legi:** izkop **{p3['cut_m3']:.0f} m³**, nasip **{p3['fill_m3']:.0f} m³** (skupaj {p3['total_earthworks_m3']:.0f} m³).",
                f"- **Preostali sončni uporabni vrt:** **{p3['usable_garden_m2']:.0f} m²**.",
                "",
                "#### Praktični nasveti",
                "- Glavne zastekljene bivalne prostore umestite na **južno fasado**, pomožne prostore (garaža, shramba, stopnišče) pa na **severno stran**.",
                f"- {INFORMATIVE_DISCLAIMER_SL}",
            ]
        )

    # 3. compare_parcels OR compare_slope_vs_flat with actual loaded parcels
    missing_prices = [r["name"] for r in ordered_3d if r["cost_3d"]["base"]["purchase_price_eur"] is None]
    lines = [f"### {rec.get('headline_sl', 'Primerjava parcel (2D vs. 3D)')}", ""]
    lines.append(rec.get("narrative_md", ""))
    lines.append("")
    lines.append("#### Pregled primerjanih parcel (Srednji finančni scenarij)")
    for r in ordered_3d:
        c3 = r["cost_3d"]["base"]
        p3 = r["placement_3d"]
        rk_txt = f"#{r['rank_3d']}" if r["rank_3d"] is not None else "Ni mogoče umestiti"
        slope_t = f"{r['mean_slope_deg']:.1f}°" if r["mean_slope_deg"] is not None else "Neznano"
        ew_t = f"{p3['total_earthworks_m3']:.0f} m³" if p3["fits"] else "—"
        lines.append(
            f"- **{r['name']}** (2D: #{r['rank_2d'] or 'Izklj.'} → 3D: **{rk_txt}**, ocena 3D: {r['score_3d']:.1f}/100): "
            f"naklon {slope_t}, izkop/nasip {ew_t}, nakup **{fmt_eur(c3['purchase_price_eur'])}**, "
            f"priprava **{fmt_eur(c3['prep_cost_eur'])}**, skupaj **{fmt_eur(c3['total_cost_eur'])}**."
        )
    if missing_prices:
        lines.extend(
            [
                "",
                f"> ⚠️ **Manjkajoče nakupne cene ({', '.join(missing_prices)}):** Ker za navedene parcele nakupna cena ni vnesena, "
                "so skupni stroški označeni kot **Neznano** (upoštevani so le znani stroški priprave zemljišča). "
                "Vnesite cene v **Zavihku 5 → 🏡 Primerjava parcel** za točno primerjavo skupnih stroškov.",
            ]
        )
    if rec.get("slabosti_sl"):
        lines.extend(["", "#### Slabosti priporočene parcele"] + [f"- {s}" for s in rec["slabosti_sl"]])
    if rec.get("preveritve_pred_nakupom_sl"):
        lines.extend(["", "#### Ključne preveritve pred nakupom"] + [f"- {c}" for c in rec["preveritve_pred_nakupom_sl"][:4]])
    lines.extend(["", f"> *Omejitev odgovornosti:* {INFORMATIVE_DISCLAIMER_SL}"])
    return "\n".join(lines)


def _build_muni_mcda_opn_context_lines(
    bundle: dict[str, Any] | None,
    mcda_result: dict[str, Any] | None,
    opn_result: dict[str, Any] | None,
    place: str,
) -> list[str]:
    """Build concise, data-grounded municipality + MCDA + OPN context lines for combined/3D parcel reports."""
    out: list[str] = []
    if not isinstance(bundle, dict) and not isinstance(mcda_result, dict):
        return out

    mg = (bundle or {}).get("master_grid") or {}
    st_b = (bundle or {}).get("stats") or {}
    out.append(f"#### 1. Prostorski kontekst občine, MCDA in OPN ({place})")

    ctx_bits: list[str] = []
    if st_b.get("aoi_area_km2") is not None:
        ctx_bits.append(f"površina območja **{float(st_b['aoi_area_km2']):.1f} km²**")
    if st_b.get("elev_min_m") is not None and st_b.get("elev_max_m") is not None:
        ctx_bits.append(f"nadmorska višina **{float(st_b['elev_min_m']):.0f} – {float(st_b['elev_max_m']):.0f} m**")
    if st_b.get("slope_mean_deg") is not None:
        ctx_bits.append(f"povprečni naklon **{float(st_b['slope_mean_deg']):.1f}°**")
    if ctx_bits:
        out.append("- **Geografski okvir (D96/TM):** " + " · ".join(ctx_bits) + ".")

    if isinstance(mcda_result, dict):
        perm = mcda_result.get("permissibility_result") or {}
        p_sum = perm.get("summary") or {}
        z_ha = p_sum.get("green_ha") if p_sum.get("green_ha") is not None else p_sum.get("zelena_ha")
        y_ha = p_sum.get("yellow_ha") if p_sum.get("yellow_ha") is not None else p_sum.get("rumena_ha")
        r_ha = p_sum.get("red_ha") if p_sum.get("red_ha") is not None else p_sum.get("rdeca_ha")
        if z_ha is not None:
            out.append(
                f"- **Dopustnost po OPN:** 🟢 ZELENA **{float(z_ha):.1f} ha**"
                + (f" · 🟡 RUMENA **{float(y_ha):.1f} ha**" if y_ha is not None else "")
                + (f" · 🔴 RDEČA **{float(r_ha):.1f} ha**" if r_ha is not None else "")
                + "."
            )
        cands = mcda_result.get("candidate_sites") or mcda_result.get("candidates") or []
        min_ha = float(mcda_result.get("min_area_ha") or 1.0)
        if cands:
            top1 = cands[0]
            is_fb = any(bool(c.get("is_small_pocket_fallback")) for c in cands)
            fb_note = f" *(manjši dopustni žepi pod pragom {min_ha:.2g} ha)*" if is_fb else ""
            out.append(
                f"- **MCDA primernost:** izluščenih **{len(cands)}** lokacij{fb_note}; "
                f"najboljša lokacija **#1** dosega povprečno oceno **{float(top1.get('mean_score', 0.0)):.1f} / 100** "
                f"(površina **{float(top1.get('area_ha', 0.0)):.2f} ha**)."
            )
        else:
            out.append(
                f"- **MCDA primernost:** noben posamezni strnjen dopusten sklop ne dosega minimalne velikosti **{min_ha:.2g} ha** "
                "(razdrobljeni dopustni žepi v obstoječi pozidavi)."
            )

    if isinstance(opn_result, dict) and isinstance(opn_result.get("metrics"), dict):
        m_opn = opn_result["metrics"]
        al_ha = m_opn.get("aligned_ha")
        cf_ha = m_opn.get("conflict_ha")
        iou = m_opn.get("iou_pct")
        opn_bits: list[str] = []
        if al_ha is not None:
            opn_bits.append(f"skladno z OPN **{float(al_ha):.1f} ha**")
        if cf_ha is not None:
            opn_bits.append(f"konflikt / izven stavbnih **{float(cf_ha):.1f} ha**")
        if iou is not None:
            opn_bits.append(f"indeks prekrivanja IoU **{float(iou):.1f} %**")
        if opn_bits:
            out.append("- **Primerjava MCDA vs. OPN:** " + " · ".join(opn_bits) + ".")

    out.append("")
    return out


def _format_cadastral_action_reply_sl(
    cadastral_result: dict[str, Any] | None,
    route: dict[str, Any],
    bundle: dict[str, Any] | None,
    *,
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
) -> str:
    """Format strictly data-grounded Slovenian report for automatic GURS KN cadastral parcel analysis."""
    place = (
        ((bundle or {}).get("master_grid") or {}).get("municipality_label")
        or route.get("place_name")
        or "izbrano območje"
    )
    cr = cadastral_result or {}
    reqs = cr.get("requirements") or route.get("parcel_requirements") or {}
    req_parts: list[str] = []
    if reqs.get("min_area_m2") or reqs.get("max_area_m2"):
        lo = int(reqs.get("min_area_m2") or 400)
        hi = int(reqs.get("max_area_m2") or 5000)
        req_parts.append(f"parcela **{lo}–{hi} m²**")
    if reqs.get("house_width_m") and reqs.get("house_length_m"):
        req_parts.append(f"hiša **{reqs['house_width_m']:.0f} × {reqs['house_length_m']:.0f} m**")
    if reqs.get("floors"):
        req_parts.append(f"**{int(reqs['floors'])} etaži/e**")
    if reqs.get("setback_m"):
        req_parts.append(f"odmik **{reqs['setback_m']:.1f} m**")
    if reqs.get("min_garden_m2"):
        req_parts.append(f"vrt **≥ {reqs['min_garden_m2']:.0f} m²**")
    req_line = " · ".join(req_parts) if req_parts else "enostanovanjska hiša (12 × 10 m, 2 etaži, odmik 4 m, vrt ≥ 150 m²)"

    if cr.get("is_rerank_3d"):
        is_full_pipe = bool(cr.get("is_full_pipeline") or route.get("is_full_pipeline"))
        hs_d = cr.get("house_spec") or {}
        hs_w = float(hs_d.get("width_m", 12.0))
        hs_l = float(hs_d.get("length_m", 10.0))
        hs_fl = int(hs_d.get("floors", 2))
        hs_sb = float(hs_d.get("setback_m", 4.0))
        hs_txt = (
            f"hiša **{hs_w:.0f} × {hs_l:.0f} m**, "
            f"**{hs_fl} etaži/e**, odmik **{hs_sb:.1f} m**"
        )
        env_w = hs_w + 2.0 * hs_sb
        env_l = hs_l + 2.0 * hs_sb

        if cr.get("fetch_failed"):
            reason = str(cr.get("warning_sl") or "V seji ni naloženih parcel za 3D prerazvrstitev.")
            hdr = (
                f"### 🗺️ Celotna prostorska in 3D analiza parcel — {place}"
                if is_full_pipe
                else f"### 🏗️ 3D prerazvrstitev parcel (Rang 2D vs. Rang 3D) — {place}"
            )
            lines = [hdr, f"**Enaka referenčna hiša:** {hs_txt}", ""]
            if is_full_pipe or mcda_result is not None:
                lines.extend(_build_muni_mcda_opn_context_lines(bundle, mcda_result, opn_result, place))
            lines.extend(
                [
                    f"> ⚠️ **3D prerazvrstitve parcel ni bilo mogoče izvesti:** {reason}",
                    "",
                    "#### Ozadje in kako nadaljevati",
                    "- Odprite **Zavihek 5 → 🏡 Primerjava parcel** in naložite uradni izvoz parcel GURS KN (`.gpkg`, `.geojson` ali `.zip` Shapefile) ali narišite parcele, nato ponovite zahtevo.",
                    "",
                    f"> *Opomba:* {INFORMATIVE_DISCLAIMER_SL}",
                ]
            )
            return "\n".join(lines)

        if cr.get("from_manual_parcels") and cr.get("manual_comparison"):
            comp_m = cr["manual_comparison"]
            p_ord = comp_m.get("parcels_ordered_3d") or []
            lines = [
                f"### 🏗️ 3D prerazvrstitev parcel (Rang 2D vs. Rang 3D) — {place}",
                f"**Vir:** {cr.get('source_label', 'Ročno izbrane parcele')} · **Enaka hiša:** {hs_txt}",
                "",
            ]
            if is_full_pipe:
                lines.extend(_build_muni_mcda_opn_context_lines(bundle, mcda_result, opn_result, place))
            n_fit_m = 0
            for idx_m, r in enumerate(p_ord[:5], start=1):
                p3 = r.get("placement_3d") or {}
                if p3.get("fits"):
                    n_fit_m += 1
                sol = p3.get("solstice") or {}
                r2 = f"#{r['rank_2d']}" if r.get("rank_2d") is not None else "—"
                r3 = f"#{r['rank_3d']}" if r.get("rank_3d") is not None else "Ni mogoče umestiti"
                d_rk = r.get("rank_delta")
                d_txt = (f" ({'+' if d_rk > 0 else ''}{d_rk})" if d_rk is not None else "")
                ew_txt = f"{p3.get('cut_m3', 0):.0f} / {p3.get('fill_m3', 0):.0f} m³" if p3.get("fits") else "—"
                sun_txt = (
                    f"{sol['winter_sun_hours']:.1f} / {sol['summer_sun_hours']:.1f} h"
                    if (p3.get("fits") and sol.get("winter_sun_hours") is not None)
                    else "—"
                )
                grd_txt = f"{p3.get('usable_garden_m2', 0):.0f} m²" if p3.get("fits") else "0 m²"
                lines.append(
                    f"- **{r.get('name', 'Parcela')}**: Rang 2D `{r2}` → Rang 3D `{r3}`{d_txt} · "
                    f"Izkop/Nasip: **{ew_txt}** · Sonce 21.12./21.6.: **{sun_txt}** · Vrt: **{grd_txt}**"
                )
                if r.get("change_reason_sl"):
                    lines.append(f"  - *Razlog:* {r['change_reason_sl']}")
            if p_ord and n_fit_m == 0:
                lines.extend(
                    [
                        "",
                        "#### 📐 Razlaga nezazidljivosti v 3D",
                        (
                            f"Na nobeni izmed primerjanih parcel ni bilo mogoče geometrijsko umestiti tlorisa **{hs_w:.0f} × {hs_l:.0f} m** "
                            f"ob upoštevanju minimalnega odmika **{hs_sb:.1f} m** od parcelnih mej (kar zahteva vsaj **{env_w:.0f} × {env_l:.0f} m** "
                            "neprekinjenega zazidljivega poligona brez pravnih ali prostorskih izključitev). "
                            "Preizkusite nekoliko kompaktnejši tloris, preverite sosednje večje parcele ali združitev parcel v Zavihku 5."
                        ),
                    ]
                )
            lines.extend(
                [
                    "",
                    "#### Ozadje metodologije in omejitve analize",
                    "- 2D rang temelji na 8 prostorskih kriterijih celotne parcele, 3D rang pa na dejanski umestitvi enake hiše v DMR (izkop/nasip, osončenost ob solsticijih, uporabni vrt).",
                    "- Uradni sloji **DRSV** (poplave), **GeoZS** (plazljivost), **GJI** (komunalni vodi) in tekstualni **PIP** občinskega akta niso vključeni, zato je pred nakupom obvezna lokacijska informacija.",
                    "",
                    f"> *Opomba:* {INFORMATIVE_DISCLAIMER_SL}",
                ]
            )
            return "\n".join(lines)

        kp_an = cr.get("analysis") or {}
        top5_3d = cr.get("top5_3d") or {}
        df_3d = top5_3d.get("summary_2d_vs_3d_df")
        cts = kp_an.get("counts_by_status") or {}
        z_cnt = int(cts.get("ZELENA", 0) or 0)
        res_m_kp = float(kp_an.get("raster_resolution_m") or ((bundle or {}).get("master_grid") or {}).get("resolution_m") or 30.0)
        missing_regs = list(kp_an.get("missing_regimes_sl") or [])

        title_hdr = (
            f"### 🗺️ Celotna analiza občine, OPN, katastrskih parcel in 3D prerazvrstitev — {place}"
            if is_full_pipe
            else f"### 🏗️ 3D prerazvrstitev katastrskih parcel (Rang 2D vs. Rang 3D) — {place}"
        )
        lines = [
            title_hdr,
            f"**Vir parcel:** {cr.get('source_label', 'GURS KN')} ({cr.get('n_loaded', 0)} parcel) · **Enaka referenčna hiša:** {hs_txt}",
            "",
        ]

        # Section 1: Municipality + MCDA + OPN context (always included in full pipeline or when available)
        if is_full_pipe or mcda_result is not None or opn_result is not None:
            lines.extend(_build_muni_mcda_opn_context_lines(bundle, mcda_result, opn_result, place))

        # Section 2: GURS KN parcel classification summary
        sec2_num = "2. " if (is_full_pipe or mcda_result is not None) else ""
        lines.extend(
            [
                f"#### {sec2_num}Katastrske parcele (GURS KN) — pravna klasifikacija",
                (
                    f"- **Razredi OPN + omejitve:** 🟢 ZELENA: **{z_cnt}** · "
                    f"🟡 RUMENA: **{cts.get('RUMENA', 0)}** · 🔴 RDEČA: **{cts.get('RDEČA', 0)}** · "
                    f"⚪ SIVA: **{cts.get('SIVA', 0)}** (skupaj analiziranih **{cr.get('n_loaded', 0)}** parcel)."
                ),
                f"- **Upoštevane zahteve filtra:** {req_line}.",
                "",
            ]
        )

        # Section 3: 3D Re-ranking table summary + explicit interpretation
        sec3_num = "3. " if (is_full_pipe or mcda_result is not None) else ""
        if df_3d is not None and not getattr(df_3d, "empty", True):
            lines.append(f"#### {sec3_num}3D prerazvrstitev (Rang 2D vs. Rang 3D — {len(df_3d)} parcel)")
            rank_changes: list[str] = []
            _seen_r2_txt: set[str] = set()
            _seq_r2 = 0
            n_fit_3d = 0
            for _, row in df_3d.iterrows():
                pname = str(row.get("Parcela", "—"))
                r2_raw = str(row.get("Rang 2D", "—")).strip()
                if r2_raw.startswith("#"):
                    if r2_raw in _seen_r2_txt:
                        _seq_r2 += 1
                        while f"#{_seq_r2}" in _seen_r2_txt:
                            _seq_r2 += 1
                        r2 = f"#{_seq_r2}"
                    else:
                        r2 = r2_raw
                    _seen_r2_txt.add(r2)
                elif r2_raw in ("", "None", "nan", "Izključeno"):
                    r2 = "—"
                else:
                    r2 = r2_raw
                r3 = str(row.get("Rang 3D", "—"))
                if r3.startswith("#"):
                    n_fit_3d += 1
                drk = str(row.get("Δ rang", "—"))
                ew = str(row.get("Izkop / nasip [m³]", "—"))
                sun = str(row.get("Sonce 21.12. / 21.6. [h]", "—"))
                grd_v = row.get("Uporabni vrt [m²]")
                grd = f"{float(grd_v):.0f} m²" if isinstance(grd_v, (int, float)) else "—"
                rsn = str(row.get("Razlaga spremembe") or "").strip()
                lines.append(
                    f"- **{pname}** — Rang 2D: `{r2}` → Rang 3D: `{r3}` (`{drk}`) · "
                    f"Izkop/nasip: **{ew}** · Sonce (zima/poletje): **{sun}** · Vrt: **{grd}**"
                )
                if rsn:
                    rank_changes.append(f"- **{pname}:** {rsn}")
            if rank_changes:
                lines.append("")
                lines.append("#### 📊 Obrazložitev sprememb uvrstitve in geometrijske zazidljivosti (2D → 3D)")
                lines.extend(rank_changes[:5])
            if n_fit_3d == 0:
                lines.extend(
                    [
                        "",
                        "#### 📐 Zakaj v 3D ni bilo mogoče umestiti želene hiše na nobeno parcelo?",
                        (
                            f"Čeprav so bile v 2D koraku izbrane pravno najprimernejše (**ZELENE**) parcele, nobena izmed njih v 3D preizkusu "
                            f"ne omogoča postavitve tlorisa **{hs_w:.0f} × {hs_l:.0f} m** ob odmiku **{hs_sb:.1f} m** od parcelnih mej. "
                            f"Takšna hiša z odmiki zahteva strnjen notranji zazidljivi pas vsaj **{env_w:.0f} × {env_l:.0f} m** "
                            f"brez preseka z omejitvami (obstoječe stavbe, varovalni pasovi, strma pobočja ali nepravilna/ozka oblika parcele). "
                            "To nazorno pokaže dodano vrednost 3D preveritve glede na samo 2D površino."
                        ),
                    ]
                )
        else:
            msg_empty = str(top5_3d.get("message_sl") or "Nobena parcela ni izpolnjevala pogojev za 3D prerazvrstitev.")
            lines.append(f"#### {sec3_num}3D prerazvrstitev (Rang 2D vs. Rang 3D)")
            lines.append(f"> ⚠️ {msg_empty}")
            zelena_recs = [r for r in (kp_an.get("records") or []) if r.get("legal_class") == "ZELENA"]
            if zelena_recs:
                lines.append("")
                lines.append(f"Pregled **{len(zelena_recs)}** pravno ZELENIH parcel:")
                for zr in zelena_recs[:8]:
                    ko_d = str(zr.get("ko_display") or zr.get("ko_name") or "—")
                    ko_lbl = f"{zr.get('parcel_number', '—')} ({ko_d if ko_d.startswith('K.O.') else 'K.O. ' + ko_d})"
                    a_tot = float(zr.get("total_area_m2") or 0.0)
                    bld = zr.get("buildability") or {}
                    rsns = list(zr.get("requirement_failures_sl") or [])
                    if bld.get("non_fit_reason_sl") and bld["non_fit_reason_sl"] not in rsns:
                        rsns.append(str(bld["non_fit_reason_sl"]))
                    rsn_txt = "; ".join(rsns) if rsns else "Ni mogoče umestiti želene hiše ob danih odmikih."
                    lines.append(f"- **{ko_lbl}** ({a_tot:,.0f} m²): {rsn_txt}")

        # Section 4: Background, limitations & next steps (always included!)
        lim_reg_txt = ", ".join(missing_regs[:4]) if missing_regs else "uradne poplavne karte DRSV, plazljivost GeoZS, komunalni vodi GJI in tekstualni PIP"
        lines.extend(
            [
                "",
                "#### Ozadje metodologije in omejitve analize",
                (
                    f"- **Metodologija (D96/TM · EPSG:3794):** 2D ocena združuje 8 prostorskih kriterijev (naklon, osončenost, nevarnosti, "
                    "komunalna bližina, ceste, storitve, oblika, stroški), 3D prerazvrstitev pa na vsako parcelo postavi enako hišo in preveri "
                    "geometrijsko prileganje, izkop/nasip ter zimsko/poletno osončenost."
                ),
                (
                    f"- **Omejitve podatkov:** Ločljivost uporabljenega rastra znaša **~{res_m_kp:.0f} m**, kar je pri manjših parcelah "
                    f"informativne narave. Manjkajoči uradni sloji ({lim_reg_txt}) niso obravnavani kot odsotnost omejitev."
                ),
                "",
                "#### Predlagani naslednji koraki",
                f"- Odprite **Zavihek 5 → 🏡 Primerjava parcel** za pregled vseh {cr.get('n_loaded', 0)} parcel, prilagoditev mer hiše/odmika ali vnos nakupnih cen v **{place}**.",
                f"- Pred nakupom pridobite uradno **lokacijsko informacijo** občine **{place}** in preverite potek priključkov (GJI).",
                "",
                f"> *Opomba:* {INFORMATIVE_DISCLAIMER_SL}",
            ]
        )
        return "\n".join(lines)

    if cr.get("fetch_failed") or not cr.get("analysis"):
        reason = str(cr.get("warning_sl") or "Javni GURS KN vektorski servis trenutno ni vrnil parcel.")
        return (
            f"### 📐 Katastrske parcele (GURS KN) — {place}\n"
            f"**Zahteve:** {req_line}\n\n"
            f"> ⚠️ **Samodejni prenos katastrskih parcel iz GURS KN ni uspel:** {reason}\n\n"
            "#### Kako nadaljevati?\n"
            "- Odprite **Zavihek 5 → 🏡 Primerjava parcel → Katastrske parcele (GURS KN)** in ročno naložite uradni izvoz parcel (`.gpkg`, `.geojson` ali `.zip` Shapefile s portala eProstor).\n"
            f"- Nato v klepetu ponovite primerjavo za območje **{place}** — aplikacija bo takoj uporabila naložene parcele iz seje."
        )

    kp_an = cr["analysis"]
    cts = kp_an.get("counts_by_status") or {}
    final_rep = cr.get("final_report") or {}
    top_rows = final_rep.get("rows") or []
    src_lbl = cr.get("source_label") or "GURS KN"
    auto_note = " *(samodejno pridobljeno iz GURS KN in sinhronizirano z Zavihkom 5)*" if cr.get("auto_fetched_gurs") else " *(uporabljene že naložene parcele iz seje)*"

    zelena_count = int(cts.get("ZELENA", 0) or 0)
    zelena_recs = [r for r in (kp_an.get("records") or []) if r.get("legal_class") == "ZELENA"]
    excl_lookup = {
        str(e.get("parcel_label") or ""): str(e.get("reason_sl") or "")
        for e in (final_rep.get("excluded_summary") or [])
        if isinstance(e, dict)
    }

    lines = [
        f"### 📐 Primerjava dejanskih katastrskih parcel (GURS KN) — {place}",
        f"**Vir:** {src_lbl}{auto_note} · **Analiziranih parcel:** **{cr.get('n_loaded', 0)}**",
        f"**Upoštevane zahteve:** {req_line}",
        (
            f"**Pravna klasifikacija (OPN + omejitve):** "
            f"🟢 ZELENA: **{zelena_count}** · "
            f"🟡 RUMENA: **{cts.get('RUMENA', 0)}** · "
            f"🔴 RDEČA: **{cts.get('RDEČA', 0)}** · "
            f"⚪ SIVA: **{cts.get('SIVA', 0)}**"
        ),
        "",
    ]

    if top_rows:
        lines.append(f"#### 🏆 Top {len(top_rows)} najprimernejših katastrskih parcel (2D → 3D)")
        for r in top_rows[:5]:
            rk = r.get("Uvrstitev", "")
            pid = r.get("Parcelna št. in K.O.", "—")
            area = r.get("Površina", "—")
            fit = r.get("Možnost umestitve hiše", "—")
            s2 = r.get("2D-ocena", "—")
            s3 = r.get("3D-ocena", "—")
            lines.append(f"- **#{rk} · {pid}** — površina {area}, umestitev hiše: **{fit}**, 2D: `{s2}`, 3D: `{s3}`.")
        if final_rep.get("justifications"):
            lines.append("")
            for j in final_rep["justifications"][:3]:
                j_txt = str(j.get("text_sl") or j) if isinstance(j, dict) else str(j)
                lines.append(f"- {j_txt}")
    elif zelena_count > 0:
        # Clear non-contradictory explanation when legal ZELENA parcels exist, but 0 pass strict size/house-fit filter
        lines.append(
            f"**{zelena_count} {'parcela je pravno ZELENA' if zelena_count == 1 else ('parceli sta pravno ZELENI' if zelena_count == 2 else 'parcele so pravno ZELENE')} po OPN**, "
            f"vendar nobena ne izpolnjuje hkrati vseh strogih zahtev ({req_line})."
        )
        lines.append("")
        lines.append(f"#### 🟢 Pregled vseh {len(zelena_recs)} pravno ZELENIH parcel in natančni razlogi izločitve iz filtra")
        for zr in zelena_recs[:10]:
            pnum = str(zr.get("parcel_number") or "—")
            ko_d = str(zr.get("ko_display") or "").strip()
            if not ko_d:
                ko_n = str(zr.get("ko_name") or "").strip()
                ko_c = str(zr.get("ko_code") or "").strip()
                ko_d = ko_n if (ko_n and ko_n != "Ni podatka") else (f"K.O. {ko_c}" if (ko_c and ko_c != "Ni podatka") else "Ni podatka")
            ko_lbl = f"Parc. št. **{pnum}** ({ko_d if ko_d.startswith('K.O.') else 'K.O. ' + ko_d})" if ko_d != "Ni podatka" else f"Parc. št. **{pnum}**"
            a_tot = float(zr.get("total_area_m2") or 0.0)
            a_use = float(zr.get("usable_area_m2") or 0.0)
            sl_v = zr.get("mean_slope_deg")
            sl_str = f", naklon {float(sl_v):.1f}°" if sl_v is not None else ""
            rsns: list[str] = [str(x) for x in (zr.get("requirement_failures_sl") or []) if x]
            bld = zr.get("buildability") or {}
            nf_rsn = str(bld.get("non_fit_reason_sl") or "").strip()
            if nf_rsn and nf_rsn not in rsns:
                rsns.append(nf_rsn)
            if not rsns:
                ex_r = excl_lookup.get(str(zr.get("name") or ""), "").strip()
                if ex_r:
                    rsns.append(ex_r)
            rsn_txt = "; ".join(rsns) if rsns else "Ne izpolnjuje kombinacije zahtevane površine in tlorisa/odmikov hiše."
            lines.append(f"- {ko_lbl} — površina **{a_tot:,.0f} m²** (uporabna **{a_use:,.0f} m²**{sl_str}) · *Razlog:* {rsn_txt}")
    else:
        lines.append(
            "Na naloženem naboru katastrskih parcel **nobena parcela ni pravno ZELENA po OPN** "
            "(vse so v razredih RUMENA, RDEČA ali SIVA). Razširite območje iskanja ali preverite razloge izključitve v tabeli spodaj."
        )

    lines.extend(
        [
            "",
            "#### Predlagani naslednji koraki",
            f"- Odprite **Zavihek 5 → 🏡 Primerjava parcel** za podroben pregled vseh {cr.get('n_loaded', 0)} parcel, prilagoditev filtra ali vnos nakupnih cen za **{place}**.",
            f"- *»Na najprimernejših predlaganih parcelah postavi enako hišo (12 × 10 m, 2 etaži, odmik 4 m) in izvedi 3D prerazvrstitev (Rang 2D vs. Rang 3D).«*",
            "",
            f"> *Opomba:* {INFORMATIVE_DISCLAIMER_SL}",
        ]
    )
    return "\n".join(lines)


def _generate_local_geonaselje_reply(
    route: dict[str, Any],
    bundle: dict[str, Any] | None,
    *,
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_result: dict[str, Any] | None = None,
    sensitivity_result: dict[str, Any] | None = None,
    benchmark_result: dict[str, Any] | None = None,
    topology_result: dict[str, Any] | None = None,
    parcel_result: dict[str, Any] | None = None,
    cadastral_result: dict[str, Any] | None = None,
    cityjson_export: dict[str, Any] | None = None,
    module_note: str = "",
    app_mode: str = "compliant",
    blocked_by_mode1: bool = False,
    is_followup: bool = False,
) -> str:
    """Clean, structured Slovenian urban-planning report when Gemini API key is not configured."""
    action = str(route.get("action") or "chat_qa")

    if action in ("compare_cadastral_parcels", "rerank_parcels_3d"):
        return _format_cadastral_action_reply_sl(
            cadastral_result,
            route,
            bundle,
            mcda_result=mcda_result,
            opn_result=opn_result,
        )

    if action in ("compare_parcels", "check_house_fit", "optimize_house_orientation", "compare_slope_vs_flat"):
        return _format_parcel_action_reply_sl(action, parcel_result, route, bundle)

    if blocked_by_mode1:
        place_b = (bundle or {}).get("master_grid", {}).get("municipality_label", "izbrano območje")
        perm_r = (mcda_result or {}).get("permissibility_result") or {}
        has_opn = bool(perm_r.get("has_official_opn", False))
        excl_rows = [
            f"- **{b['label_sl']}:** {b['area_ha']:.1f} ha ({b['pct_aoi']:.1f} %)"
            for b in ((mcda_result or {}).get("exclusion_breakdown") or [])
            if b.get("enabled") and float(b.get("area_ha", 0.0)) > 0
        ]
        lines = [
            f"### 🚫 Generiranje 3D zasnove naselja je blokirano ({place_b})",
            "**Aktivni način delovanja:** 🏗️ *Načrtovanje v skladu s prostorskimi akti (Način 1)*.",
            "",
            f"> {module_note or 'Na izbranem območju glede na preverjene prostorske pogoje in zahteve ni bilo mogoče določiti ustrezne lokacije za načrtovano stanovanjsko naselje.'}",
            "",
            "#### Pravni in prostorski razlogi zavrnitve",
        ]
        if not has_opn:
            lines.append(
                "- **Manjkajoči uradni občinski OPN:** Celotno območje je označeno kot **SIVA (nepreverjeni podatki)**. "
                "Informativni proxy OPN se v Načinu 1 **ne sme** uporabljati kot pravna potrditev dopustnosti gradnje."
            )
        if excl_rows:
            lines.extend(excl_rows[:6])
        else:
            lines.append("- Nobeno povezano območje ne spada v kategorijo **ZELENA** (preverjeno dopustno za izbrano tipologijo).")
        lines.extend(
            [
                "",
                "#### Kako nadaljevati?",
                "- Naložite uradni občinski OPN (GeoJSON / GPKG / ZIP) s portala **pis.eprostor.gov.si/pis/prenos-podatkov**.",
                "- V zavihku **3. MCDA** preverite karto *Dopustnost stanovanjske gradnje* ali preizkusite drugo tipologijo stavb (`A`, `B`, `C`).",
                "- Če želite izvesti **raziskovalni (hipotetični) scenarij** ne glede na veljavni OPN, preklopite na **🔍 Način 2: Vrednotenje smiselnosti OPN**.",
            ]
        )
        return "\n".join(lines)

    if action == "ask_clarification":
        return (
            "### Katero območje v Sloveniji želite analizirati?\n"
            "Za natančno prostorsko analizo v sistemu **D96/TM (EPSG:3794)** mi prosim sporočite izbrano občino ali kraj. "
            "Izberite eno izmed spodnjih možnosti ali vpišite poljubno slovensko občino:\n\n"
            "- **Šempeter–Vrtojba** *(Goriška — položna, močno osončena dolina, visoka podrobnost)*\n"
            "- **Ravne na Koroškem** *(Mežiška dolina — razgiban relief, reka Meža, izraziti nakloni)*\n"
            "- **Celotna občina po izbiri** *(npr. »Analiziraj celotno občino Ajdovščina« ali »Poišči najboljše lokacije v Kranju«)*"
        )

    if not isinstance(bundle, dict) or not bundle.get("master_grid"):
        return (
            "### Dobrodošli v GeoNaselje 3D\n"
            "Izberite občino v levem meniju (npr. **Šempeter–Vrtojba** ali **Ravne na Koroškem**) "
            "ali vnesite poljubno vprašanje o lokaciji v Sloveniji, pa bom samodejno pripravil "
            "enotno metrično mrežo v **D96/TM (EPSG:3794)** z vsemi prostorskimi dejavniki, MCDA analizo, primerjavo z OPN in 3D zasnovo naselja."
        )

    mg = bundle["master_grid"]
    st = bundle.get("stats") or {}
    place = mg.get("municipality_label", "Izbrano območje")
    geo_ctx = "" if is_followup else _geographic_context_sl(place, mg, st)
    caveats = [] if is_followup else _methodological_caveats_sl(bundle, mcda_result=mcda_result, opn_result=opn_result)

    if action == "export_cityjson" and isinstance(cityjson_export, dict):
        v = cityjson_export.get("validation") or {}
        stat_line = (
            f"✅ **Veljaven CityJSON v2.0** (`EPSG:3794`, `scale = 0.001 m`)"
            if v.get("is_valid")
            else f"⚠️ Opozorilo validacije: {'; '.join(v.get('errors') or [])}"
        )
        return (
            f"### Izvoz 3D modela v standard CityJSON v2.0: {place}\n"
            f"{stat_line}\n\n"
            f"- **Datoteka:** `{cityjson_export.get('filename', 'geonaselje.city.json')}` (**{cityjson_export.get('lod_level', 'LoD 2')}**, Zasnova **{cityjson_export.get('concept_key', 'A')}**)\n"
            f"- **Vsebina:** **{v.get('n_city_objects', 0)}** objektov (**{v.get('n_buildings', 0)}** stavb), "
            f"**{v.get('n_vertices', 0)}** kvantiziranih oglišč, **{v.get('n_semantic_surfaces', 0)}** semantičnih ploskev (`GroundSurface`, `WallSurface`, `RoofSurface`).\n"
            f"- Datoteko lahko neposredno odprete v **[ninja.cityjson.org](https://ninja.cityjson.org/)** ali v **QGIS (CityJSON Loader)**.\n\n"
            "#### Predlagani naslednji koraki\n"
            "- *»Primerjaj vseh 5 lokacij v 3D«*\n"
            "- *»Zaženi topološko kontrolo 3D naselja«*"
        )

    if action == "sensitivity_mcda" and isinstance(sensitivity_result, dict):
        top_crit = sensitivity_result.get("most_influential_criterion") or "—"
        if isinstance(top_crit, dict):
            top_crit = top_crit.get("label_sl") or top_crit.get("criterion") or "—"
        stab_pct = float(sensitivity_result.get("top1_stability_pct", 0.0))
        n_runs = int(sensitivity_result.get("n_scenarios", 18))
        c5_rng = sensitivity_result.get("class5_area_range_ha") or (0.0, 0.0)
        c5_min = float(c5_rng[0]) if len(c5_rng) >= 1 else 0.0
        c5_max = float(c5_rng[1]) if len(c5_rng) >= 2 else c5_min
        return (
            f"### Analiza občutljivosti MCDA (OAT ±20 % + scenariji): {place}\n"
            f"Testiranih je bilo **{n_runs}** scenarijev (enoatributne spremembe ±20 % za vseh 7 kriterijev ter 4 urbanistični scenariji):\n\n"
            f"- **Stabilnost zmagovalca (#1):** **{stab_pct:.1f} %** scenarijev ohranja isto kandidatno lokacijo na 1. mestu.\n"
            f"- **Najbolj vpliven kriterij:** **{top_crit}**.\n"
            f"- **Razpon površin Razreda 5 (≥ 80):** od **{c5_min:.1f} ha** do **{c5_max:.1f} ha**.\n\n"
            "Podrobni graf stabilnosti rangov in Tornado graf sta prikazana spodaj.\n\n"
            "#### Predlagani naslednji koraki\n"
            "- *»Primerjaj vseh 5 lokacij v 3D in preveri, ali je #1 še vedno najboljša«*\n"
            "- *»Primerjaj rezultate z občinskim prostorskim načrtom (OPN)«*"
        )

    if action == "topological_check" and isinstance(topology_result, dict):
        tr = topology_result
        rs = tr.get("rule_summary") or {}
        rule_lines = [
            f"- {'✅' if info['passed'] else '❌'} **{info['label_sl']}:** "
            + ("vse stavbe skladne" if info["passed"] else f"**{info['fail_count']}** kršitev")
            for info in rs.values()
        ]
        return (
            f"### Topološka kontrola 3D zasnove (5 pravil): {place}\n"
            f"Preverjenih je bilo **{tr.get('total_buildings', 0)}** predlaganih stavb — "
            f"skladnost: **{tr.get('valid_count', 0)} / {tr.get('total_buildings', 0)} ({tr.get('pass_rate_pct', 100.0):.1f} %)**.\n\n"
            + "\n".join(rule_lines)
            + "\n\n"
            "#### Predlagani naslednji koraki\n"
            "- *»Izvozi 3D model v CityJSON v2.0«*\n"
            "- *»Primerjaj vseh 5 lokacij v 3D«*"
        )

    if action == "benchmark_top5_3d" and isinstance(benchmark_result, dict):
        br = benchmark_result
        lines = [
            f"### 3D primerjava vseh Top 5 lokacij (2D MCDA vs. 3D realnost): {place}",
            br.get("benchmark_summary_sl", ""),
            "",
            "Podrobna primerjalna tabela in grafa (2D vs. 3D ocena ter izkopi/nasipi in osončenost) sta prikazana spodaj.",
            "",
            "#### Predlagani naslednji koraki",
            "- *»Izvozi 3D model v CityJSON v2.0«*",
            "- *»Zaženi topološko kontrolo 3D naselja«*",
        ]
        return "\n".join(lines)

    if action == "generate_map":
        mtype_lbl = "skladnosti z OPN" if route.get("map_type") == "opn" else "primernosti prostora (MCDA)"
        return (
            f"### Kartografski izpis (300 DPI) pripravljen: {place}\n"
            f"Izdelana sta tiskana karta **{mtype_lbl}** v ločljivosti **300 DPI** z mrežo **D96/TM (EPSG:3794)**, "
            f"merilno skalo, severnico in legendo. Datoteki **PNG** in **PDF** lahko prenesete neposredno spodaj.\n\n"
            "#### Predlagani naslednji koraki\n"
            "- *»Primerjaj rezultate z občinskim prostorskim načrtom (OPN)«*\n"
            "- *»Izdelaj 3D zasnovo naselja za kandidatno območje #1«*"
        )

    if isinstance(model_3d_result, dict) and model_3d_result.get("eval") and action == "model_3d":
        gen_b = model_3d_result["gen"]
        ev_b = model_3d_result["eval"]
        season_lbl = SEASON_SPECS.get(ev_b.get("season", "winter"), {}).get("label_sl", "Zima")
        lod_lbl = model_3d_result.get("lod_level", "LoD 2")
        topo_rep = model_3d_result.get("topology_report") or topology_result
        topo_line = (
            f"- **Topološka kontrola (5 pravil):** **{topo_rep['valid_count']}/{topo_rep['total_buildings']}** stavb skladnih (**{topo_rep['pass_rate_pct']:.1f} %**)."
            if isinstance(topo_rep, dict)
            else ""
        )
        lines = [
            f"### 3D zasnova stanovanjskega naselja ({lod_lbl}) in primerjava 3 zasnov: {place}",
            *([geo_ctx, ""] if geo_ctx else [""]),
            (
                f"Na območju **{gen_b['site_label']}** (**{gen_b['site_area_ha']:.2f} ha**, D96/TM) "
                f"so bile izdelane in ovrednotene tri urbanistične zasnove pri sončnem kotu za **{season_lbl}**:"
            ),
            "",
        ]
        for ck in ("A", "B", "C"):
            e = ev_b["evaluations"][ck]
            cut_m3 = float(e.get("cut_m3", 0.0))
            fill_m3 = float(e.get("fill_m3", 0.0))
            net_m3 = float(e.get("net_balance_m3", cut_m3 - fill_m3))
            lines.append(
                f"- **{e['name_sl']}:** **{e['n_units']}/{e.get('target_units', e['n_units'])}** stanovanj "
                f"({e.get('total_parking_spaces', 0)} PM, BTP **{e['total_btp_m2']:.0f} m²**), "
                f"FZ **{e['fz']:.3f}**, FI **{e['fi']:.2f}**, FZP **{e['fzp_pct']:.1f} %**, "
                f"sonce **{e.get('daily_sun_hours', e['direct_sun_hours']):.1f} h/dan** (**{e.get('daily_unshaded_pct', e['unshaded_pct']):.1f} %**), "
                f"izkop **{cut_m3:.0f} m³**, nasip **{fill_m3:.0f} m³** (bilanca **{net_m3:+.0f} m³**), "
                f"skupna ocena **{e['composite_score']:.1f} / 100**."
            )
        if topo_line:
            lines.extend(["", topo_line])
        lines.extend(
            [
                "",
                "#### Urbanistično priporočilo",
                ev_b["recommended_reason_sl"],
                "",
                "#### Naslednji koraki",
                "- *»Primerjaj vseh 5 lokacij v 3D«*",
                "- *»Zaženi topološko kontrolo 3D naselja«*",
                "- *»Izvozi 3D model v CityJSON v2.0«*",
            ]
        )
        return "\n".join(lines)

    if isinstance(opn_result, dict) and opn_result.get("metrics") and action == "compare_opn":
        m = opn_result["metrics"]
        causes = [c for c in (opn_result.get("conflict_causes") or []) if c["area_ha"] > 0]
        causes_str = ", ".join(f"{c['vzrok']} ({c['area_ha']:.1f} ha)" for c in causes[:3]) or "ni izrazitih konfliktov"
        pots = opn_result.get("top_potential_zones") or []

        lines = [
            f"### Primerjava skladnosti in odstopanj z OPN: {place}",
            *([geo_ctx, ""] if geo_ctx else [""]),
            "#### Ključni kazalniki skladnosti (D96/TM)",
            (
                f"- **Skladno (OPN + Model):** **{m['concordant_ha']:.1f} ha** — model potrjuje "
                f"**{m['opn_validated_pct']:.1f} %** stanovanjskih površin OPN, "
                f"**{m['model_covered_by_opn_pct']:.1f} %** primernih površin modela pa je že v OPN "
                f"(indeks prekrivanja IoU: **{m['jaccard_iou_pct']:.1f} %**)."
            ),
            f"- **Neizkoriščen potencial:** **{m['potential_ha']:.1f} ha** primernih površin zunaj stanovanjskih con OPN.",
            f"- **Konflikti / odstopanja:** **{m['conflict_ha']:.1f} ha** (glavni vzroki: {causes_str}).",
        ]
        if pots:
            lines.append("")
            lines.append("#### Izstopajoča območja neizkoriščenega potenciala")
            for p in pots[:3]:
                lines.append(f"- **{p['label']}:** **{p['area_ha']:.2f} ha**, povprečna ocena **{p['mean_score']:.1f} / 100**.")
        if isinstance(mcda_result, dict):
            excl_opn = [
                b for b in (mcda_result.get("exclusion_breakdown") or [])
                if b.get("enabled", True) and float(b.get("area_ha", 0) or 0) > 0
            ]
            if excl_opn:
                lines.append("")
                lines.append("#### Glavne zaznane prostorske in pravne omejitve")
                for ex_row in excl_opn[:5]:
                    src_t = f" *({ex_row['source_type_sl']})*" if ex_row.get("source_type_sl") else ""
                    lines.append(
                        f"- **{ex_row['label_sl']}:** **{float(ex_row['area_ha']):.1f} ha** ({float(ex_row.get('pct_aoi', 0.0)):.1f} % območja){src_t}"
                    )
        if caveats:
            lines.extend(
                [
                    "",
                    "#### Metodološke opombe in urbanistična presoja",
                    *[f"- {cv}" for cv in caveats],
                    "- Odstopanja so pričakovana, saj OPN upošteva tudi **varstvo najboljših kmetijskih zemljišč (K1)**, **lastništvo**, **Naturo 2000**, kulturno dediščino in dolgoročno strategijo občine.",
                ]
            )
        lines.extend(
            [
                "",
                "#### Naslednji koraki",
                "- *»Pripravi 300 DPI PDF karto skladnosti z OPN za poročilo«*",
                "- *»Izdelaj 3D zasnovo naselja za kandidatno območje #1«*",
            ]
        )
        return "\n".join(ln for ln in lines if ln is not None)

    if isinstance(mcda_result, dict) and mcda_result.get("summary"):
        s = mcda_result["summary"]
        wpct = mcda_result["weights_pct"]
        weights_str = ", ".join(f"**{CRITERIA_META[k]['short_sl']}** {wpct[k]:.0f} %" for k in CRITERIA_KEYS)
        cands = mcda_result.get("candidate_sites") or []
        excl_active = [b for b in mcda_result.get("exclusion_breakdown", []) if b.get("enabled") and b["area_ha"] > 0]
        excl_str = ", ".join(f"{b['label_sl']} ({b['area_ha']:.1f} ha)" for b in excl_active[:4]) or "ni večjih izključitev"

        lines = [
            f"### Večkriterijska analiza primernosti (MCDA): {place}",
            *([geo_ctx, ""] if geo_ctx else [""]),
            "#### Povzetek prostorske ocene (D96/TM)",
            f"- **Uteži kriterijev:** {weights_str}.",
            f"- **Trde omejitve:** Izključenih **{s['excluded_ha']:.1f} ha** (**{s['excluded_pct']:.1f} %** območja) — glavni razlogi: {excl_str}.",
            (
                f"- **Primernost prostora:** Najprimernejše površine (Razred 5, ≥ 80) obsegajo **{s['class5_ha']:.1f} ha** "
                f"(**{s['class5_pct']:.1f} %**), zelo primerne (Razred 4, 65–80) pa **{s['class4_ha']:.1f} ha** "
                f"(**{s['class4_pct']:.1f} %**). Povprečna ocena neizključenega prostora je **{s['mean_score']:.1f} / 100**."
            ),
        ]

        if cands:
            lines.append("")
            lines.append("#### Izstopajoče lokacije (Top 3 — polna tabela vseh 5 območij je pod karto)")
            for c in cands[:3]:
                loc_h = c.get("location_hint") or ""
                loc_tag = f" ({loc_h})" if loc_h else ""
                f_sh = c.get("forest_share_pct")
                f_note = f", gozd **{f_sh:.0f} %**" if (f_sh is not None and f_sh >= 15.0) else ""
                lines.append(
                    f"- **Območje #{c['rank']}{loc_tag}:** **{c['area_ha']:.1f} ha**, ocena **{c['mean_score']:.1f} / 100** "
                    f"(naklon **{_fmt_num(c.get('mean_slope_deg'), 1, '°')}**, osončenost **{_fmt_num(c.get('mean_solar_index'), 0)}/100**, "
                    f"storitve **{_fmt_num(c.get('mean_dist_services_m'), 0, 'm')}**{f_note})."
                )
        else:
            lines.append("")
            lines.append("> Nobeno povezano območje ne presega minimalne površine; v zavihku **3. MCDA** lahko prilagodite uteži ali prag površine.")

        if caveats:
            lines.extend(["", "#### Metodološke opombe", *[f"- {cv}" for cv in caveats]])
        lines.extend(
            [
                "",
                "#### Predlagani naslednji koraki",
                "- *»Ponovi z izključitvijo gozdov«* (za izločitev gozdnatih pobočij)",
                "- *»Primerjaj rezultate z občinskim prostorskim načrtom (OPN)«*",
                "- *»Izdelaj 3D zasnovo naselja za območje #1«*",
            ]
        )
        return "\n".join(lines)

    # Standard Part 1 spatial factors report
    lines = [
        f"### Prostorska ocena območja: {place}",
        *([geo_ctx, ""] if geo_ctx else [""]),
        "#### Ključne prostorske ugotovitve (D96/TM)",
        (
            f"- **Relief in nakloni:** Višinski razpon **{_fmt_num(st.get('elev_min_m'), 0, 'm')}–{_fmt_num(st.get('elev_max_m'), 0, 'm')}** "
            f"(povpr. naklon **{_fmt_num(st.get('slope_mean_deg'), 1, '°')}**); **{_fmt_num(st.get('pct_buildable_slope_le12'), 1, '%')}** območja ima ugoden naklon ≤ 12°."
        ),
        (
            f"- **Osončenost:** Povprečni indeks **{_fmt_num(st.get('solar_mean'), 1)} / 100** "
            f"(**{_fmt_num(st.get('pct_high_solar_ge70'), 1, '%')}** dobro osončenih južnih leg)."
        ),
        (
            f"- **Infrastruktura (OSM):** **{st.get('osm_roads', 0)}** cestnih odsekov, **{st.get('osm_buildings', 0)}** stavb, "
            f"**{st.get('osm_services', 0)}** javnih storitev (mediana do cest **{_fmt_num(st.get('dist_roads_median_m'), 0, 'm')}**, "
            f"do storitev **{_fmt_num(st.get('dist_services_median_m'), 0, 'm')}**)."
        ),
        (
            f"- **Naravne omejitve:** Poplavno tveganje **{_fmt_num(st.get('pct_flood_risk_ge40'), 1, '%')}**, "
            f"plazljivost **{_fmt_num(st.get('pct_landslide_risk_ge40'), 1, '%')}**."
        ),
    ]
    if caveats:
        lines.extend(["", "#### Metodološke opombe", *[f"- {cv}" for cv in caveats]])
    lines.extend(
        [
            "",
            "#### Predlagani naslednji koraki",
            "- *»Poišči najboljše lokacije za novo stanovanjsko naselje (MCDA)«*",
            "- *»Ponovi z večjim poudarkom na osončenosti in brez gozdov«*",
        ]
    )

    if module_note:
        lines.extend(["", f"> **Opomba:** {module_note}"])

    return "\n".join(lines)


_TYPOLOGY_DISPLAY_SL: dict[str, str] = {
    "A": "Tip A — Enodružinske / prostostoječe hiše",
    "B": "Tip B — Vrstne hiše",
    "C": "Tip C — Vila bloki / manjši večstanovanjski objekti",
}


_VALID_SENTENCE_ENDINGS = (".", "!", "?", ":", ")")


def _is_line_truncated(line: str) -> bool:
    """Return True if a single non-empty Markdown line appears cut off mid-sentence or has unclosed bold ``**``."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.count("**") % 2 == 1:
        return True
    # Complete Markdown table rows are valid
    if stripped.startswith("|") and stripped.endswith("|"):
        return False
    # Strip trailing formatting quotes/asterisks/backticks to inspect actual punctuation
    tail = stripped.rstrip(" \t\r\n*_`\"»'")
    if not tail:
        return True
    return tail[-1] not in _VALID_SENTENCE_ENDINGS


def _is_narrative_incomplete(
    text: str,
    *,
    min_len: int = 180,
    finish_reason: str | None = None,
) -> bool:
    """Detect empty, overly short, MAX_TOKENS-cut, unclosed-bold, or mid-sentence truncated Gemini narratives."""
    if str(finish_reason or "").strip().upper() == "MAX_TOKENS":
        return True
    s = (text or "").strip()
    if len(s) < min_len:
        return True
    if s.count("**") % 2 == 1:
        return True
    non_empty_lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not non_empty_lines:
        return True
    return _is_line_truncated(non_empty_lines[-1])


def _sanitize_truncated_markdown(text: str) -> str:
    """Final safeguard: strip trailing truncated bullet/line and balance unclosed ``**`` so broken Markdown never renders."""
    s = (text or "").strip()
    if not s:
        return ""

    lines = s.splitlines()
    # Drop trailing empty lines
    while lines and not lines[-1].strip():
        lines.pop()

    # Strip trailing incomplete line(s) (e.g. '2. **Omej analizo na območje v polmeru 2 km okoli')
    # as long as we keep substantive content above it.
    while len(lines) > 1 and _is_line_truncated(lines[-1]):
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()

    # Drop any orphaned Markdown heading left at the very end after removing an incomplete bullet
    while len(lines) > 1 and lines[-1].strip().startswith("#"):
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()

    # Ensure every remaining line has balanced bold markers (**)
    fixed_lines: list[str] = []
    for ln in lines:
        if ln.count("**") % 2 == 1:
            # Remove the last dangling '**' marker cleanly rather than leaving broken bold across paragraphs
            idx = ln.rfind("**")
            ln = ln[:idx] + ln[idx + 2 :]
        fixed_lines.append(ln)

    cleaned = "\n".join(fixed_lines).strip()
    # Final global check in case of multi-line bold span
    if cleaned.count("**") % 2 == 1:
        idx = cleaned.rfind("**")
        cleaned = (cleaned[:idx] + cleaned[idx + 2 :]).strip()
    return cleaned


def generate_geonaselje_reply(
    message: str,
    route: dict[str, Any],
    *,
    bundle: dict[str, Any] | None = None,
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_result: dict[str, Any] | None = None,
    sensitivity_result: dict[str, Any] | None = None,
    benchmark_result: dict[str, Any] | None = None,
    topology_result: dict[str, Any] | None = None,
    parcel_result: dict[str, Any] | None = None,
    cadastral_result: dict[str, Any] | None = None,
    cityjson_export: dict[str, Any] | None = None,
    module_note: str = "",
    app_mode: str = "compliant",
    blocked_by_mode1: bool = False,
    is_followup: bool = False,
    history: list[dict[str, Any]] | None = None,
    free_api_key: str | None = None,
    paid_api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    """Generate a crisp urban-planning narrative via Gemini (Free->Paid failover) or clean local report.

    When ``is_followup=True``, strictly instructs Gemini (and local fallback) to answer ONLY the user's
    new follow-up question concisely without repeating geographic context or methodological boilerplate.
    """
    # Short-circuit Mode 1 legal/spatial refusals & deterministic parcel/export/check actions so numbers are 100% exact
    if blocked_by_mode1 or route.get("action") in (
        "ask_clarification",
        "generate_map",
        "export_cityjson",
        "topological_check",
        "sensitivity_mcda",
        "benchmark_top5_3d",
        "compare_cadastral_parcels",
        "rerank_parcels_3d",
        "compare_parcels",
        "check_house_fit",
        "optimize_house_orientation",
        "compare_slope_vs_flat",
    ):
        return {
            "reply_md": _generate_local_geonaselje_reply(
                route,
                bundle,
                mcda_result=mcda_result,
                opn_result=opn_result,
                model_3d_result=model_3d_result,
                sensitivity_result=sensitivity_result,
                benchmark_result=benchmark_result,
                topology_result=topology_result,
                parcel_result=parcel_result,
                cadastral_result=cadastral_result,
                cityjson_export=cityjson_export,
                module_note=module_note,
                app_mode=app_mode,
                blocked_by_mode1=blocked_by_mode1,
                is_followup=is_followup,
            ),
            "used_model": "GeoNaselje 3D Pravna kontrola (Način 1)" if blocked_by_mode1 else "GeoNaselje 3D Usmerjevalnik",
            "api_tier": None,
            "failover_note": "",
            "action": route.get("action", "chat_qa"),
            "focus_layer": route.get("focus_layer", "solar_index"),
            "blocked_by_mode1": blocked_by_mode1,
        }

    keys = get_gemini_api_keys(free_key=free_api_key, paid_key=paid_api_key)
    if not (keys["has_free"] or keys["has_paid"]):
        return {
            "reply_md": _generate_local_geonaselje_reply(
                route,
                bundle,
                mcda_result=mcda_result,
                opn_result=opn_result,
                model_3d_result=model_3d_result,
                sensitivity_result=sensitivity_result,
                benchmark_result=benchmark_result,
                topology_result=topology_result,
                parcel_result=parcel_result,
                cityjson_export=cityjson_export,
                module_note=module_note,
                app_mode=app_mode,
                blocked_by_mode1=blocked_by_mode1,
                is_followup=is_followup,
            ),
            "used_model": "Lokalni analizator (brez API ključa)",
            "api_tier": None,
            "failover_note": "",
            "action": route.get("action", "chat_qa"),
            "focus_layer": route.get("focus_layer", "solar_index"),
            "blocked_by_mode1": False,
        }

    ctx_text = _build_bundle_context_text(
        bundle,
        mcda_result=mcda_result,
        opn_result=opn_result,
        model_3d_result=model_3d_result,
    )
    mode_banner = (
        "AKTIVNI NAČIN DELOVANJA: Način 2 — Vrednotenje smiselnosti OPN (raziskovalni/hipotetični scenarij)."
        if app_mode == "evaluate_opn"
        else "AKTIVNI NAČIN DELOVANJA: Način 1 — Načrtovanje v skladu s prostorskimi akti (upoštevaj le preverjene uradne sloje in ZELENE površine)."
    )
    eff_typo = str(
        route.get("building_typology")
        or (mcda_result or {}).get("building_typology")
        or "A"
    ).strip().upper()
    typo_lbl = _TYPOLOGY_DISPLAY_SL.get(eff_typo, f"Tip {eff_typo}")
    req_units = route.get("target_units")
    typo_banner = f"OVREDNOTENA TIPOLOGIJA STAVB: {typo_lbl}"
    if req_units is not None:
        typo_banner += f" · Ciljno število enot: {int(req_units)} enot"
    typo_banner += " (v poročilu izrecno navedi, da je bila analiza izvedena za točno to tipologijo"
    if req_units is not None:
        typo_banner += f" in cilj {int(req_units)} enot, ter predlagaj generiranje 3D zasnove na lokaciji #1)."
    else:
        typo_banner += ")."

    note_block = f"\nDodatna opomba sistema: {module_note}" if module_note else ""
    recent_hist = ""
    if history:
        recent_hist = "\n".join(
            f"{m.get('role', 'user')}: {str(m.get('content') or '')[:260]}"
            for m in history[-4:]
        )

    sys_prompt = _GEONASELJE_FOLLOWUP_PROMPT if is_followup else _GEONASELJE_NARRATIVE_PROMPT
    if is_followup:
        closing_directive = (
            "NADALJEVALNO VPRAŠANJE: Odgovori neposredno, jedrnato in zaključeno IZKLJUČNO na novo vprašanje uporabnika. "
            "NE ponavljaj geografskega konteksta občine, višinskega razpona, seznama virov podatkov ali dolgih metodoloških opozoril, "
            "ki so že bila prikazana v prvem odgovoru!"
        )
    else:
        closing_directive = (
            "Pripravi celovito, jedrnato in stavčno zaključeno strokovno urbanistično-geodetsko poročilo v slovenščini "
            "(zaključi vse stavke, alineje in oznake **bold**)."
        )

    user_prompt = (
        f"{mode_banner}\n"
        f"{typo_banner}\n\n"
        f"Vprašanje uporabnika: {message}\n\n"
        f"Izmerjeni prostorski podatki (D96/TM):\n{ctx_text}{note_block}\n\n"
        f"Nedavni pogovor:\n{recent_hist or 'Ni predhodnih sporočil.'}\n\n"
        f"{closing_directive}"
    )

    payload = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.35,
            "maxOutputTokens": 8192,
        },
    }

    min_expected_len = 90 if is_followup else 180
    try:
        res = _call_gemini_with_failover(
            payload,
            free_api_key=free_api_key,
            paid_api_key=paid_api_key,
            model=model,
            timeout=35,
        )
        reply_txt = str(res.get("text") or "").strip()
        first_incomplete = _is_narrative_incomplete(
            reply_txt,
            min_len=min_expected_len,
            finish_reason=res.get("finish_reason"),
        )
        if first_incomplete:
            retry_payload = {
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": user_prompt
                                + "\n\nPOMEMBNO: Prejšnji odgovor je bil prekinjen sredi stavka ali je imel nezaprte oznake **. "
                                "Vrni nekoliko bolj zgoščeno, vendar POPOLNO in stavčno zaključeno interpretacijo v slovenščini "
                                "(največ 2–3 kratke točke pod naslednjimi koraki, vsak stavek zaključen s piko, vse oznake ** zaprte)."
                            }
                        ],
                    }
                ],
                "generationConfig": {
                    "temperature": 0.3,
                    "maxOutputTokens": 10240,
                },
            }
            try:
                res2 = _call_gemini_with_failover(
                    retry_payload,
                    free_api_key=free_api_key,
                    paid_api_key=paid_api_key,
                    model=model,
                    timeout=35,
                )
                cand_txt = str(res2.get("text") or "").strip()
                cand_incomplete = _is_narrative_incomplete(
                    cand_txt,
                    min_len=min_expected_len,
                    finish_reason=res2.get("finish_reason"),
                )
                if (not cand_incomplete) or (len(cand_txt) >= len(reply_txt)):
                    res = res2
                    reply_txt = cand_txt
            except Exception:
                pass

        # Final safeguard: strip any trailing incomplete bullet/line and balance unclosed '**'
        reply_txt = _sanitize_truncated_markdown(reply_txt)

        if len(reply_txt) < (70 if is_followup else 120):
            reply_txt = _generate_local_geonaselje_reply(
                route,
                bundle,
                mcda_result=mcda_result,
                opn_result=opn_result,
                model_3d_result=model_3d_result,
                sensitivity_result=sensitivity_result,
                benchmark_result=benchmark_result,
                topology_result=topology_result,
                cityjson_export=cityjson_export,
                module_note=module_note,
                app_mode=app_mode,
                blocked_by_mode1=blocked_by_mode1,
                is_followup=is_followup,
            )

        return {
            "reply_md": reply_txt,
            "used_model": res["used_model"],
            "api_tier": res["api_tier"],
            "failover_note": res.get("failover_note_sl") or "",
            "action": route.get("action", "chat_qa"),
            "focus_layer": route.get("focus_layer", "solar_index"),
            "blocked_by_mode1": False,
        }
    except Exception:
        return {
            "reply_md": _generate_local_geonaselje_reply(
                route,
                bundle,
                mcda_result=mcda_result,
                opn_result=opn_result,
                model_3d_result=model_3d_result,
                module_note=module_note,
                app_mode=app_mode,
                blocked_by_mode1=blocked_by_mode1,
                is_followup=is_followup,
            ),
            "used_model": "Lokalni analizator (API nedosegljiv)",
            "api_tier": None,
            "failover_note": "Gemini API trenutno ni dosegljiv → uporabljen lokalni povzetek.",
            "action": route.get("action", "chat_qa"),
            "focus_layer": route.get("focus_layer", "solar_index"),
            "blocked_by_mode1": False,
        }


def is_duplicate_consecutive_prompt(
    prompt: str,
    messages: list[dict[str, Any]] | None = None,
    last_prompt: str = "",
    last_ts: float = 0.0,
    now_ts: float | None = None,
    window_s: float = 3.0,
) -> bool:
    """Detect rapid accidental double-clicks ONLY when the prior identical prompt completed with an assistant reply.

    Never blocks re-running a prompt if the previous attempt was interrupted (e.g. user changed a map layer
    while AI was running) or produced no non-empty assistant answer, or if >= ``window_s`` (default 3.0 s) elapsed.
    """
    import time as _time

    norm_p = " ".join(str(prompt or "").strip().lower().split())
    if not norm_p:
        return True

    msgs = list(messages or [])
    if len(msgs) < 2:
        return False

    # Previous turn MUST have completed with a non-empty assistant reply directly after the identical user prompt
    last_msg = msgs[-1]
    prev_msg = msgs[-2]
    if last_msg.get("role") != "assistant" or prev_msg.get("role") != "user":
        return False
    if not str(last_msg.get("content") or "").strip():
        return False

    prev_u = " ".join(str(prev_msg.get("content") or "").strip().lower().split())
    if prev_u != norm_p:
        return False

    # Must also be within the short accidental double-click window (< 3.0 s)
    cur_ts = float(_time.monotonic() if now_ts is None else now_ts)
    norm_last = " ".join(str(last_prompt or "").strip().lower().split())
    if not norm_last or norm_last != norm_p:
        return False
    if float(last_ts or 0.0) <= 0.0:
        return False
    return (cur_ts - float(last_ts)) < float(window_s)


