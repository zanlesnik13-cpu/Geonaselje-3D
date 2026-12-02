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

from mcda_primernost import (
    CRITERIA_KEYS,
    CRITERIA_META,
    DEFAULT_CONSTRAINTS,
    DEFAULT_WEIGHTS,
    MCDA_PRESETS,
    run_mcda_analysis,
)
from model_3d import SEASON_SPECS, evaluate_settlement_concepts, generate_settlement_concepts
from opn_primerjava import run_opn_comparison
from prostorski_podatki import (
    MUNICIPALITY_PROFILES,
    SLOVENIA_PRESETS,
    SPATIAL_LAYER_SPECS,
    geocode_slovenia_place,
    load_all_spatial_factors,
    match_municipality_profile,
    match_slovenia_preset,
)

# ---------------------------------------------------------------------------
# Gemini Model Priority Chain & Constants (Preserved 100%)
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_MODEL: str = "gemini-4-hydrogen"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)
GEMINI_MODELS_LIST_URL: str = "https://generativelanguage.googleapis.com/v1beta/models"

GEMINI_MODEL_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-4-hydrogen",
        "label_sl": "4 Hydrogen (Privzeto)",
        "label_en": "4 Hydrogen (Default)",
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
    if sel == "gemini-4-hydrogen":
        return ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
    if sel == "gemini-3.8-flash":
        return ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"]
    if sel == "gemini-3.6-flash":
        return ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-hydrogen"]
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
    "compare_opn",
    "model_3d",
    "chat_qa",
)

_GEONASELJE_ROUTER_PROMPT = """You are the intent router for **GeoNaselje 3D**, a Slovenian spatial-suitability and 3D residential neighborhood planning assistant operating in Slovenian D96/TM (EPSG:3794).

Analyze the user's message, conversation context, and currently loaded municipality (if any), and return ONLY a strict JSON object with these exact keys:
{
  "action": "load_spatial_factors" | "run_mcda" | "compare_opn" | "model_3d" | "chat_qa",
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
- "run_mcda": User asks for multi-criteria suitability analysis, finding the best locations for a new residential neighborhood, adjusting weights, or excluding forests/slopes and recalculating suitability (MCDA / večkriterijska analiza / primernost / najboljše lokacije / izključi gozdove).
- "compare_opn": User asks to compare results against municipal zoning (OPN / namenska raba prostora / stavbna zemljišča).
- "model_3d": User asks to generate a 3D neighborhood layout, buildings, parcels, or 3D visualization (3D zasnova naselja / 3D model / postavitev stavb).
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
    if any(k in norm_msg for k in ("izkljuci gozd", "izkljuciti gozd", "brez gozd", "ohrani gozd", "varstvo gozd", "preserve forest", "exclude forest")):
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

    # Detect weight emphasis cues ("večji poudarek na ...", "pomembna je ...", "prednost ...")
    has_emphasis = any(
        k in norm_msg
        for k in ("poudar", "pomembn", "utez", "prednost", "vecj", "fokus", "weight", "priorit", "focus", "more")
    )
    if has_emphasis:
        if any(k in norm_msg for k in ("osoncen", "sonc", "solar", "jug")):
            weights_override["solar"] = 32.0
        if any(k in norm_msg for k in ("poplav", "plaz", "varnost", "nevarn", "hazard", "flood")):
            weights_override["hazards"] = 30.0
        if any(k in norm_msg for k in ("storite", "storitv", "sola", "vrtec", "trgovin", "service")):
            weights_override["services"] = 30.0
        if any(k in norm_msg for k in ("cest", "promet", "dostop", "road")):
            weights_override["roads"] = 28.0
        if any(k in norm_msg for k in ("naklon", "ravn", "slope", "flat")):
            weights_override["slope"] = 30.0
        if any(k in norm_msg for k in ("komunal", "pozidav", "infrastruktur", "utilit")):
            weights_override["utilities"] = 25.0
        if any(k in norm_msg for k in ("gozd", "narav", "vegetac", "raba tal", "landcover")):
            weights_override["landcover"] = 25.0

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

    if any(k in norm for k in ("3d", "zasnov", "postavit", "parcel", "volumen", "vizualizacij", "vrstne his", "vila blok", "enodruzinsk", "izkop")):
        action = "model_3d"
    elif any(k in norm for k in ("opn", "namensk", "stavbn", "zoning", "primerj", "skladnost", "neizkoriscen", "konflikt")):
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

    include_mixed_cu = not any(k in norm for k in ("brez cu", "izkljuci cu", "brez centraln", "exclude cu"))
    m_thr = re.search(r"(?:prag|threshold)[^0-9]{0,12}(\d{2})", norm)
    suitability_threshold = float(m_thr.group(1)) if m_thr and 40 <= int(m_thr.group(1)) <= 90 else 65.0

    # Part 4 3D parameters
    m_cand = re.search(r"(?:kandidat|obmocj|lokacij)[^0-9]{0,8}#?([1-5])\b", norm)
    candidate_rank = int(m_cand.group(1)) if m_cand else 1

    preferred_concept: str | None = None
    if "zasnova c" in norm or ("vila blok" in norm and "zasnova a" not in norm and "vrstne" not in norm):
        preferred_concept = "C"
    elif "zasnova b" in norm or ("vrstne" in norm and "zasnova a" not in norm and "vila blok" not in norm):
        preferred_concept = "B"
    elif "zasnova a" in norm:
        preferred_concept = "A"

    season = "winter"
    if any(k in norm for k in ("polet", "junij", "summer")):
        season = "summer"
    elif any(k in norm for k in ("enakonoc", "pomlad", "jesen", "marec", "equinox")):
        season = "equinox"

    place_name = detected_place["name"] if detected_place else (active_label or "Šempeter–Vrtojba")
    return {
        "action": action,
        "place": detected_place,
        "place_name": place_name,
        "radius_m": radius_m,
        "focus_layer": focus_layer,
        "preset_name": preset_name,
        "weights_override": weights_override,
        "constraints_override": constraints_override,
        "suitability_threshold": suitability_threshold,
        "include_mixed_cu": include_mixed_cu,
        "candidate_rank": candidate_rank,
        "preferred_concept": preferred_concept,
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
            "weights_override": w_over,
            "constraints_override": c_over,
            "suitability_threshold": local_route["suitability_threshold"],
            "include_mixed_cu": local_route["include_mixed_cu"],
            "candidate_rank": local_route["candidate_rank"],
            "preferred_concept": local_route["preferred_concept"],
            "season": local_route["season"],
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
    opn_gdf: Any = None,
    uploaded_files: dict[str, tuple[str, bytes]] | None = None,
    default_radius_m: float = 2400.0,
    default_resolution_m: float | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Execute a routed GeoNaselje 3D action (Spatial factors, MCDA, OPN concordance, and/or 3D settlement design)."""
    action = str(route.get("action") or "chat_qa")
    place = route.get("place")

    if action == "chat_qa":
        return {
            "bundle": active_bundle,
            "mcda_result": active_mcda,
            "opn_result": active_opn,
            "model_3d_result": active_model_3d,
            "loaded_new": False,
            "ran_mcda": False,
            "ran_opn": False,
            "ran_model_3d": False,
            "action": action,
            "focus_layer": route.get("focus_layer", "solar_index"),
            "module_note": "",
        }

    # Reuse active_bundle if same municipality & radius are already loaded
    need_load = active_bundle is None
    if not need_load and place is not None:
        cur_name = str(active_bundle.get("master_grid", {}).get("municipality_label") or "")
        if _normalize_ascii(place["name"]) != _normalize_ascii(cur_name):
            need_load = True
    if not need_load and route.get("radius_m"):
        cur_rad = float(active_bundle.get("master_grid", {}).get("radius_m") or 0)
        if abs(cur_rad - float(route["radius_m"])) > 150.0:
            need_load = True

    bundle = active_bundle
    loaded_new = False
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
        rad = float(route.get("radius_m") or place.get("default_radius_m") or default_radius_m)
        bundle = load_all_spatial_factors(
            lat=float(place["lat"]),
            lon=float(place["lon"]),
            radius_m=rad,
            resolution_m=default_resolution_m,
            municipality_key=place.get("municipality_key"),
            place_label=place["name"],
            uploaded_files=uploaded_files,
            progress_cb=progress_cb,
        )
        loaded_new = True

    mcda_result = active_mcda if not loaded_new else None
    opn_result = active_opn if not loaded_new else None
    model_3d_result = active_model_3d if not loaded_new else None
    ran_mcda = False
    ran_opn = False
    ran_model_3d = False
    module_note = ""

    if action in {"run_mcda", "compare_opn", "model_3d"} and bundle is not None:
        if action == "run_mcda" or mcda_result is None:
            if progress_cb is not None:
                try:
                    progress_cb(0.84, "Izvajam večkriterijsko analizo primernosti (MCDA) in iskanje kandidatnih območij...")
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
                min_area_ha=1.0,
                min_score=70.0,
                top_n=5,
                preset_key=preset_key if not (route.get("weights_override") or route.get("constraints_override")) else "custom",
            )
            ran_mcda = True

    if action == "compare_opn" and bundle is not None and mcda_result is not None:
        if progress_cb is not None:
            try:
                progress_cb(0.95, "Izvajam primerjavo skladnosti in odstopanj z občinskim prostorskim načrtom (OPN)...")
            except Exception:
                pass
        opn_result = run_opn_comparison(
            bundle,
            mcda_result,
            opn_gdf=opn_gdf,
            suitability_threshold=float(route.get("suitability_threshold", 65.0)),
            include_mixed_cu=bool(route.get("include_mixed_cu", True)),
        )
        ran_opn = True
    elif action == "model_3d" and bundle is not None and mcda_result is not None:
        if progress_cb is not None:
            try:
                progress_cb(0.94, "Generiram 3D zasnove naselja (A: hiše, B: vrstne, C: vila bloki) in ocenjujem osončenost ter izkope...")
            except Exception:
                pass
        cands = mcda_result.get("candidate_sites") or []
        req_rank = max(1, int(route.get("candidate_rank", 1)))
        site_info = cands[min(req_rank - 1, len(cands) - 1)] if cands else None
        season = str(route.get("season") or "winter")
        gen_b = generate_settlement_concepts(site_info, bundle)
        eval_b = evaluate_settlement_concepts(gen_b, bundle, season=season, hour=12.0)
        pref_c = route.get("preferred_concept") or eval_b["recommended_key"]
        model_3d_result = {
            "gen": gen_b,
            "eval": eval_b,
            "active_concept": pref_c,
            "site_info": site_info,
        }
        ran_model_3d = True

    return {
        "bundle": bundle,
        "mcda_result": mcda_result,
        "opn_result": opn_result,
        "model_3d_result": model_3d_result,
        "loaded_new": loaded_new,
        "ran_mcda": ran_mcda,
        "ran_opn": ran_opn,
        "ran_model_3d": ran_model_3d,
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
2. **STROGO PREPOVEDANO** je navajanje surovih imen Python spremenljivk ali JSON ključev (npr. `solar_index`, `dist_services_m`, `suitability_score`, `opn_validated_pct`, `jaccard_iou_pct`, `exclude_forest`, `master_grid`). Vedno uporabljaj naravne slovenske geodetske in urbanistične izraze.
3. Ko so podani rezultati večkriterijske analize (MCDA), predstavi uporabljene uteži (%), trde omejitve (ha), površine razredov primernosti (ha in %) ter primerjavo najboljših kandidatnih območij.
4. Ko so podani rezultati primerjave z OPN, jasno predstavi:
   - ali gre za uradni občinski OPN ali za informativni proxy OPN,
   - natančne metrične kazalnike (skladnost OPN v %, pokritost modela z OPN v %, površine skladnih območij, neizkoriščenega potenciala in konfliktov v ha ter indeks prekrivanja IoU),
   - glavne vzroke konfliktov in najboljša območja neizkoriščenega potenciala,
   - strokovno urbanistično interpretacijo vzrokov za odstopanja med fizikalno-infrastrukturnim modelom in OPN (varstvo najboljših kmetijskih zemljišč K1, lastniška struktura, varstvena območja Natura 2000 in kulturna dediščina, strateške prioritete občine in demografski načrti).
"""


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
        cand_lines.append(
            f"  - {c['label']}: površina {c['area_ha']:.2f} ha, povprečna ocena {c['mean_score']:.1f}/100 "
            f"(maks. {c['max_score']:.1f}), naklon {_fmt_num(c.get('mean_slope_deg'), 1, '°')}, "
            f"osončenost {_fmt_num(c.get('mean_solar_index'), 1)}/100, "
            f"oddaljenost do cest {_fmt_num(c.get('mean_dist_roads_m'), 0, 'm')}, "
            f"oddaljenost do storitev {_fmt_num(c.get('mean_dist_services_m'), 0, 'm')}"
        )

    return (
        "\nREZULTATI VEČKRITERIJSKE ANALIZE PRIMERNOSITI (MCDA, D96/TM):\n"
        f"Uporabljene uteži: {weights_str}\n"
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
        lines.append(
            f"  - {e['name_sl']}: {e['n_units']} stanovanj, BTP {e['total_btp_m2']:.0f} m², "
            f"FZ {e['fz']:.3f}, FI {e['fi']:.2f}, zelene površine (FZP) {e['fzp_pct']:.1f} %, "
            f"ceste {e['road_length_m']:.0f} m, povprečni naklon {e['mean_building_slope_deg']:.1f}°, "
            f"izkop/nasip {e['total_cut_fill_m3']:.0f} m³ ({e['cut_fill_per_unit_m3']:.1f} m³/stan.), "
            f"nezasenčenost fasad {e['unshaded_pct']:.1f} % ({e['direct_sun_hours']:.1f} h/dan), "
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


def _generate_local_geonaselje_reply(
    route: dict[str, Any],
    bundle: dict[str, Any] | None,
    *,
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_result: dict[str, Any] | None = None,
    module_note: str = "",
) -> str:
    """Clean, structured Slovenian urban-planning report when Gemini API key is not configured."""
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

    if isinstance(model_3d_result, dict) and model_3d_result.get("eval") and route.get("action") == "model_3d":
        gen_b = model_3d_result["gen"]
        ev_b = model_3d_result["eval"]
        season_lbl = SEASON_SPECS.get(ev_b.get("season", "winter"), {}).get("label_sl", "Zima")
        lines = [
            f"### 3D zasnova stanovanjskega naselja in primerjava 3 zasnov: {place}",
            (
                f"Na izbranem območju **{gen_b['site_label']}** (**{gen_b['site_area_ha']:.2f} ha**, D96/TM) "
                f"so bile izdelane in ovrednotene tri urbanistične zasnove pri sončnem kotu za **{season_lbl}**:"
            ),
            "",
        ]
        for ck in ("A", "B", "C"):
            e = ev_b["evaluations"][ck]
            lines.append(
                f"- **{e['name_sl']}:** **{e['n_units']}** stanovanj (BTP **{e['total_btp_m2']:.0f} m²**), "
                f"faktor zazidanosti **{e['fz']:.3f}**, faktor izrabe **{e['fi']:.2f}**, zelene površine **{e['fzp_pct']:.1f} %**, "
                f"nezasenčenost južnih fasad **{e['unshaded_pct']:.1f} %** (**{e['direct_sun_hours']:.1f} h/dan**), "
                f"povprečni naklon pod objekti **{e['mean_building_slope_deg']:.1f}°**, "
                f"ocenjena zemeljska dela **{e['total_cut_fill_m3']:.0f} m³** (**{e['cut_fill_per_unit_m3']:.1f} m³/stan.**), "
                f"skupna ocena **{e['composite_score']:.1f} / 100**."
            )
        lines.extend(
            [
                "",
                "#### Urbanistično priporočilo",
                ev_b["recommended_reason_sl"],
                "",
                "Spodaj lahko v 3D pregledovalniku interaktivno preklapljate med zasnovami **A, B in C** ter med **3D satelitskim pogledom** in **3D modelom reliefa**.",
            ]
        )
        return "\n".join(lines)

    if isinstance(opn_result, dict) and opn_result.get("metrics") and route.get("action") == "compare_opn":
        m = opn_result["metrics"]
        is_off = opn_result["opn_source_mode"] == "official"
        src_note = (
            f"Primerjava temelji na **uradnem sloju OPN ({opn_result['opn_source_label']})**."
            if is_off
            else (
                "Primerjava trenutno temelji na **informativnem proxy sloju OPN** (obstoječa pozidava + 50 m pas). "
                "Za končno strokovno presojo naložite uradni občinski OPN (GeoJSON / GPKG / Shapefile ZIP)."
            )
        )
        causes = [c for c in (opn_result.get("conflict_causes") or []) if c["area_ha"] > 0]
        causes_str = ", ".join(f"{c['vzrok']} ({c['area_ha']:.1f} ha)" for c in causes[:3]) or "ni izrazitih konfliktov"
        pots = opn_result.get("top_potential_zones") or []

        lines = [
            f"### Primerjava skladnosti in odstopanj z OPN: {place}",
            f"{src_note} Vse površine so izračunane v metričnem sistemu **D96/TM (EPSG:3794)** pri pragu primernosti **{opn_result['suitability_threshold']:.0f}/100**.",
            "",
            "#### Ključni kazalniki skladnosti",
            (
                f"- **Skladno (OPN + Model):** **{m['concordant_ha']:.1f} ha** — model potrjuje "
                f"**{m['opn_validated_pct']:.1f} %** vseh stanovanjskih površin OPN kot primernih, "
                f"medtem ko je **{m['model_covered_by_opn_pct']:.1f} %** najprimernejših površin modela že zajetih v OPN "
                f"(indeks prostorskega prekrivanja IoU: **{m['jaccard_iou_pct']:.1f} %**)."
            ),
            f"- **Neizkoriščen potencial:** **{m['potential_ha']:.1f} ha** zemljišč je po naravnih in infrastrukturnih merilih primernih, vendar trenutno niso opredeljena kot stanovanjska v OPN.",
            f"- **Konflikti / odstopanja:** **{m['conflict_ha']:.1f} ha** stanovanjskih površin OPN model ocenjuje kot neprimernih ali omejenih — glavni vzroki: {causes_str}.",
        ]

        if pots:
            lines.append("")
            lines.append("#### Največja območja neizkoriščenega potenciala")
            for p in pots[:3]:
                lines.append(f"- **{p['label']}:** **{p['area_ha']:.2f} ha**, povprečna ocena **{p['mean_score']:.1f} / 100**.")

        lines.extend(
            [
                "",
                "#### Urbanistična interpretacija odstopanj",
                (
                    "Odstopanja med večkriterijskim modelom in veljavnim OPN so pričakovana in pomembna za strokovno presojo. "
                    "Občinski prostorski načrt poleg fizikalnih in infrastrukturnih dejavnikov upošteva tudi **varstvo najboljših kmetijskih zemljišč (K1)**, "
                    "**lastniško strukturo**, **varstvena območja (Natura 2000, kulturna dediščina)**, demografske projekcije ter dolgoročne strateške prioritete občine. "
                    "Območja neizkoriščenega potenciala zato predstavljajo zgolj strokovno izhodišče za nadaljnje preverjanje pri prihodnjih spremembah OPN."
                ),
            ]
        )
        return "\n".join(lines)

    if isinstance(mcda_result, dict) and mcda_result.get("summary"):
        s = mcda_result["summary"]
        wpct = mcda_result["weights_pct"]
        weights_str = ", ".join(f"**{CRITERIA_META[k]['short_sl']}** {wpct[k]:.0f} %" for k in CRITERIA_KEYS)
        cands = mcda_result.get("candidate_sites") or []
        excl_active = [b for b in mcda_result.get("exclusion_breakdown", []) if b.get("enabled") and b["area_ha"] > 0]
        excl_str = ", ".join(f"{b['label_sl']} ({b['area_ha']:.1f} ha)" for b in excl_active[:4]) or "ni večjih izključitev"

        lines = [
            f"### Večkriterijska analiza primernosti (MCDA): {place}",
            (
                f"Analiza je bila izvedena v uradnem koordinatnem sistemu **D96/TM (EPSG:3794)** "
                f"(ločljivost **{mg.get('resolution_m', 10):.0f} m**, površina **{s['total_area_ha']:.1f} ha**)."
            ),
            "",
            f"- **Uporabljene uteži kriterijev:** {weights_str}.",
            f"- **Trde omejitve (maska izključitve):** Skupaj izključenih **{s['excluded_ha']:.1f} ha** (**{s['excluded_pct']:.1f} %** območja) — glavni razlogi: {excl_str}.",
            (
                f"- **Razredi primernosti:** Najprimernejše površine (Razred 5, ≥ 80) obsegajo **{s['class5_ha']:.1f} ha** "
                f"(**{s['class5_pct']:.1f} %**), zelo primerne (Razred 4, 65–80) pa **{s['class4_ha']:.1f} ha** "
                f"(**{s['class4_pct']:.1f} %**). Povprečna ocena neizključenega prostora znaša **{s['mean_score']:.1f} / 100**."
            ),
        ]

        if cands:
            lines.append("")
            lines.append("#### Najboljša kandidatna območja za novo stanovanjsko naselje")
            for c in cands[:5]:
                lines.append(
                    f"- **{c['label']}:** **{c['area_ha']:.2f} ha**, povprečna ocena **{c['mean_score']:.1f} / 100**, "
                    f"naklon **{_fmt_num(c.get('mean_slope_deg'), 1, '°')}**, osončenost **{_fmt_num(c.get('mean_solar_index'), 0)}/100**, "
                    f"oddaljenost do cest **{_fmt_num(c.get('mean_dist_roads_m'), 0, 'm')}**, "
                    f"do javnih storitev **{_fmt_num(c.get('mean_dist_services_m'), 0, 'm')}**."
                )
        else:
            lines.append("")
            lines.append("> Nobeno povezano območje ne presega minimalne površine; v zavihku **3. MCDA** lahko prilagodite uteži ali prag površine.")

        lines.extend(
            [
                "",
                (
                    f"*Metodološka opomba:* Model reliefa temelji na **{bundle.get('dem_source')}**, "
                    f"poplavna nevarnost na **{bundle.get('flood_provenance')}**, plazljivost pa na **{bundle.get('landslide_provenance')}**."
                ),
            ]
        )
        return "\n".join(lines)

    # Standard Part 1 spatial factors report
    lines = [
        f"### Prostorska ocena območja: {place}",
        (
            f"Analiza je bila izvedena na enotni metrični mreži **D96/TM (EPSG:3794)** z ločljivostjo "
            f"**{mg.get('resolution_m', 10):.0f} m** na površini **{_fmt_num(st.get('area_ha'), 1, 'ha')}** "
            f"(*{mg.get('mode_label_sl')}*)."
        ),
        "",
        "#### Ključne prostorske ugotovitve",
        (
            f"- **Relief in nakloni:** Nadmorska višina se giblje med **{_fmt_num(st.get('elev_min_m'), 0, 'm')}** "
            f"in **{_fmt_num(st.get('elev_max_m'), 0, 'm')}** (povprečni naklon **{_fmt_num(st.get('slope_mean_deg'), 1, '°')}**). "
            f"Približno **{_fmt_num(st.get('pct_buildable_slope_le12'), 1, '%')}** območja ima gradbeno ugoden naklon do 12° "
            f"*(vir: {bundle.get('dem_source')})*."
        ),
        (
            f"- **Osončenost in mikroklima:** Povprečni indeks osončenosti znaša "
            f"**{_fmt_num(st.get('solar_mean'), 1)} / 100**, pri čemer je **{_fmt_num(st.get('pct_high_solar_ge70'), 1, '%')}** "
            f"površin nadpovprečno dobro osončenih (južne, jugovzhodne in jugozahodne lege)."
        ),
        (
            f"- **Infrastruktura in javne storitve:** Iz baze OpenStreetMap je bilo zajetih "
            f"**{st.get('osm_buildings', 0)}** obstoječih stavb, **{st.get('osm_roads', 0)}** cestnih odsekov in "
            f"**{st.get('osm_services', 0)}** točk javnih storitev. Mediana oddaljenosti do cest znaša "
            f"**{_fmt_num(st.get('dist_roads_median_m'), 0, 'm')}**, do javnih storitev pa "
            f"**{_fmt_num(st.get('dist_services_median_m'), 0, 'm')}**."
        ),
        (
            f"- **Naravne omejitve:** Povišano poplavno tveganje obsega **{_fmt_num(st.get('pct_flood_risk_ge40'), 1, '%')}** "
            f"površine (*{bundle.get('flood_provenance')}*), povišana plazljivost pa "
            f"**{_fmt_num(st.get('pct_landslide_risk_ge40'), 1, '%')}** (*{bundle.get('landslide_provenance')}*)."
        ),
    ]

    if module_note:
        lines.extend(["", f"> **Naslednji korak:** {module_note}"])
    else:
        lines.extend(
            [
                "",
                "Nadaljujte z vprašanjem za **MCDA analizo**, **primerjavo z OPN** ali **3D zasnovo naselja**.",
            ]
        )

    return "\n".join(lines)


def generate_geonaselje_reply(
    message: str,
    route: dict[str, Any],
    *,
    bundle: dict[str, Any] | None = None,
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_result: dict[str, Any] | None = None,
    module_note: str = "",
    history: list[dict[str, Any]] | None = None,
    free_api_key: str | None = None,
    paid_api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    """Generate a crisp urban-planning narrative via Gemini (Free->Paid failover) or clean local report."""
    keys = get_gemini_api_keys(free_key=free_api_key, paid_key=paid_api_key)
    if not (keys["has_free"] or keys["has_paid"]):
        return {
            "reply_md": _generate_local_geonaselje_reply(
                route,
                bundle,
                mcda_result=mcda_result,
                opn_result=opn_result,
                model_3d_result=model_3d_result,
                module_note=module_note,
            ),
            "used_model": "Lokalni analizator (brez API ključa)",
            "api_tier": None,
            "failover_note": "",
            "action": route.get("action", "chat_qa"),
            "focus_layer": route.get("focus_layer", "solar_index"),
        }

    ctx_text = _build_bundle_context_text(
        bundle,
        mcda_result=mcda_result,
        opn_result=opn_result,
        model_3d_result=model_3d_result,
    )
    note_block = f"\nDodatna opomba sistema: {module_note}" if module_note else ""
    recent_hist = ""
    if history:
        recent_hist = "\n".join(
            f"{m.get('role', 'user')}: {str(m.get('content') or '')[:260]}"
            for m in history[-4:]
        )

    user_prompt = (
        f"Vprašanje uporabnika: {message}\n\n"
        f"Izmerjeni prostorski podatki (D96/TM):\n{ctx_text}{note_block}\n\n"
        f"Nedavni pogovor:\n{recent_hist or 'Ni predhodnih sporočil.'}\n\n"
        "Pripravi jedrnato, strokovno urbanistično-geodetsko poročilo."
    )

    payload = {
        "systemInstruction": {"parts": [{"text": _GEONASELJE_NARRATIVE_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.35,
            "maxOutputTokens": 4096,
        },
    }

    try:
        res = _call_gemini_with_failover(
            payload,
            free_api_key=free_api_key,
            paid_api_key=paid_api_key,
            model=model,
            timeout=35,
        )
        return {
            "reply_md": res["text"].strip(),
            "used_model": res["used_model"],
            "api_tier": res["api_tier"],
            "failover_note": res.get("failover_note_sl") or "",
            "action": route.get("action", "chat_qa"),
            "focus_layer": route.get("focus_layer", "solar_index"),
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
            ),
            "used_model": "Lokalni analizator (API nedosegljiv)",
            "api_tier": None,
            "failover_note": "Gemini API trenutno ni dosegljiv → uporabljen lokalni povzetek.",
            "action": route.get("action", "chat_qa"),
            "focus_layer": route.get("focus_layer", "solar_index"),
        }
