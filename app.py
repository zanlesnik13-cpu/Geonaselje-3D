"""
GeoNaselje 3D — Interaktivni 3D pregledovalnik primernosti prostora za načrtovanje stanovanjskih naselij.

AI-first modern architectural/geodetic Streamlit application operating strictly in Slovenian D96/TM (EPSG:3794):
- Workspace 1 (Default): 🤖 1. AI Pomočnik (Gemini 4 Hydrogen + Free->Paid failover)
- Workspace 2: 🗺️ 2. Podatki in Dejavniki (Interactive D96/TM factor explorer & click-to-pick AOI)
- Workspace 3: ⚖️ 3. Večkriterijska analiza (MCDA) (Part 2 preview)
- Workspace 4: 🏛️ 4. Primerjava z OPN (Part 3 preview)
- Workspace 5: 🏙️ 5. 3D Zasnova naselja (Part 4 preview)
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import folium
from folium.plugins import Draw, Fullscreen
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shapely.ops import unary_union
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

try:
    from streamlit_searchbox import st_searchbox  # type: ignore[import-untyped]
    _HAS_SEARCHBOX = True
except Exception:
    st_searchbox = None  # type: ignore[assignment]
    _HAS_SEARCHBOX = False


def _refresh_stale_local_modules() -> None:
    """Reload local modules if Streamlit Cloud hot-reloaded app.py after git pull with stale sys.modules."""
    import importlib
    import os
    import sys

    _watched = (
        ("geodezija_crs", ()),
        ("prostorski_podatki", ()),
        ("opn_primerjava", ()),
        ("mcda_primernost", ()),
        ("model_3d", ()),
        ("parcelna_analiza", ()),
        ("kataster_parcele", ("build_final_top5_cadastral_report", "export_cadastral_results_cityjson")),
        ("map_overlay", ("build_interactive_cadastral_parcel_map",)),
        ("kartografija", ("render_cadastral_top5_pdf", "render_field_parcel_card_pdf")),
        ("sky_photo", ("analyze_sky_photo",)),
        ("ai_pomocnik", ("is_duplicate_consecutive_prompt",)),
    )
    for mod_name, required_attrs in _watched:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        try:
            disk_mtime = os.path.getmtime(mod_file) if (mod_file and os.path.exists(mod_file)) else None
        except OSError:
            disk_mtime = None
        loaded_mtime = getattr(mod, "__geonaselje_mtime__", None)
        missing_req = any(not hasattr(mod, attr) for attr in required_attrs)
        if missing_req or (disk_mtime is not None and loaded_mtime is not None and disk_mtime > loaded_mtime + 1e-6):
            try:
                mod = importlib.reload(mod)
            except Exception:
                pass
        if disk_mtime is not None:
            try:
                setattr(mod, "__geonaselje_mtime__", disk_mtime)
            except Exception:
                pass


_refresh_stale_local_modules()

from ai_pomocnik import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_OPTIONS,
    execute_geonaselje_plan,
    format_model_tier_badge,
    generate_geonaselje_reply,
    get_gemini_api_keys,
    is_duplicate_consecutive_prompt,
    resolve_gemini_model_id,
    route_geonaselje_message,
)
from geodezija_crs import export_to_geotiff_bytes
from kartografija import (
    build_full_elaborat_pdf,
    get_elaborat_municipality_slug,
    get_elaborat_pdf_filename,
    render_cadastral_top5_pdf,
    render_field_parcel_card_pdf,
)
from kataster_parcele import (
    CADASTRAL_DECISION_DISCLAIMER_SL,
    PARCEL_LEGAL_STATUS_SL,
    SETTLEMENT_CLUSTERING_LEGAL_NOTE_SL,
    ParcelSearchRequirements,
    analyze_cadastral_parcels,
    build_final_top5_cadastral_report,
    check_parcel_buildability,
    cluster_adjacent_parcels_for_settlement,
    export_cadastral_results_cityjson,
    export_cadastral_results_csv,
    export_cadastral_results_geojson,
    fetch_gurs_cadastral_parcels,
    filter_parcels_by_ko_and_number,
    load_uploaded_cadastral_parcels,
    rerank_top_cadastral_parcels_3d,
    select_parcel_by_click,
)
from sky_photo import (
    analyze_sky_photo,
    build_sky_horizon_profile_figure,
)
from map_overlay import (
    GURS_KN_LAYERS,
    GURS_WMS_ENDPOINT,
    build_horizontal_colorbar_html,
    build_interactive_cadastral_parcel_map,
    build_satellite_slippy_map,
    raster_to_map_overlay_png,
)
from mcda_primernost import (
    CRITERIA_KEYS,
    CRITERIA_META,
    DEFAULT_CONSTRAINTS,
    DEFAULT_WEIGHTS,
    EXCLUSION_RGBA_MAP,
    MCDA_PRESETS,
    MODE1_LOCKED_CONSTRAINTS,
    NO_CANDIDATE_MESSAGE_SL,
    SUITABILITY_CLASS_RGBA_MAP,
    SUITABILITY_CLASSES,
    normalize_weights,
    run_mcda_analysis,
    run_mcda_sensitivity_analysis,
)
from model_3d import (
    COMPLIANCE_DISCLAIMER_SL,
    COMPLIANCE_STATUS_SPECS,
    CONCEPT_SPECS,
    FLOORS_OVERRIDE_SPECS,
    HYPOTHETICAL_MODE2_WARNING_SL,
    LOD_LEVEL_SPECS,
    PAD_STRATEGY_SPECS,
    SEASON_SPECS,
    TOPOLOGY_RULE_META,
    SettlementDesignParams,
    benchmark_top5_sites_in_3d,
    build_3d_location_context_map,
    build_benchmark_earthwork_solar_chart,
    build_benchmark_rank_chart,
    build_building_selector_map_figure,
    build_buildings_semantic_dataframe,
    build_elaborat_html,
    build_full_technical_report_md,
    build_hourly_solar_curve_figure,
    build_plotly_3d_terrain_scene,
    build_pydeck_3d_scene,
    build_site_info_from_polygon,
    build_terrain_cross_section_figure,
    check_pip_parameter_conflicts,
    evaluate_settlement_concepts,
    export_concept_geojson,
    export_settlement_to_cityjson,
    generate_settlement_concepts,
    get_building_semantic_record,
    run_compliance_audit,
    run_topological_validation,
)
from opn_primerjava import (
    APP_MODE_SPECS,
    BUILDING_TYPOLOGY_SPECS,
    CONCORDANCE_CLASSES,
    CONCORDANCE_RGBA_MAP,
    DOPUSTNOST_CLASSES,
    DOPUSTNOST_RGBA_MAP,
    LEGAL_STATUS_SPECS,
    build_permissibility_map,
    evaluate_permissibility_map,
    export_clipped_opn_gpkg_bytes,
    fetch_github_release_opn_path,
    intersect_polygon_with_permissibility,
    load_opn_for_aoi,
    load_pip_rules,
    render_geonaselje_print_map,
    resolve_site_pip_rule,
    run_opn_comparison,
)
from parcelna_analiza import (
    DEFAULT_PARCEL_WEIGHTS,
    DEFAULT_UNIT_COST_ASSUMPTIONS,
    INFORMATIVE_DISCLAIMER_SL,
    PARCEL_CRITERIA_KEYS,
    PARCEL_CRITERIA_META,
    PARCEL_PRESET_SCENARIOS,
    HouseSpec,
    build_breakeven_figure,
    build_driveway_profile_figure,
    build_parcel_criteria_impact_figure,
    build_solstice_comparison_figure,
    build_viewshed_polar_figure,
    compare_parcels_2d_vs_3d,
    compute_parcel_breakeven,
    fmt_eur,
    normalize_parcel_weights_pct,
)
from prostorski_podatki import (
    MUNICIPALITY_PROFILES,
    SLOVENIA_PRESETS,
    SPATIAL_LAYER_SPECS,
    WORLDCOVER_CLASSES,
    WORLDCOVER_RGBA_MAP,
    _load_vector_from_source,
    detect_local_official_files,
    detect_municipality_by_coords,
    fetch_slovenian_municipality_boundary,
    geocode_slovenia_place,
    load_all_spatial_factors,
    scan_local_municipality_data_registry,
    slugify_municipality_name,
    suggest_slovenia_locations,
)

# ---------------------------------------------------------------------------
# Page Configuration & Clean Architectural/Geodetic CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GeoNaselje 3D — Prostorska primernost naselij",
    page_icon="🏘️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
    --gn-canvas: #F8FAFC;
    --gn-surface: #FFFFFF;
    --gn-accent: #0F766E;
    --gn-accent-soft: #F0FDFA;
    --gn-accent-border: #99F6E4;
    --gn-text: #0F172A;
    --gn-muted: #475569;
    --gn-border: #E2E8F0;
}

.stApp {
    background-color: var(--gn-canvas);
    color: var(--gn-text);
}

.block-container {
    padding-top: 1.15rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1420px;
}

section[data-testid="stSidebar"] {
    background-color: var(--gn-surface);
    border-right: 1px solid var(--gn-border);
}

/* Header strip */
.gn-header {
    background: var(--gn-surface);
    border: 1px solid var(--gn-border);
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
}
.gn-header-title {
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--gn-text);
    letter-spacing: -0.015em;
    margin: 0;
}
.gn-header-sub {
    font-size: 0.86rem;
    color: var(--gn-muted);
    margin: 0.15rem 0 0 0;
}
.gn-crs-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: var(--gn-accent-soft);
    color: var(--gn-accent);
    border: 1px solid var(--gn-accent-border);
    border-radius: 999px;
    padding: 0.28rem 0.75rem;
    font-size: 0.78rem;
    font-weight: 600;
}

/* KPI cards */
.gn-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 0.65rem;
    margin: 0.65rem 0 0.85rem 0;
}
.gn-kpi-card {
    background: var(--gn-surface);
    border: 1px solid var(--gn-border);
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
}
.gn-kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--gn-muted);
    margin-bottom: 0.22rem;
}
.gn-kpi-value {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--gn-text);
    line-height: 1.25;
}
.gn-kpi-sub {
    font-size: 0.74rem;
    color: var(--gn-muted);
    margin-top: 0.15rem;
}

/* Clean surface cards */
.gn-card {
    background: var(--gn-surface);
    border: 1px solid var(--gn-border);
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 0.9rem;
}
.gn-card h3 {
    margin-top: 0;
    color: var(--gn-text);
    font-size: 1.08rem;
}
.gn-badge {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    border: 1px solid var(--gn-border);
    background: #F1F5F9;
    color: #334155;
}
.gn-badge-teal {
    background: var(--gn-accent-soft);
    border-color: var(--gn-accent-border);
    color: var(--gn-accent);
}

/* Primary action button polish */
.stButton > button[kind="primary"] {
    background-color: #0F766E !important;
    border-color: #0F766E !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #115E59 !important;
    border-color: #115E59 !important;
}
.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    color: #0F172A !important;
    border-radius: 10px !important;
    text-align: left !important;
    font-weight: 500 !important;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #0F766E !important;
    background-color: #F0FDFA !important;
}

/* Disable text caret, focus, and keyboard typing inside all st.selectbox dropdowns (dropdown remains clickable) */
div[data-baseweb="select"] input,
input[role="combobox"] {
    caret-color: transparent !important;
    pointer-events: none !important;
    user-select: none !important;
    -webkit-user-select: none !important;
}
div[data-baseweb="select"] {
    cursor: pointer !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Global MutationObserver + capture-phase focus/touchstart guard: hard-lock every Streamlit st.selectbox input
# (strictly NEVER touches st.text_input, st.number_input, or st.chat_input)
components.html(
    """
    <script>
    (function() {
        var SEL = 'div[data-baseweb="select"] input, input[role="combobox"]';
        function lockOne(el) {
            if (!el) return;
            try { el.readOnly = true; } catch (e) {}
            if (!el.hasAttribute('readonly')) el.setAttribute('readonly', 'readonly');
            if (el.getAttribute('inputmode') !== 'none') el.setAttribute('inputmode', 'none');
            if (el.getAttribute('tabindex') !== '-1') el.setAttribute('tabindex', '-1');
            if (el.getAttribute('autocomplete') !== 'off') el.setAttribute('autocomplete', 'off');
            if (!el.dataset.gnSelectLocked) {
                el.dataset.gnSelectLocked = '1';
                el.addEventListener('focus', function() { try { this.blur(); } catch (e) {} }, true);
                el.addEventListener('keydown', function(ev) {
                    if (ev.key !== 'Escape' && ev.key !== 'Tab' && ev.key !== 'ArrowDown' && ev.key !== 'ArrowUp' && ev.key !== 'Enter') {
                        ev.preventDefault();
                        ev.stopPropagation();
                    }
                }, true);
                el.addEventListener('touchstart', function() { try { this.blur(); } catch (e) {} }, { passive: true });
            }
        }
        function lockSelectInputs(root) {
            if (!root || !root.querySelectorAll) return;
            var inputs = root.querySelectorAll(SEL);
            for (var i = 0; i < inputs.length; i++) {
                lockOne(inputs[i]);
            }
        }
        try {
            var win = window.parent || window;
            var doc = win.document || document;
            lockSelectInputs(doc);
            if (!win.__gnSelectCaptureBound) {
                win.__gnSelectCaptureBound = true;
                doc.addEventListener('focus', function(e) {
                    try {
                        if (e.target && e.target.matches && e.target.matches(SEL)) {
                            lockOne(e.target);
                            e.target.blur();
                        }
                    } catch (err) {}
                }, true);
                doc.addEventListener('touchstart', function(e) {
                    try {
                        if (e.target && e.target.matches && e.target.matches(SEL)) {
                            lockOne(e.target);
                            e.target.blur();
                        }
                    } catch (err) {}
                }, true);
            }
            if (win.__gnSelectReadonlyObserver) {
                try { win.__gnSelectReadonlyObserver.disconnect(); } catch (e) {}
            }
            var obs = new MutationObserver(function() {
                lockSelectInputs(doc);
            });
            obs.observe(doc.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['class', 'aria-expanded'] });
            win.__gnSelectReadonlyObserver = obs;
            if (!win.__gnSelectLockInterval) {
                win.__gnSelectLockInterval = win.setInterval(function() {
                    lockSelectInputs(doc);
                }, 800);
            }
        } catch (e) {}
    })();
    </script>
    """,
    height=0,
)

# ---------------------------------------------------------------------------
# Workspace Definitions & Session State Initialization
# ---------------------------------------------------------------------------
WORKSPACES: list[str] = [
    "🤖 1. AI Pomočnik",
    "🗺️ 2. Podatki in Dejavniki",
    "⚖️ 3. Večkriterijska analiza (MCDA)",
    "🏛️ 4. Primerjava z OPN",
    "🏙️ 5. 3D Zasnova naselja",
]

STARTER_PROMPTS: tuple[str, ...] = (
    "🏘️ Analiziraj prostorske dejavnike in teren v občini Šempeter–Vrtojba",
    "⚖️ Izvedi večkriterijsko analizo (MCDA) in poišči najboljše lokacije na Ravnah na Koroškem",
    "🏛️ Primerjaj primernost prostora z OPN v občini Šempeter–Vrtojba",
    "🏙️ Izdelaj 3D zasnovo naselja v Šempetru–Vrtojbi in primerjaj 3 zasnove (A, B, C)",
)

LAYER_ORDER: list[str] = [
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "solar_index",
    "ndvi",
    "worldcover",
    "dist_roads_m",
    "dist_services_m",
    "flood_hazard_score",
    "landslide_hazard_score",
    "rgb",
]


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "active_workspace": WORKSPACES[0],
        "active_ws_pills": WORKSPACES[0],
        "selected_area_mode": "🏆 Šempeter–Vrtojba (Visoka podrobnost)",
        "selected_slovenia_preset": "Nova Gorica",
        "aoi_lat": MUNICIPALITY_PROFILES["sempeter_vrtojba"]["lat"],
        "aoi_lon": MUNICIPALITY_PROFILES["sempeter_vrtojba"]["lon"],
        "aoi_label": MUNICIPALITY_PROFILES["sempeter_vrtojba"]["name"],
        "aoi_municipality_key": "sempeter_vrtojba",
        "aoi_radius_m": 2400,
        "aoi_resolution_m": 10,
        "spatial_bundle": None,
        "bundle_id": None,
        "overlay_cache": {},
        "chat_messages": [],
        "pending_prompt": None,
        "gemini_model_choice": DEFAULT_GEMINI_MODEL,
        "gemini_custom_model": "",
        "gemini_api_key_free": "",
        "gemini_api_key_paid": "",
        "explorer_layer": "solar_index",
        "explorer_opacity": 0.78,
        # Part 2: MCDA state
        "mcda_result": None,
        "mcda_run_id": None,
        "mcda_preset_key": "balanced",
        "mcda_min_area_ha": 1.0,
        "selected_candidate_site": None,
        # Part 3: OPN Comparison state
        "opn_result": None,
        "opn_run_id": None,
        "opn_uploaded_gdf": None,
        "opn_uploaded_name": "",
        "opn_upload_sig": "",
        "opn_upload_error": "",
        "opn_threshold": 65.0,
        "opn_include_cu": True,
        "opn_opacity": 0.60,
        # Part 4: 3D Settlement Modeling state
        "model_3d_result": None,
        "model_3d_run_id": None,
        "_model_3d_cache": {},
        "ws5_core_area_ha": 2.5,
        "ws5_site_mode": "mcda",
        "custom_3d_polygon_wgs84": None,
        "custom_3d_polygon_area_ha": 0.0,
        "uploaded_3d_parcel_gdf": None,
        "uploaded_3d_parcel_name": "",
        "ws5_draw_map_nonce": 0,
        "ws5_target_units": 40,
        "ws5_floors_override": "auto",
        "ws5_min_spacing_m": 8.0,
        "ws5_min_setback_m": 4.0,
        "ws5_parking_per_unit": 1.5,
        "ws5_underground_parking_c": True,
        "ws5_min_green_pct": 35,
        "ws5_pad_strategy": "balanced",
        "ws5_xsec_axis": "steepest",
        "ws5_lod_level": "LoD 2",
        "ws5_selected_bldg_id": None,
        "ws5_topology_reports": {},
        "ws5_highlight_topo_errors": True,
        "_benchmark_top5_cache": {},
        # Full-municipality boundary state (DEFAULT: Mode 1 — Celotna občina)
        "aoi_boundary_mode": "municipality",
        "aoi_municipality_boundary": None,
        "_muni_poly_cache": {},
        # Global Two Operating Modes (DEFAULT: Mode 1 — Načrtovanje v skladu s prostorskimi akti)
        "app_mode": "compliant",
        "building_typology": "A",
        "permissibility_result": None,
        "active_topology_report": None,
        "mcda_sensitivity_result": None,
        # Workspace 5 Submode & Modular Parcel Comparison (8 criteria, costs, 2D vs 3D)
        "ws5_submode": "settlement",
        "pa_parcels_list": [],
        "pa_parcels_bundle_id": None,
        "pa_draw_map_nonce": 0,
        "pa_preset_key": "uravnotezena_izbira",
        "pa_last_result": None,
        "pa_unit_assumptions": dict(DEFAULT_UNIT_COST_ASSUMPTIONS),
        # Cadastral Parcels (GURS KN / Uploaded real parcels — Modes A & B)
        "kp_search_mode": "mode_a",
        "kp_loaded_gdf": None,
        "kp_source_label": "",
        "kp_fetch_warning": "",
        "kp_analysis_res": None,
        "kp_top5_3d_res": None,
        "kp_cluster_res": None,
        "kp_parcel_prices": {},
        "kp_bundle_id": None,
        # AI Assistant follow-up & duplicate-submission state
        "ai_intro_shown_muni": "",
        "ai_last_submitted_prompt": "",
        "ai_last_submitted_ts": 0.0,
    }
    for k in CRITERIA_KEYS:
        defaults[f"mcda_w_{k}"] = int(round(DEFAULT_WEIGHTS[k]))
    for ck, cv in DEFAULT_CONSTRAINTS.items():
        defaults[f"mcda_c_{ck}"] = cv
    for pk in PARCEL_CRITERIA_KEYS:
        defaults[f"pa_w_{pk}"] = int(round(DEFAULT_PARCEL_WEIGHTS[pk]))

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_mode_dependent_caches() -> None:
    """Immediately invalidate all analysis/3D caches whenever the operating mode switches."""
    st.session_state["mcda_result"] = None
    st.session_state["mcda_run_id"] = None
    st.session_state["opn_result"] = None
    st.session_state["opn_run_id"] = None
    st.session_state["permissibility_result"] = None
    st.session_state["model_3d_result"] = None
    st.session_state["model_3d_run_id"] = None
    st.session_state["_model_3d_cache"] = {}
    st.session_state["_benchmark_top5_cache"] = {}
    st.session_state["ws5_topology_reports"] = {}
    st.session_state["active_topology_report"] = None
    st.session_state["active_compliance_audit"] = None
    st.session_state["active_cityjson_validation"] = None
    st.session_state["_elaborat_pdf_cache"] = {}
    st.session_state["mcda_sensitivity_result"] = None
    st.session_state["mcda_sensitivity_key"] = None
    st.session_state["selected_candidate_site"] = None
    st.session_state["overlay_cache"] = {}
    st.session_state["pa_last_result"] = None
    st.session_state["kp_analysis_res"] = None
    st.session_state["kp_top5_3d_res"] = None
    st.session_state["kp_cluster_res"] = None
    st.session_state["ai_intro_shown_muni"] = ""
    st.session_state["ai_last_submitted_prompt"] = ""
    st.session_state["ai_last_submitted_ts"] = 0.0


def _switch_app_mode(new_mode: str) -> None:
    """Switch global operating mode, clear all stale results from previous mode, and sync selectors."""
    eff = "evaluate_opn" if new_mode == "evaluate_opn" else "compliant"
    if eff != st.session_state.get("app_mode"):
        st.session_state["app_mode"] = eff
        st.session_state["_sync_app_mode_widgets"] = eff
        _clear_mode_dependent_caches()
        st.rerun()


def _render_switch_to_mode2_button(key_suffix: str) -> None:
    """Render a crisp 1-click button to switch to Mode 2 when Mode 1 has 0 ha due to missing OPN."""
    if st.session_state.get("app_mode", "compliant") != "compliant":
        return
    if st.button(
        "🔍 Nadaljuj v Načinu 2 (Vrednotenje / analiza brez OPN)",
        type="primary",
        use_container_width=True,
        key=f"btn_switch_mode2_{key_suffix}",
    ):
        _switch_app_mode("evaluate_opn")


def _build_session_elaborat_pdf(bundle: dict[str, Any]) -> tuple[bytes, str]:
    """Assemble and cache the complete formatted PDF elaborat from all completed session results."""
    slug = get_elaborat_municipality_slug(bundle)
    m3d_res = st.session_state.get("model_3d_result")
    m3d_gen = (m3d_res.get("gen") or m3d_res.get("generated")) if isinstance(m3d_res, dict) else None
    m3d_eval = (m3d_res.get("eval") or m3d_res.get("evaluated")) if isinstance(m3d_res, dict) else None
    bench_cache = st.session_state.get("_benchmark_top5_cache") or {}
    bench_latest = next(reversed(bench_cache.values()), None) if isinstance(bench_cache, dict) and bench_cache else None
    active_lod = str(st.session_state.get("ws5_lod_level") or "LoD 2")
    eff_mode = str(st.session_state.get("app_mode", "compliant"))

    pa_res_sess = st.session_state.get("pa_last_result")
    pa_sig_part = str(st.session_state.get("pa_last_sig") or bool(pa_res_sess))
    pdf_sig = (
        f"{st.session_state.get('bundle_id')}|{eff_mode}|"
        f"{st.session_state.get('mcda_run_id')}|{st.session_state.get('opn_run_id')}|"
        f"{st.session_state.get('model_3d_run_id')}|{active_lod}|"
        f"{bool(st.session_state.get('permissibility_result'))}|"
        f"{bool(st.session_state.get('mcda_sensitivity_result'))}|"
        f"{bool(st.session_state.get('active_topology_report'))}|"
        f"{bool(bench_latest)}|{bool(st.session_state.get('active_compliance_audit'))}|{pa_sig_part}"
    )
    pdf_cache = st.session_state.setdefault("_elaborat_pdf_cache", {})
    if pdf_sig not in pdf_cache:
        pdf_cache.clear()
        pdf_cache[pdf_sig] = build_full_elaborat_pdf(
            bundle,
            mcda_result=st.session_state.get("mcda_result"),
            opn_result=st.session_state.get("opn_result"),
            model_3d_gen=m3d_gen,
            model_3d_eval=m3d_eval,
            permissibility_result=st.session_state.get("permissibility_result"),
            sensitivity_result=st.session_state.get("mcda_sensitivity_result"),
            topology_report=st.session_state.get("active_topology_report"),
            benchmark_result=bench_latest,
            cityjson_validation=st.session_state.get("active_cityjson_validation"),
            compliance_audit=st.session_state.get("active_compliance_audit"),
            parcel_comparison_result=pa_res_sess if isinstance(pa_res_sess, dict) else None,
            app_mode=eff_mode,
            lod_level=active_lod,
        )
    return pdf_cache[pdf_sig], slug


def _render_active_mode_badge(inline_note: str = "") -> None:
    """Render a crisp visual pill showing the active operating mode on maps, headers, and results."""
    m_key = st.session_state.get("app_mode", "compliant")
    ms = APP_MODE_SPECS.get(m_key, APP_MODE_SPECS["compliant"])
    typo_str = ""
    if m_key == "compliant":
        t_k = st.session_state.get("building_typology", "A")
        typo_str = f" · {BUILDING_TYPOLOGY_SPECS.get(t_k, BUILDING_TYPOLOGY_SPECS['A'])['short_sl']}"
    note_html = f"<span style='color:#475569;font-weight:500;margin-left:8px;'>{inline_note}</span>" if inline_note else ""
    st.markdown(
        f"<div style='margin:0.15rem 0 0.45rem 0;display:flex;align-items:center;flex-wrap:wrap;gap:6px;'>"
        f"<span style='display:inline-flex;align-items:center;gap:5px;padding:3px 11px;border-radius:999px;"
        f"background:{ms['badge_bg']};color:{ms['badge_fg']};border:1px solid {ms['badge_border']};"
        f"font-size:12px;font-weight:700;'>{ms['label_sl']}{typo_str}</span>"
        f"{note_html}</div>",
        unsafe_allow_html=True,
    )


def _apply_mcda_preset(preset_key: str) -> None:
    preset = MCDA_PRESETS.get(preset_key, MCDA_PRESETS["balanced"])
    st.session_state["mcda_preset_key"] = preset_key
    for k in CRITERIA_KEYS:
        st.session_state[f"mcda_w_{k}"] = int(round(preset["weights"][k]))
    for ck, cv in preset["constraints"].items():
        st.session_state[f"mcda_c_{ck}"] = cv


def _sync_mcda_state_from_result(mcda_res: dict[str, Any]) -> None:
    st.session_state["mcda_result"] = mcda_res
    st.session_state["mcda_run_id"] = uuid.uuid4().hex[:10]
    if mcda_res.get("preset_key") in MCDA_PRESETS:
        st.session_state["mcda_preset_key"] = mcda_res["preset_key"]
    wpct = mcda_res.get("weights_pct") or {}
    for k in CRITERIA_KEYS:
        if k in wpct:
            st.session_state[f"mcda_w_{k}"] = int(round(float(wpct[k])))
    cused = mcda_res.get("constraints_used") or {}
    for ck in DEFAULT_CONSTRAINTS:
        if ck in cused:
            st.session_state[f"mcda_c_{ck}"] = cused[ck]
    cands = mcda_res.get("candidate_sites") or []
    if cands:
        st.session_state["selected_candidate_site"] = cands[0]
    if mcda_res.get("min_area_ha") is not None:
        st.session_state["mcda_min_area_ha"] = round(max(0.1, min(5.0, float(mcda_res["min_area_ha"]))), 1)


_init_session_state()

if "_sync_app_mode_widgets" in st.session_state:
    _synced_mode = st.session_state.pop("_sync_app_mode_widgets")
    st.session_state["app_mode"] = _synced_mode
    st.session_state["top_app_mode_pills"] = _synced_mode
else:
    _cur_app_mode = st.session_state.get("app_mode", "compliant")
    st.session_state.setdefault("top_app_mode_pills", _cur_app_mode)

if "_jump_to_ws" in st.session_state:
    _target_ws = st.session_state.pop("_jump_to_ws")
    if _target_ws in WORKSPACES:
        st.session_state["active_ws_pills"] = _target_ws
        st.session_state["active_workspace"] = _target_ws

if "_sync_sidebar_area_mode" in st.session_state:
    _new_area_mode = st.session_state.pop("_sync_sidebar_area_mode")
    st.session_state["selected_area_mode"] = _new_area_mode
    st.session_state["sidebar_area_mode"] = _new_area_mode

if "_sync_sidebar_boundary_mode" in st.session_state:
    _new_b_mode = st.session_state.pop("_sync_sidebar_boundary_mode")
    st.session_state["aoi_boundary_mode"] = _new_b_mode
    st.session_state["sidebar_boundary_mode"] = _new_b_mode


# ---------------------------------------------------------------------------
# Overlay Encoding & Map Rendering Helpers
# ---------------------------------------------------------------------------
def _get_cached_layer_overlay(
    bundle: dict[str, Any],
    bundle_id: str,
    layer_key: str,
) -> tuple[str | None, list[list[float]] | None, float, float]:
    """Encode a spatial factor layer as a transparent RGBA PNG overlay (cached per bundle_id)."""
    cache: dict[str, Any] = st.session_state["overlay_cache"]
    ckey = f"{bundle_id}:{layer_key}"
    if ckey in cache:
        return cache[ckey]

    spec = SPATIAL_LAYER_SPECS.get(layer_key)
    if not spec:
        return None, None, 0.0, 1.0

    if layer_key == "rgb":
        rgb_ds = bundle.get("rgb_ds")
        if rgb_ds is None:
            return None, None, 0.0, 1.0
        uri, bounds = raster_to_map_overlay_png(
            rgb_ds,
            src_epsg="EPSG:3794",
            is_rgb=True,
            bands=("B04", "B03", "B02"),
            use_percentile_stretch=True,
            max_width=1400,
        )
        res = (uri, bounds, 0.0, 1.0)
        cache[ckey] = res
        return res

    da = bundle.get("rasters", {}).get(layer_key)
    if da is None:
        return None, None, 0.0, 1.0

    vals = np.asarray(da.values, dtype=np.float32)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return None, None, 0.0, 1.0

    if spec.get("auto_range"):
        vmin = float(np.percentile(finite, 2))
        vmax = float(np.percentile(finite, 98))
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        vmin = float(spec["vmin"])
        vmax = float(spec["vmax"])

    if spec.get("discrete"):
        uri, bounds = raster_to_map_overlay_png(
            da,
            src_epsg="EPSG:3794",
            is_rgb=False,
            discrete_rgba_map=WORLDCOVER_RGBA_MAP,
            max_width=1400,
        )
    else:
        transp_thr = 5.0 if layer_key in {"flood_hazard_score", "landslide_hazard_score"} else None
        extra_kw: dict[str, Any] = {}
        if transp_thr is not None:
            extra_kw["transparent_below"] = transp_thr
        try:
            uri, bounds = raster_to_map_overlay_png(
                da,
                src_epsg="EPSG:3794",
                is_rgb=False,
                cmap_name=str(spec["cmap"]),
                vmin=vmin,
                vmax=vmax,
                max_width=1400,
                **extra_kw,
            )
        except TypeError:
            # Handle Streamlit Cloud hot-reload holding an older in-memory map_overlay module
            import importlib
            import map_overlay as _mo_mod

            _mo_mod = importlib.reload(_mo_mod)
            try:
                uri, bounds = _mo_mod.raster_to_map_overlay_png(
                    da,
                    src_epsg="EPSG:3794",
                    is_rgb=False,
                    cmap_name=str(spec["cmap"]),
                    vmin=vmin,
                    vmax=vmax,
                    max_width=1400,
                    **extra_kw,
                )
            except TypeError:
                uri, bounds = _mo_mod.raster_to_map_overlay_png(
                    da,
                    src_epsg="EPSG:3794",
                    is_rgb=False,
                    cmap_name=str(spec["cmap"]),
                    vmin=vmin,
                    vmax=vmax,
                    max_width=1400,
                )

    res = (uri, bounds, vmin, vmax)
    cache[ckey] = res
    return res


def _render_kpi_strip(bundle: dict[str, Any]) -> None:
    mg = bundle["master_grid"]
    stats = bundle["stats"]
    dem_short = "ARSO LiDAR" if bundle.get("dem_is_official") else "Copernicus DEM"
    html = f"""
    <div class="gn-kpi-grid">
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Območje</div>
        <div class="gn-kpi-value">{mg['municipality_label']}</div>
        <div class="gn-kpi-sub">{'Visoka podrobnost' if mg['mode'] == 'high_detail' else 'Celotna Slovenija'}</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Površina</div>
        <div class="gn-kpi-value">{stats['area_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">Mreža {mg['resolution_m']:.0f} m ({stats['grid_shape']})</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">CRS (Metrično)</div>
        <div class="gn-kpi-value">D96/TM</div>
        <div class="gn-kpi-sub">EPSG:3794</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Vir DMR</div>
        <div class="gn-kpi-value">{dem_short}</div>
        <div class="gn-kpi-sub">Naklon povp. {stats['slope_mean_deg']:.1f}° · Osonč. {stats['solar_mean']:.0f}/100</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">OSM stavbe / storitve</div>
        <div class="gn-kpi-value">{f"{stats['osm_buildings']} / {stats['osm_services']}" if (bundle.get("osm_available", bundle.get("osm_ok", True)) is not False) else "OSM nedosegljiv"}</div>
        <div class="gn-kpi-sub">{f"Ceste: {stats['osm_roads']} odsekov" if (bundle.get("osm_available", bundle.get("osm_ok", True)) is not False) else "Ceste: Ni podatka (OSM nedosegljiv)"}</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


_METHODOLOGY_HELP: dict[str, dict[str, str]] = {
    "ws2_relief": {
        "label": "ℹ️ Podatki, CRS in izračun reliefa",
        "body": r"""
**Koordinatni sistem in mreža:**
- Uradni državni koordinatni sistem **D96/TM (`EPSG:3794`)** z enotno metrično mrežo (`10–40 m`), površina celice $A_{\text{px}} = \Delta x \cdot \Delta y$.

**Naklon in ekspozicija (Horn / centralne diference):**
$$\text{Naklon} = \arctan\!\left(\sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2}\right), \quad \text{Ekspozicija} = \text{atan2}\!\left(-\frac{\partial z}{\partial x},\, \frac{\partial z}{\partial y}\right)$$

**Indeks osončenosti terena (0–100):**
- Upošteva južno ekspozicijo za Slovenijo (~46° N, optimalno 115°–245°), vpliv naklona in senčenje reliefa.

**Evklidske razdalje do infrastrukture (OSM):**
$$d(x, y) = \min_{(x_0, y_0) \in F} \sqrt{(x - x_0)^2 + (y - y_0)^2}$$
Izračunano metrično v `EPSG:3794` (`scipy.ndimage.distance_transform_edt`).

**Viri podatkov:**
- 🟢 **Uradni sloji:** `ARSO LiDAR DMR`, `DRSV eVode`, `GeoZS plazljivost`, `GURS DOF 0,25 m & KN`, `PIS OPN (NRP)`.
- 🟡 **Odprti približki:** `Copernicus DEM GLO-30`, `Sentinel-2 L2A`, `ESA WorldCover 10 m`, `OpenStreetMap`.
""",
    },
    "ws3_mcda": {
        "label": "ℹ️ Formule MCDA in analiza občutljivosti",
        "body": r"""
**Utežena linearna kombinacija (WLC):**
$$S(x, y) = M(x, y) \cdot \sum_{i=1}^{7} w_i \cdot c_i(x, y), \quad \sum_{i=1}^{7} w_i = 1, \quad c_i \in [0, 100]$$
kjer je $M(x, y) \in \{0, 1\}$ binarna maska trdih izključitev (obstoječe stavbe, vode + 15 m pas, poplavna nevarnost, plazljivost, naklon > mejne vrednosti, opcijsko gozd).

**Normalizacija kriterijev (0–100):**
| Kriterij | Optimalno (`100`) | Prehod / Omejitev | Neprimerno (`0`) |
|---|---|---|---|
| Naklon | `0°–5°` | `5°–20°` linearno padajoče | `> 20°` |
| Osončenost | `solar_index` `100` | Jug / JV / JZ | Strma severna pobočja |
| Ceste | `25–250 m` | `< 25 m -> 65`; `250–1200 m -> 10` | `> 1200 m -> 5` |
| Javne storitve | `0–400 m` | `400–2000 m -> 15` | `> 2000 m -> 10` |
| Komunalna bližina | `20–250 m` | `250–1000 m -> 20` | `> 1000 m -> 10` |
| Raba tal | Odprto / trava (`95`) | Kmetijsko (`75`), gozd (`20`) | Voda / pozidano (`0`) |
| Naravne nevarnosti | Brez tveganja (`100`) | Poplave + plazljivost | Visoko tveganje (`0`) |

**Analiza občutljivosti (OAT ±20 % + 4 scenariji = 18 zagonov):**
$$w'_j = w_j \cdot \frac{1 - w'_k}{1 - w_k}$$
Spremlja delež scenarijev, v katerih kandidatna lokacija **#1** ostane na 1. mestu, ter občutljivost površine Razreda 5.
""",
    },
    "ws4_opn": {
        "label": "ℹ️ Matrika skladnosti in indeks IoU",
        "body": r"""
**4 razredi prostorskega prekrivanja** med $A_{\text{model}}$ ($S \ge S_{\text{prag}} \land M = 1$) in $A_{\text{OPN}}$ (`SS, SB, SK, SP` ter opcijsko `CU`):
1. **Skladno:** $A_{\text{model}} \cap A_{\text{OPN}}$
2. **Neizkoriščen potencial:** $A_{\text{model}} \setminus A_{\text{OPN}}$
3. **Konflikt / odstopanje:** $A_{\text{OPN}} \setminus A_{\text{model}}$
4. **Ostalo nestavbno:** zunaj obeh množic

**Ključni kazalniki skladnosti:**
$$\text{Skladnost OPN} = \frac{|A_{\text{model}} \cap A_{\text{OPN}}|}{|A_{\text{OPN}}|} \cdot 100\%, \quad \text{IoU (Jaccard)} = \frac{|A_{\text{model}} \cap A_{\text{OPN}}|}{|A_{\text{model}} \cup A_{\text{OPN}}|} \cdot 100\%$$

Odstopanja od modela so v praksi pogosto posledica varovanja **najboljših kmetijskih zemljišč (K1)**, **lastništva parcel**, **Nature 2000**, kulturne dediščine in strateških razvojnih usmeritev občine.
""",
    },
    "ws5_urban": {
        "label": "ℹ️ Urbanistični kazalniki (FZ, FI, FZP, PM)",
        "body": r"""
$$\text{FZ} = \frac{\sum A_{\text{tloris}}}{A_{\text{območja}}}, \quad \text{FI} = \frac{\sum \text{BTP}}{A_{\text{območja}}}, \quad \text{FZP} = \frac{A_{\text{zelenice}}}{A_{\text{območja}}} \cdot 100\%, \quad N_{\text{PM}} = \lceil N_{\text{stan.}} \cdot k_{\text{PM}} \rceil$$

- **FZ** (*faktor zazidanosti*): delež zazidanega tlorisa vseh stavb na območju.
- **FI** (*faktor izrabe*): razmerje med skupno bruto tlorisno površino (BTP) in površino območja.
- **FZP** (*delež zelenih in odprtih površin*): nepozidan in neutrjen del območja (po odštetju stavb, cest in površinskih parkirišč).
- **Parkirišča (`PM`):** `25 m² / PM` vključno z manevrskim prostorom (pri Zasnovi C je `75 %` PM lahko v podzemni garaži).
""",
    },
    "ws5_solar": {
        "label": "ℹ️ Urna osončenost in senčenje",
        "body": r"""
**Astronomska višina Sonca ($\alpha$) za geografsko širino $\varphi \approx 46^\circ\text{N}$:**
$$\sin \alpha = \sin\varphi \sin\delta + \cos\varphi \cos\delta \cos H$$
kjer je $\delta$ deklinacija Sonca ($-23.44^\circ$ zima, $0^\circ$ enakonočje, $+23.44^\circ$ poletje) in $H = (t - 12)\cdot 15^\circ$ urni kot.

**Dolžina sence objekta višine $H_{\text{obj}}$:**
$$L_s = \frac{H_{\text{obj}}}{\tan \alpha}$$

Integracija poteka po **vseh dnevnih urah** (`06:00–19:00`, kjer je $\alpha > 5^\circ$) z upoštevanjem senc predlaganih stavb, sosednjih OSM stavb (`shapely.STRtree`) ter senčenja **horizonta reliefa (DMR)**.
""",
    },
    "ws5_earthwork": {
        "label": "ℹ️ Izkopi, nasipi in bilanca materiala",
        "body": r"""
Na `2 m` bilinearno interpolirani submreži DMR pod delovnim platojem vsake stavbe (`+1 m` delovni pas) ločeno integriramo:
$$V_{\text{izkop}} = \sum_{z > z_{\text{plato}}} (z - z_{\text{plato}}) \cdot dA, \quad V_{\text{nasip}} = \sum_{z < z_{\text{plato}}} (z_{\text{plato}} - z) \cdot dA, \quad B = V_{\text{izkop}} - V_{\text{nasip}}$$

- **$B > 0$**: presežek izkopa (potreben odvoz zemljine).
- **$B < 0$**: primanjkljaj materiala (potreben dovoz nasipa).
- **Strategije platoja:** *Uravnotežen plato* (srednja kota — najmanjša bilanca), *Vkop na spodnjo koto*, *Nasip na zgornjo koto*.
""",
    },
    "ws5_lod_cityjson": {
        "label": "ℹ️ LoD 0–2, Topološka kontrola, 2D vs. 3D in CityJSON v2.0",
        "body": r"""
- **Ravni podrobnosti (LoD):**
  * **LoD 0:** 2D tlorisne projekcije na terenu.
  * **LoD 1:** ekstrudirani prizmatični volumni z ravno streho (`eave_height_m`).
  * **LoD 2:** arhitekturne strešne oblike (*dvokapnica, štirikapnica, enokapnica, ravna streha z atiko*) z eksplicitnimi semantičnimi ploskvami `GroundSurface`, `WallSurface`, `RoofSurface`.
- **5 topoloških pravil:** (1) prekrivanje stavb, (2) minimalni odmiki med stavbami in od meje, (3) dostop do ceste (`≤ 45 m`), (4) lega na terenu (`Δz ≤ 3,5 m`, naklon `≤ 20°`), (5) v celoti znotraj meje območja gradnje.
- **3D primerjalna ocena (Top 5, 2D vs. 3D):** `25 %` izpolnitev cilja stanovanj + `25 %` urna osončenost + `25 %` nizka zemeljska dela/stan. + `15 %` FZP + `10 %` topološka skladnost.
- **CityJSON v2.0 (`EPSG:3794`):** celoštevilsko kvantizirana oglišča (`transform.scale = [0.001, 0.001, 0.001]`), `geographicalExtent`, `Building` atributi in semantične ploskve za neposreden uvoz v **ninja.cityjson.org** ali **QGIS**.
""",
    },
}


def _render_methodology_popover(help_key: str, label: str | None = None) -> None:
    """Render a compact methodology/formula popover (graceful fallback to expander on older Streamlit)."""
    entry = _METHODOLOGY_HELP.get(help_key)
    if not entry:
        return
    btn_label = label or entry["label"]
    if hasattr(st, "popover"):
        with st.popover(btn_label, use_container_width=False):
            st.markdown(entry["body"])
    else:
        with st.expander(btn_label, expanded=False):
            st.markdown(entry["body"])


def _render_data_provenance_strip(bundle: dict[str, Any]) -> None:
    """Render compact Emerald (Uradni podatek) vs. Amber/Slate (Približek) provenance pills."""
    dp = bundle.get("data_provenance")
    if not isinstance(dp, dict) or not dp:
        dp = {
            "dmr": {
                "status": "official" if bundle.get("dem_is_official") else "proxy",
                "title_sl": "DMR",
                "source_label": "Uradni ARSO LiDAR DMR" if bundle.get("dem_is_official") else "Približek: Copernicus DEM 30 m",
            },
            "flood": {
                "status": "official" if "Uradni" in str(bundle.get("flood_provenance", "")) else "proxy",
                "title_sl": "Poplave",
                "source_label": str(bundle.get("flood_provenance") or "Približek: DEM + OSM vodotoki"),
            },
            "landslide": {
                "status": "official" if "Uradni" in str(bundle.get("landslide_provenance", "")) else "proxy",
                "title_sl": "Plazljivost",
                "source_label": str(bundle.get("landslide_provenance") or "Približek: naklon > 18°"),
            },
            "opn": {
                "status": "official" if bundle.get("opn_is_official") else "proxy",
                "title_sl": "OPN",
                "source_label": "Uradni občinski OPN (NRP)" if bundle.get("opn_is_official") else "Približek: OSM pozidava + 50 m pas",
            },
        }
    pills = []
    for key in ("dmr", "flood", "landslide", "opn", "infrastructure"):
        item = dp.get(key)
        if not item:
            continue
        is_off = item.get("status") == "official"
        if is_off:
            bg, bd, fg, dot = "#ECFDF5", "#6EE7B7", "#065F46", "🟢"
            tag = "Uradni podatek"
        else:
            bg, bd, fg, dot = "#FFFBEB", "#FDE68A", "#92400E", "🟡"
            tag = "Približek (odprti vir)"
        pills.append(
            f"<span title='{item.get('source_label', '')}' style='display:inline-flex;align-items:center;gap:5px;"
            f"background:{bg};border:1px solid {bd};color:{fg};border-radius:999px;padding:3px 10px;"
            f"font-size:11.5px;font-weight:600;white-space:nowrap;'>"
            f"{dot} <span>{item.get('title_sl', key)}:</span> "
            f"<span style='font-weight:500;'>{item.get('source_label', tag)}</span></span>"
        )
    st.markdown(
        f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin:0.35rem 0 0.65rem 0;'>{''.join(pills)}</div>",
        unsafe_allow_html=True,
    )


def _render_worldcover_legend() -> None:
    items = []
    for code in (10, 30, 40, 50, 80, 20, 60):
        spec = WORLDCOVER_CLASSES[code]
        r, g, b, _ = spec["rgba"]
        items.append(
            f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:12px;color:#334155;'>"
            f"<span style='width:12px;height:12px;border-radius:3px;background:rgb({r},{g},{b});display:inline-block;border:1px solid #cbd5e1;'></span>"
            f"{spec['label_sl']}</span>"
        )
    st.markdown(
        f"<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:7px 12px;margin-top:4px;'>{''.join(items)}</div>",
        unsafe_allow_html=True,
    )


@st.fragment
def _render_interactive_factor_map(
    bundle: dict[str, Any],
    bundle_id: str,
    *,
    default_layer: str = "solar_index",
    widget_prefix: str = "map",
    enable_click_aoi: bool = False,
) -> dict[str, Any] | None:
    """Interactive Leaflet factor map (height=470, Fullscreen + layer switcher + opacity slider) inside @st.fragment."""
    mg = bundle["master_grid"]
    available_layers = [
        lk for lk in LAYER_ORDER
        if (lk == "rgb" and bundle.get("rgb_ds") is not None) or (lk in bundle.get("rasters", {}))
    ]
    if default_layer not in available_layers and available_layers:
        default_layer = available_layers[0]

    c1, c2 = st.columns([2.2, 1.4])
    with c1:
        selected_layer = st.selectbox(
            "Prostorski sloj",
            options=available_layers,
            index=available_layers.index(default_layer) if default_layer in available_layers else 0,
            format_func=lambda k: SPATIAL_LAYER_SPECS[k]["label"],
            key=f"{widget_prefix}_layer_{bundle_id}",
        )
    with c2:
        opacity = st.slider(
            "Prosojnost sloja",
            min_value=0.15,
            max_value=1.0,
            value=0.78,
            step=0.05,
            key=f"{widget_prefix}_opacity_{bundle_id}",
        )

    uri, bounds, vmin, vmax = _get_cached_layer_overlay(bundle, bundle_id, selected_layer)
    overlays: list[dict[str, Any]] = []
    if uri and bounds:
        overlays.append(
            {
                "name": SPATIAL_LAYER_SPECS[selected_layer]["short"],
                "image": uri,
                "bounds": bounds,
                "opacity": float(opacity),
                "show": True,
                "zindex": 10,
            }
        )

    fmap = build_satellite_slippy_map(
        center_lat=mg["center_lat"],
        center_lon=mg["center_lon"],
        basemap_mode="satellite",
        overlay_layers=overlays,
        aoi_bbox_4326=mg["bbox_4326"],
        aoi_polygon_geojson=bundle.get("aoi_polygon_wgs84"),
        aoi_bbox_3794=mg["bbox_3794"],
        aoi_metric_crs="EPSG:3794",
        aoi_outline_label=f"Območje analize ({mg['municipality_label']}, D96/TM)",
        height=470,
        lang="sl",
        add_layer_control=False,
    )

    # Subtle service markers when viewing accessibility
    if selected_layer == "dist_services_m":
        services = bundle.get("vectors", {}).get("services") or []
        fg = folium.FeatureGroup(name="Javne storitve (OSM)", show=True)
        for svc in services[:80]:
            folium.CircleMarker(
                location=[svc["lat"], svc["lon"]],
                radius=4,
                color="#0F766E",
                fill=True,
                fill_color="#14B8A6",
                fill_opacity=0.85,
                tooltip=f"{svc['name']} ({svc['category']})",
            ).add_to(fg)
        fg.add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)

    if enable_click_aoi:
        map_ret = st_folium(
            fmap,
            height=480,
            width=None,
            use_container_width=True,
            returned_objects=["last_clicked"],
            key=f"{widget_prefix}_folium_{bundle_id}_{selected_layer}",
        )
    else:
        components.html(fmap.get_root().render(), height=480, scrolling=False)
        map_ret = None

    spec = SPATIAL_LAYER_SPECS[selected_layer]
    legend_slot = st.empty()
    if spec.get("discrete"):
        with legend_slot.container():
            _render_worldcover_legend()
    elif not spec.get("is_rgb"):
        cbar_html = build_horizontal_colorbar_html(
            cmap_name=str(spec["cmap"]),
            vmin=vmin,
            vmax=vmax,
            label=spec["label"],
            units=spec["unit"],
        )
        legend_slot.markdown(cbar_html, unsafe_allow_html=True)
    else:
        legend_slot.empty()

    return map_ret


# ---------------------------------------------------------------------------
# Part 2: MCDA Suitability Visuals & Interactive Studio Fragment
# ---------------------------------------------------------------------------
def _render_mcda_kpi_strip(mcda_res: dict[str, Any]) -> None:
    s = mcda_res["summary"]
    html = f"""
    <div class="gn-kpi-grid">
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Najprimernejše (Razred 5)</div>
        <div class="gn-kpi-value" style="color:#0F766E;">{s['class5_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">{s['class5_pct']:.1f} % območja (≥ 80 točk)</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Zelo primerno (Razred 4)</div>
        <div class="gn-kpi-value">{s['class4_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">{s['class4_pct']:.1f} % območja (65–80 točk)</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Izključeno (Omejitve)</div>
        <div class="gn-kpi-value">{s['excluded_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">{s['excluded_pct']:.1f} % območja</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Povprečna ocena</div>
        <div class="gn-kpi-value">{s['mean_score']:.1f} / 100</div>
        <div class="gn-kpi-sub">Najvišja: {s['max_score']:.1f}</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Najdenih kandidatov</div>
        <div class="gn-kpi-value">{s['num_candidates']}</div>
        <div class="gn-kpi-sub">Min. površina ≥ {s['min_area_ha']:.1f} ha</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _render_mcda_class_legend() -> None:
    items = []
    for cid in (5, 4, 3, 2, 1):
        spec = SUITABILITY_CLASSES[cid]
        items.append(
            f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:12px;color:#334155;'>"
            f"<span style='width:12px;height:12px;border-radius:3px;background:{spec['hex']};display:inline-block;border:1px solid #cbd5e1;'></span>"
            f"{spec['label_sl']}</span>"
        )
    st.markdown(
        f"<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:7px 12px;margin-top:4px;'>{''.join(items)}</div>",
        unsafe_allow_html=True,
    )


def _build_candidates_dataframe(candidates: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for c in candidates:
        ce, cn = c["centroid_d96"]
        rows.append(
            {
                "#": f"#{c['rank']}",
                "Lega": c.get("location_hint") or "-",
                "Površina [ha]": c["area_ha"],
                "Ocena (0–100)": c["mean_score"],
                "Naklon [°]": c["mean_slope_deg"] if c["mean_slope_deg"] is not None else "-",
                "Osončenost": c["mean_solar_index"] if c["mean_solar_index"] is not None else "-",
                "Gozd [%]": f"{c['forest_share_pct']:.0f} %" if c.get("forest_share_pct") is not None else "-",
                "Odd. ceste [m]": c["mean_dist_roads_m"] if c["mean_dist_roads_m"] is not None else "-",
                "Odd. storitve [m]": c["mean_dist_services_m"] if c["mean_dist_services_m"] is not None else "-",
                "D96/TM (E, N)": f"{ce:.0f}, {cn:.0f}",
            }
        )
    return pd.DataFrame(rows)


def _render_mcda_charts(mcda_res: dict[str, Any]) -> None:
    c_left, c_right = st.columns(2)
    with c_left:
        cls_rows = mcda_res["class_areas"]
        fig_cls = go.Figure(
            go.Bar(
                y=[r["short_sl"] for r in cls_rows],
                x=[r["area_ha"] for r in cls_rows],
                orientation="h",
                marker_color=[r["hex"] for r in cls_rows],
                text=[f"{r['area_ha']:.1f} ha ({r['pct_aoi']:.1f} %)" for r in cls_rows],
                textposition="auto",
            )
        )
        fig_cls.update_layout(
            title=dict(text="Površina po razredih primernosti [ha]", font=dict(size=13, color="#0F172A")),
            height=250,
            margin=dict(l=10, r=15, t=34, b=10),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Površina [ha]", gridcolor="#E2E8F0"),
            yaxis=dict(automargin=True),
        )
        st.plotly_chart(fig_cls, use_container_width=True)

    with c_right:
        excl_rows = [b for b in mcda_res["exclusion_breakdown"] if b["enabled"]]
        if excl_rows:
            fig_ex = go.Figure(
                go.Bar(
                    y=[b["label_sl"] for b in excl_rows],
                    x=[b["area_ha"] for b in excl_rows],
                    orientation="h",
                    marker_color="#E11D48",
                    text=[f"{b['area_ha']:.1f} ha ({b['pct_aoi']:.1f} %)" for b in excl_rows],
                    textposition="auto",
                )
            )
            fig_ex.update_layout(
                title=dict(text="Izključene površine po trdih omejitvah [ha]", font=dict(size=13, color="#0F172A")),
                height=250,
                margin=dict(l=10, r=15, t=34, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(title="Površina [ha]", gridcolor="#E2E8F0"),
                yaxis=dict(automargin=True),
            )
            st.plotly_chart(fig_ex, use_container_width=True)
        else:
            st.info("Vse trde omejitve so trenutno izklopljene.")


def _render_mcda_map_fragment(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any],
    run_id: str,
    *,
    widget_prefix: str = "mcda",
) -> None:
    """Interactive Leaflet MCDA map (height=470, Fullscreen + layer switcher + opacity + Top-5 candidate pins)."""
    mg = bundle["master_grid"]

    layer_choices: list[tuple[str, str]] = [
        ("suitability_class", "🎯 Skupna karta primernosti (5 razredov)"),
        ("suitability_score", "📊 Zvezna ocena primernosti (0–100)"),
        ("exclusion_mask", "🚫 Maska izključitev (Trde omejitve)"),
    ] + [(f"crit_{k}", f"🔎 Kriterij: {CRITERIA_META[k]['label_sl']} (0–100)") for k in CRITERIA_KEYS]

    choice_keys = [k for k, _ in layer_choices]
    choice_labels = {k: lbl for k, lbl in layer_choices}

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    m1, m2 = st.columns([2.2, 1.4])
    with m1:
        sel_layer = st.selectbox(
            "Prikazan MCDA sloj",
            options=choice_keys,
            index=0,
            format_func=lambda k: choice_labels[k],
            key=f"{widget_prefix}_layer_{run_id}",
        )
    with m2:
        opacity = st.slider(
            "Prosojnost sloja",
            min_value=0.15,
            max_value=1.0,
            value=0.80,
            step=0.05,
            key=f"{widget_prefix}_op_{run_id}",
        )

    cache: dict[str, Any] = st.session_state["overlay_cache"]
    ckey = f"mcda:{run_id}:{sel_layer}"
    if ckey in cache and cache[ckey][0] and cache[ckey][1]:
        uri, bounds = cache[ckey]
    else:
        if sel_layer == "suitability_class":
            uri, bounds = raster_to_map_overlay_png(
                mcda_res["suitability_class"],
                src_epsg="EPSG:3794",
                is_rgb=False,
                discrete_rgba_map=SUITABILITY_CLASS_RGBA_MAP,
                max_width=1400,
            )
        elif sel_layer == "suitability_score":
            uri, bounds = raster_to_map_overlay_png(
                mcda_res["suitability_score"],
                src_epsg="EPSG:3794",
                is_rgb=False,
                cmap_name="YlGnBu",
                vmin=0.0,
                vmax=100.0,
                max_width=1400,
            )
        elif sel_layer == "exclusion_mask":
            uri, bounds = raster_to_map_overlay_png(
                mcda_res["exclusion_da"],
                src_epsg="EPSG:3794",
                is_rgb=False,
                discrete_rgba_map=EXCLUSION_RGBA_MAP,
                max_width=1400,
            )
        else:
            crit_k = sel_layer.replace("crit_", "")
            crit_da = mcda_res["criteria"][crit_k]
            aoi_m = bundle.get("aoi_mask")
            if aoi_m is not None:
                aoi_b = np.asarray(aoi_m, dtype=bool)
                if aoi_b.shape == crit_da.shape:
                    crit_da = crit_da.where(aoi_b)
            uri, bounds = raster_to_map_overlay_png(
                crit_da,
                src_epsg="EPSG:3794",
                is_rgb=False,
                cmap_name="RdYlGn",
                vmin=0.0,
                vmax=100.0,
                max_width=1400,
            )
        cache[ckey] = (uri, bounds)

    overlays = [
        {
            "name": choice_labels[sel_layer],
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
        aoi_polygon_geojson=bundle.get("aoi_polygon_wgs84"),
        aoi_bbox_3794=mg["bbox_3794"],
        aoi_metric_crs="EPSG:3794",
        aoi_outline_label=f"Območje MCDA ({mg['municipality_label']}, D96/TM)",
        height=470,
        lang="sl",
        add_layer_control=False,
    )

    # Top-5 Candidate Sites outlines (crisp gold dashed) + high-contrast numbered circular badges (1–5)
    candidates = mcda_res.get("candidate_sites") or []
    is_small_fb = bool(mcda_res.get("used_small_pocket_fallback"))
    if candidates:
        fg_label = "🎯 Top manjši dopustni žepi (1–5)" if is_small_fb else "🎯 Top kandidatna območja (1–5)"
        fg_cands = folium.FeatureGroup(name=fg_label, show=True)
        for c in candidates:
            clat, clon = c["centroid_wgs84"]
            loc_h = c.get("location_hint") or ""
            loc_sep = f" · {loc_h}" if loc_h else ""
            tip = (
                f"<b>{c['rank']}. {c['label']} · {c['area_ha']:.2f} ha · Ocena {c['mean_score']:.1f}{loc_sep}</b><br>"
                f"Naklon: {c['mean_slope_deg']}° · Osonč.: {c['mean_solar_index']}/100"
            )
            if c.get("polygon_wgs84"):
                folium.GeoJson(
                    {"type": "Feature", "geometry": c["polygon_wgs84"], "properties": {"label": c["label"]}},
                    style_function=lambda _feat: {
                        "color": "#FACC15",
                        "weight": 2.6,
                        "dashArray": "5, 4",
                        "fillColor": "#FFFFFF",
                        "fillOpacity": 0.14,
                    },
                    tooltip=tip,
                ).add_to(fg_cands)

            pin_bg = "#0F766E" if c.get("is_small_pocket_fallback") else "#0F172A"
            pin_html = (
                f"<div style='background:{pin_bg};color:#FFFFFF;border:2.5px solid #FFFFFF;"
                f"border-radius:999px;width:30px;height:30px;line-height:25px;text-align:center;"
                f"font-weight:800;font-size:13px;box-shadow:0 2px 8px rgba(15,23,42,0.55);'>{c['rank']}</div>"
            )
            folium.Marker(
                location=[clat, clon],
                icon=folium.DivIcon(html=pin_html, icon_size=(30, 30), icon_anchor=(15, 15)),
                tooltip=tip,
            ).add_to(fg_cands)
        fg_cands.add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    if is_small_fb and mcda_res.get("small_pocket_badge_sl"):
        st.markdown(
            f"<div style='margin:2px 0 6px 0;padding:6px 12px;border-radius:8px;background:#F0FDFA;"
            f"border:1px solid #99F6E4;color:#0F766E;font-size:12.5px;font-weight:600;'>"
            f"📍 {mcda_res['small_pocket_badge_sl']}</div>",
            unsafe_allow_html=True,
        )
        if mcda_res.get("strict_min_area_warning_sl"):
            st.caption(f"⚠️ {mcda_res['strict_min_area_warning_sl']}")
    components.html(fmap.get_root().render(), height=480, scrolling=False)

    legend_slot = st.empty()
    if sel_layer == "suitability_class":
        with legend_slot.container():
            _render_mcda_class_legend()
    elif sel_layer == "exclusion_mask":
        legend_slot.markdown(
            "<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:7px 12px;margin-top:4px;font-size:12px;color:#334155;'>"
            "<span style='display:inline-block;width:12px;height:12px;background:#E11D48;border-radius:3px;margin-right:6px;vertical-align:middle;'></span>"
            "Izključeno območje (trda omejitev — gradnja ni dopustna)</div>",
            unsafe_allow_html=True,
        )
    else:
        cmap = "YlGnBu" if sel_layer == "suitability_score" else "RdYlGn"
        legend_slot.markdown(
            build_horizontal_colorbar_html(
                cmap_name=cmap,
                vmin=0.0,
                vmax=100.0,
                title=choice_labels[sel_layer],
                unit="točk",
            ),
            unsafe_allow_html=True,
        )


def _render_permissibility_section(
    bundle: dict[str, Any],
    *,
    widget_prefix: str = "perm",
    show_map_expanded: bool = True,
) -> dict[str, Any]:
    """Render the 4-category 'Dopustnost stanovanjske gradnje' map + 5-status legal regime audit table."""
    typo_keys = ["A", "B", "C"]
    cur_typo = st.session_state.get("building_typology", "A")
    if cur_typo not in typo_keys:
        cur_typo = "A"

    t_c1, t_c2 = st.columns([2.2, 1.2])
    with t_c1:
        chosen_typo = st.pills(
            "Tipologija načrtovanih stavb (presoja po PNRP / PIP)",
            options=typo_keys,
            default=cur_typo,
            format_func=lambda k: BUILDING_TYPOLOGY_SPECS[k]["label_sl"],
            key=f"{widget_prefix}_typo_pills_{st.session_state.get('bundle_id', 'b')}",
        ) or cur_typo
        if chosen_typo != st.session_state.get("building_typology"):
            st.session_state["building_typology"] = chosen_typo
    with t_c2:
        perm_op = st.slider(
            "Prosojnost karte dopustnosti",
            min_value=0.25,
            max_value=0.95,
            value=0.72,
            step=0.05,
            key=f"{widget_prefix}_perm_op_{st.session_state.get('bundle_id', 'b')}",
        )

    eff_opn_gdf = st.session_state.get("opn_uploaded_gdf")
    perm_res = evaluate_permissibility_map(
        bundle,
        opn_gdf=eff_opn_gdf,
        building_typology=chosen_typo,
        include_mixed_cu=bool(st.session_state.get("opn_include_cu", True)),
    )
    st.session_state["permissibility_result"] = perm_res

    pm = perm_res["metrics"]
    if not perm_res["has_official_opn"]:
        st.warning(
            "⚠️ **Uradni OPN za to območje ni naložen.** V Načinu 1 (*Načrtovanje v skladu s prostorskimi akti*) "
            "se informativni proxy OPN **NE uporablja** kot nadomestilo za pravno presojo — nepreverjena območja so označena kot "
            "**SIVA (manjkajoči podatki)** in izključena iz samodejne izbire lokacij. Uradni OPN naložite v Delovnem prostoru 4 "
            "ali v stranski vrstici."
        )
        _render_switch_to_mode2_button(f"{widget_prefix}_no_opn")
    elif float(pm.get("zelena_ha", 0.0)) <= 0.0:
        st.warning(
            "⚠️ **V Načinu 1 je na tem območju `0,0 ha` dopustnih (ZELENIH) površin za izbrano tipologijo.** "
            "Preverite drugo tipologijo stavb ali nadaljujte v Načinu 2 brez obveznega OPN."
        )
        _render_switch_to_mode2_button(f"{widget_prefix}_zero_ha")

    st.markdown(
        f"""
        <div class="gn-kpi-grid">
          <div class="gn-kpi-card">
            <div class="gn-kpi-label">ZELENA (Dopustno · Tip {chosen_typo})</div>
            <div class="gn-kpi-value" style="color:#16A34A;">{pm['zelena_ha']:.1f} ha</div>
            <div class="gn-kpi-sub">{pm['zelena_pct']:.1f} % območja — vstopa v MCDA</div>
          </div>
          <div class="gn-kpi-card">
            <div class="gn-kpi-label">RUMENA (Pogojno / preveritve)</div>
            <div class="gn-kpi-value" style="color:#CA8A04;">{pm['rumena_ha']:.1f} ha</div>
            <div class="gn-kpi-sub">{pm['rumena_pct']:.1f} % — izključeno iz samod. izbire</div>
          </div>
          <div class="gn-kpi-card">
            <div class="gn-kpi-label">RDEČA (Prepoved / nedopustno)</div>
            <div class="gn-kpi-value" style="color:#DC2626;">{pm['rdeca_ha']:.1f} ha</div>
            <div class="gn-kpi-sub">{pm['rdeca_pct']:.1f} % — pravno/prostorsko izključeno</div>
          </div>
          <div class="gn-kpi-card">
            <div class="gn-kpi-label">SIVA (Manjkajoči podatki)</div>
            <div class="gn-kpi-value" style="color:#64748B;">{pm['siva_ha']:.1f} ha</div>
            <div class="gn-kpi-sub">{pm['siva_pct']:.1f} % — ni dovolj podatkov za presojo</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("🗺️ Karta: Dopustnost stanovanjske gradnje (4 kategorije + vpogled v območja)", expanded=show_map_expanded):
        pmap = build_permissibility_map(bundle, perm_res, opacity=float(perm_op), height=500)
        components.html(pmap.get_root().render(), height=515, scrolling=False)
        leg_items = "".join(
            f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:14px;font-size:12px;color:#334155;'>"
            f"<span style='width:12px;height:12px;border-radius:3px;background:{DOPUSTNOST_CLASSES[c]['hex']};"
            f"display:inline-block;border:1px solid #cbd5e1;'></span>{DOPUSTNOST_CLASSES[c]['label_sl']}</span>"
            for c in (1, 2, 3, 4)
        )
        st.markdown(
            f"<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:8px 12px;margin-top:4px;'>{leg_items}</div>",
            unsafe_allow_html=True,
        )

    with st.expander("📜 Pregled preverjenih pravnih in prostorskih režimov (5 pravnih statusov)", expanded=False):
        reg_rows = []
        for r in perm_res["regime_summary"]:
            st_meta = LEGAL_STATUS_SPECS.get(r["legal_status"], LEGAL_STATUS_SPECS["missing_data"])
            reg_rows.append(
                {
                    "Pravni / prostorski režim": r["regime_sl"],
                    "Pravni status": f"{st_meta['badge']} {st_meta['label_sl']}",
                    "Površina [ha]": r["area_ha"],
                    "Vir podatkov": r["source"],
                    "Pojasnilo / opomba": r["note"],
                }
            )
        st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)

    return perm_res


@st.fragment
def _render_mcda_workspace_studio(bundle: dict[str, Any]) -> None:
    """Instant, @st.fragment-powered MCDA Studio in Workspace 3 supporting Mode 1 (legal-first) and Mode 2 (OPN-free)."""
    app_mode = st.session_state.get("app_mode", "compliant")
    is_mode1 = app_mode == "compliant"

    _render_active_mode_badge(
        "Najprej presoja dopustnosti (samo ZELENA v MCDA)"
        if is_mode1
        else "Neodvisna MCDA brez OPN (OPN se vrednoti ločeno v 4. zavihku)"
    )
    _render_methodology_popover("ws3_mcda")

    # In Mode 1, STEP 1 is ALWAYS the Permissibility Map (Dopustnost stanovanjske gradnje) BEFORE MCDA!
    perm_res: dict[str, Any] | None = None
    if is_mode1:
        st.markdown("#### ⚖️ Korak 1: Dopustnost stanovanjske gradnje (OPN / EUP / tipologija / pravni režimi)")
        perm_res = _render_permissibility_section(bundle, widget_prefix="ws3_perm", show_map_expanded=True)
        st.markdown("#### 🎯 Korak 2: Večkriterijska analiza primernosti (samo na ZELENIH dopustnih površinah)")
    else:
        st.info(
            "🔍 **Način 2 — Vrednotenje smiselnosti OPN:** OPN je strogo izključen iz omejitev in uteži MCDA. "
            "Model ocenjuje prostor izključno po naravnih, infrastrukturnih in tehničnih kriterijih."
        )

    preset_keys = list(MCDA_PRESETS.keys())
    preset_labels = {k: MCDA_PRESETS[k]["short_sl"] for k in preset_keys}

    chosen_preset = st.pills(
        "Scenarij načrtovanja",
        options=preset_keys,
        default=st.session_state["mcda_preset_key"] if st.session_state["mcda_preset_key"] in preset_keys else "balanced",
        format_func=lambda k: preset_labels[k],
        key="mcda_preset_pills",
    )
    if chosen_preset and chosen_preset != st.session_state["mcda_preset_key"]:
        _apply_mcda_preset(chosen_preset)

    col_ctrl, col_vis = st.columns([1.05, 2.25], gap="large")

    with col_ctrl:
        st.markdown("#### ⚖️ Uteži kriterijev")
        raw_weights: dict[str, float] = {}
        preview_raw = {k: float(st.session_state.get(f"mcda_w_{k}", DEFAULT_WEIGHTS[k])) for k in CRITERIA_KEYS}
        preview_norm = normalize_weights(preview_raw)

        for k in CRITERIA_KEYS:
            pct_live = preview_norm[k] * 100.0
            raw_weights[k] = float(
                st.slider(
                    f"{CRITERIA_META[k]['short_sl']}  —  **{pct_live:.0f} %**",
                    min_value=0,
                    max_value=50,
                    step=1,
                    key=f"mcda_w_{k}",
                    help=CRITERIA_META[k]["desc_sl"],
                )
            )

        with st.expander("🚫 Trde omejitve (Maska izključitve)", expanded=True):
            if is_mode1:
                st.caption("🔒 V Načinu 1 zakonskih prepovedi in maske dopustnosti (`ZELENA`) ni mogoče izklopiti.")
                c_b = st.checkbox(
                    "🔒 Obstoječe stavbe in pozidava",
                    value=True,
                    disabled=True,
                    help="Zaklenjeno v Načinu 1: obstoječih stavb ni mogoče izklopiti.",
                    key="mcda_c_lock_bldg",
                )
                c_w = st.checkbox(
                    "🔒 Vodna telesa in priobalno območje",
                    value=True,
                    disabled=True,
                    help="Zaklenjeno v Načinu 1: vodnih teles in zakonskih omejitev ni mogoče izklopiti.",
                    key="mcda_c_lock_water",
                )
                c_fl = st.checkbox(
                    "🔒 Poplavna nevarnost",
                    value=True,
                    disabled=True,
                    help="Zaklenjeno v Načinu 1: poplavno ogroženih območij ni mogoče izklopiti.",
                    key="mcda_c_lock_flood",
                )
                c_ls = st.checkbox(
                    "🔒 Plazljivost terena",
                    value=True,
                    disabled=True,
                    help="Zaklenjeno v Načinu 1: plazljivih območij ni mogoče izklopiti.",
                    key="mcda_c_lock_land",
                )
            else:
                c_b = st.checkbox("Obstoječe stavbe in pozidava", key="mcda_c_exclude_existing_buildings")
                c_w = st.checkbox("Vodotoki (orientacijski priobalni pas)", key="mcda_c_exclude_water")
                c_fl = st.checkbox("Poplavna nevarnost", key="mcda_c_exclude_flood_zones")
                c_ls = st.checkbox("Plazljivost terena", key="mcda_c_exclude_landslide_zones")

            c_st = st.checkbox("Strma pobočja", key="mcda_c_exclude_steep_slopes")
            max_slp = st.slider(
                "Največji dovoljeni naklon [°]",
                min_value=8.0,
                max_value=30.0,
                step=1.0,
                key="mcda_c_max_slope_deg",
                disabled=not c_st,
            )
            c_fo = st.checkbox("🌲 Varstvo gozdov (izključi gozd)", key="mcda_c_exclude_forest")

        min_area_ha = st.slider(
            "Min. površina kandidatnega območja [ha]",
            min_value=0.1,
            max_value=5.0,
            step=0.1,
            key="mcda_min_area_ha",
        )

    constraints = {
        "exclude_existing_buildings": c_b,
        "exclude_water": c_w,
        "exclude_flood_zones": c_fl,
        "exclude_landslide_zones": c_ls,
        "exclude_steep_slopes": c_st,
        "max_slope_deg": float(max_slp),
        "exclude_forest": c_fo,
    }

    active_typo = st.session_state.get("building_typology", "A")
    mcda_res = run_mcda_analysis(
        bundle,
        weights=raw_weights,
        constraints=constraints,
        min_area_ha=float(min_area_ha),
        min_score=70.0,
        top_n=5,
        preset_key=st.session_state["mcda_preset_key"],
        mode=app_mode,
        building_typology=active_typo,
        permissibility_result=perm_res,
        opn_gdf=st.session_state.get("opn_uploaded_gdf"),
    )
    run_sig = (
        f"{st.session_state['bundle_id']}_{app_mode}_{active_typo}_"
        f"{hash((tuple(round(v, 1) for v in raw_weights.values()), tuple(constraints.items()), round(float(min_area_ha), 2))) & 0xFFFFFF:x}"
    )
    st.session_state["mcda_result"] = mcda_res
    st.session_state["mcda_run_id"] = run_sig

    with col_vis:
        _render_data_provenance_strip(bundle)
        _render_mcda_kpi_strip(mcda_res)
        _render_mcda_map_fragment(bundle, mcda_res, run_sig, widget_prefix="ws3_mcda")

        st.markdown("#### 🎯 Najboljša kandidatna območja (do 5)")
        candidates = mcda_res["candidate_sites"]
        if candidates:
            cand_df = _build_candidates_dataframe(candidates)
            st.dataframe(cand_df, use_container_width=True, hide_index=True)

            cand_opts = [f"#{c['rank']} — {c['area_ha']:.2f} ha (ocena {c['mean_score']:.1f}/100)" for c in candidates]
            sel_cand_lbl = st.selectbox(
                "🎯 Izberi kandidatno območje za 3D zasnovo (Del 4)",
                options=cand_opts,
                index=0,
                key="ws3_selected_candidate_box",
            )
            sel_idx = cand_opts.index(sel_cand_lbl)
            st.session_state["selected_candidate_site"] = candidates[sel_idx]
        else:
            st.error(f"🚫 {mcda_res.get('no_candidate_message') or NO_CANDIDATE_MESSAGE_SL}")
            eff_perm_for_diag = perm_res or mcda_res.get("permissibility_result") or {}
            zelena_ha = float((eff_perm_for_diag.get("metrics") or {}).get("zelena_ha", 0.0))
            if zelena_ha > 0.0 and len(candidates) == 0:
                min_ha = float(min_area_ha)
                frag_diag = mcda_res.get("fragmentation_diagnostic_sl") or (
                    f"V občini je sicer {zelena_ha:.1f} ha potencialno dopustnih (zelenih) površin, "
                    f"vendar noben posamezni strnjen sklop ne dosega minimalne zahtevane velikosti kandidata ({min_ha:.1f} ha). "
                    "Zmanjšajte drsnik 'Min. površina kandidatnega območja [ha]' ali preverite razpršenost v tabeli spodaj."
                )
                st.info(f"ℹ️ {frag_diag}")
            if is_mode1:
                _render_switch_to_mode2_button("ws3_mcda_empty")
            eb_rows = [
                {
                    "Razlog izključitve": r["label_sl"],
                    "Vir / tip sloja": r.get("source_type_sl") or "Prostorski sloj",
                    "Površina [ha]": r["area_ha"],
                    "Delež območja [%]": r["pct_aoi"],
                }
                for r in (mcda_res.get("exclusion_breakdown") or [])
                if r.get("area_ha", 0) > 0
            ]
            if eb_rows:
                st.markdown("##### Pregled razlogov izključitve")
                flood_off = bool(bundle.get("flood_is_official")) or (
                    "uradni" in str(bundle.get("flood_provenance") or "").lower()
                )
                land_off = bool(bundle.get("landslide_is_official")) or (
                    "uradni" in str(bundle.get("landslide_provenance") or "").lower()
                )
                proxy_parts = []
                if not flood_off:
                    proxy_parts.append("poplave (DEM + vodotoki)")
                if not land_off:
                    proxy_parts.append("plazljivost (naklon DEM)")
                if proxy_parts:
                    proxy_note = (
                        f"informativne približke na podlagi DEM ({', '.join(proxy_parts)}), "
                        "saj uradni sloj DRSV/GeoZS ni naložen."
                    )
                else:
                    proxy_note = "uradne naložene sloje nevarnosti (DRSV/GeoZS) ter kartografske/DMR omejitve."
                st.caption(
                    f"ℹ️ **Opomba k virom:** Tabela ločuje **uradni OPN sloj** (pravne kategorije RDEČA / RUMENA / SIVA) "
                    f"in **tehnične oz. naravne omejitve** — slednje trenutno vključujejo {proxy_note}"
                )
                st.dataframe(pd.DataFrame(eb_rows), use_container_width=True, hide_index=True)

        # Geoinformatics II: Interactive MCDA Sensitivity Analysis (OAT ±% + 4 Scenarios)
        with st.expander("📈 Analiza občutljivosti MCDA (Stabilnost izbora lokacij)", expanded=False):
            sa_c1, sa_c2 = st.columns([1.2, 1.8])
            with sa_c1:
                pert_choice = st.pills(
                    "Stopnja perturbacije uteži (OAT)",
                    options=[10, 20, 30],
                    default=20,
                    format_func=lambda v: f"±{v} %",
                    key="ws3_sens_pert_pills",
                ) or 20
            with sa_c2:
                st.markdown("<div style='height:22px;'></div>", unsafe_allow_html=True)
                run_sens_btn = st.button(
                    f"🔬 Zaženi analizo občutljivosti (±{pert_choice} % uteži + scenariji)",
                    key="ws3_run_sens_btn",
                    type="primary",
                    use_container_width=True,
                )

            sens_cache_key = f"sens:{run_sig}:{pert_choice}"
            if run_sens_btn:
                sens_res = run_mcda_sensitivity_analysis(
                    bundle,
                    base_weights=raw_weights,
                    constraints=constraints,
                    base_candidates=candidates,
                    perturbation_pct=float(pert_choice),
                    criteria_override=mcda_res.get("criteria"),
                    exclusion_mask_override=mcda_res.get("exclusion_mask"),
                )
                st.session_state["mcda_sensitivity_result"] = sens_res
                st.session_state["mcda_sensitivity_key"] = sens_cache_key

            sens_res = (
                st.session_state.get("mcda_sensitivity_result")
                if st.session_state.get("mcda_sensitivity_key") == sens_cache_key
                else None
            )
            if sens_res is not None:
                mi = sens_res.get("most_influential_criterion") or {}
                c5_min, c5_max = sens_res["class5_area_range_ha"]
                st.markdown(
                    f"""
                    <div class="gn-kpi-grid">
                      <div class="gn-kpi-card">
                        <div class="gn-kpi-label">Stabilnost zmagovalca (#1)</div>
                        <div class="gn-kpi-value" style="color:#0F766E;">{sens_res['top1_stability_pct']:.1f} %</div>
                        <div class="gn-kpi-sub">Ohrani 1. mesto v vseh testih</div>
                      </div>
                      <div class="gn-kpi-card">
                        <div class="gn-kpi-label">Najbolj vpliven kriterij</div>
                        <div class="gn-kpi-value" style="font-size:1.0rem;">{mi.get('label_sl', '-')}</div>
                        <div class="gn-kpi-sub">Δ Razred 5: {mi.get('delta_class5_ha', 0.0):.1f} ha</div>
                      </div>
                      <div class="gn-kpi-card">
                        <div class="gn-kpi-label">Testiranih scenarijev</div>
                        <div class="gn-kpi-value">{sens_res['n_scenarios']}</div>
                        <div class="gn-kpi-sub">14 OAT (±{int(sens_res['perturbation_pct'])} %) + 4 scenariji</div>
                      </div>
                      <div class="gn-kpi-card">
                        <div class="gn-kpi-label">Razpon Razreda 5</div>
                        <div class="gn-kpi-value">{c5_min:.1f}–{c5_max:.1f} ha</div>
                        <div class="gn-kpi-sub">Osnova: {sens_res['base_class5_ha']:.1f} ha</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                ch_s1, ch_s2 = st.columns(2)
                with ch_s1:
                    runs = sens_res["scenario_runs"]
                    c_lbls = sens_res["candidate_labels"]
                    if c_lbls and runs:
                        z_mat = [[r["ranks"][ci] for r in runs] for ci in range(len(c_lbls))]
                        fig_hm = go.Figure(
                            go.Heatmap(
                                z=z_mat,
                                x=[r["label_sl"] for r in runs],
                                y=c_lbls,
                                colorscale="Teal_r",
                                zmin=1,
                                zmax=max(2, len(c_lbls)),
                                text=z_mat,
                                texttemplate="#%{text}",
                                colorbar=dict(title="Rang", dtick=1),
                            )
                        )
                        fig_hm.update_layout(
                            title="Stabilnost rangov (#1–#5) po scenarijih",
                            height=300,
                            margin=dict(l=10, r=10, t=36, b=80),
                            xaxis=dict(tickangle=-40, tickfont=dict(size=10)),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_hm, use_container_width=True)
                with ch_s2:
                    s_crit = sens_res["sensitivity_by_criterion"]
                    if s_crit:
                        s_rev = list(reversed(s_crit))
                        fig_tor = go.Figure()
                        fig_tor.add_trace(
                            go.Bar(
                                y=[r["label_sl"] for r in s_rev],
                                x=[r["signed_delta_ha_plus"] for r in s_rev],
                                orientation="h",
                                name=f"+{int(sens_res['perturbation_pct'])} % utež",
                                marker_color="#0F766E",
                            )
                        )
                        fig_tor.add_trace(
                            go.Bar(
                                y=[r["label_sl"] for r in s_rev],
                                x=[r["signed_delta_ha_minus"] for r in s_rev],
                                orientation="h",
                                name=f"-{int(sens_res['perturbation_pct'])} % utež",
                                marker_color="#F97316",
                            )
                        )
                        fig_tor.update_layout(
                            title="Tornado graf: Δ površine Razreda 5 [ha]",
                            barmode="overlay",
                            height=300,
                            margin=dict(l=10, r=10, t=36, b=35),
                            xaxis_title="Sprememba površine Razreda 5 [ha]",
                            legend=dict(orientation="h", y=1.12, x=0.0),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_tor, use_container_width=True)

                stab_df = pd.DataFrame(sens_res["candidate_stability"])
                if not stab_df.empty:
                    st.dataframe(stab_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "💾 Prenesi analizo občutljivosti (.csv)",
                        data=stab_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"geonaselje_obcutljivost_{get_elaborat_municipality_slug(bundle)}.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key="ws3_dl_sens_csv",
                    )
            else:
                st.caption("Kliknite zgornji gumb za hiter izračun 18 scenarijev občutljivosti (14 OAT perturbacij + 4 scenariji načrtovanja).")

        _render_mcda_charts(mcda_res)

        exp1, exp2 = st.columns(2)
        with exp1:
            try:
                tif_bytes = export_to_geotiff_bytes(mcda_res["suitability_score"])
                st.download_button(
                    "💾 Prenesi karto primernosti kot GeoTIFF (D96/TM)",
                    data=tif_bytes,
                    file_name=f"geonaselje_mcda_{get_elaborat_municipality_slug(bundle)}_d96tm.tif",
                    mime="image/tiff",
                    use_container_width=True,
                )
            except Exception as exc:
                st.caption(f"GeoTIFF izvoz ni na voljo: {exc}")
        with exp2:
            csv_data = _build_candidates_dataframe(candidates).to_csv(index=False).encode("utf-8") if candidates else b""
            st.download_button(
                "💾 Prenesi tabelo kandidatov (.csv)",
                data=csv_data,
                file_name=f"geonaselje_kandidati_{get_elaborat_municipality_slug(bundle)}.csv",
                mime="text/csv",
                disabled=not bool(candidates),
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Part 3: OPN Concordance Visuals & Interactive Workspace 4 Studio
# ---------------------------------------------------------------------------
def _render_opn_kpi_strip(opn_res: dict[str, Any]) -> None:
    m = opn_res["metrics"]
    if not opn_res.get("is_actual_opn_evaluation", True):
        st.warning(
            "⚠️ **Uradni OPN ni naložen — to NI vrednotenje občinskega OPN.** "
            "Samostojna neodvisna MCDA je na voljo v 3. zavihku; za dejansko vrednotenje skladnosti in IoU naložite uradni OPN zgoraj."
        )
        return
    html = f"""
    <div class="gn-kpi-grid">
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Skladnost OPN (brez manjk.)</div>
        <div class="gn-kpi-value" style="color:#16A34A;">{m['opn_validated_pct']:.1f} %</div>
        <div class="gn-kpi-sub">OPN stan.: {m['opn_residential_ha']:.1f} ha (že pozidano: {m.get('already_builtup_opn_ha', 0.0):.1f} ha)</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">ZELENA (Skladno)</div>
        <div class="gn-kpi-value" style="color:#16A34A;">{m['concordant_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">Pokritost modela: {m['model_covered_by_opn_pct']:.1f} %</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">MODRA (Potencial zunaj OPN)</div>
        <div class="gn-kpi-value" style="color:#2563EB;">{m['potential_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">Nepozidano + model primerno</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">ORANŽNA (Odstopanje OPN)</div>
        <div class="gn-kpi-value" style="color:#F97316;">{m['conflict_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">Nepozidano OPN + nižja ocena</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Indeks prekrivanja (IoU)</div>
        <div class="gn-kpi-value">{m['jaccard_iou_pct']:.1f} %</div>
        <div class="gn-kpi-sub">Manjkajoči: {m.get('missing_data_ha', 0.0):.1f} ha (izklj. iz IoU)</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _render_opn_legend() -> None:
    items = []
    for cid in (1, 2, 3, 4, 5):
        spec = CONCORDANCE_CLASSES[cid]
        items.append(
            f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:12px;color:#334155;'>"
            f"<span style='width:12px;height:12px;border-radius:3px;background:{spec['hex']};display:inline-block;border:1px solid #cbd5e1;'></span>"
            f"{spec['short_sl']}</span>"
        )
    st.markdown(
        f"<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:7px 12px;margin-top:4px;'>{''.join(items)}</div>",
        unsafe_allow_html=True,
    )


def _render_opn_map_fragment(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any] | None,
    opn_res: dict[str, Any],
    run_id: str,
    *,
    widget_prefix: str = "opn",
    default_opacity: float = 0.60,
) -> None:
    """Interactive Leaflet 5-class OPN Concordance Map (height=470, Fullscreen + overlay toggles)."""
    mg = bundle["master_grid"]

    c1, c2 = st.columns([1.6, 1.4])
    with c1:
        opacity = st.slider(
            "Prosojnost karte skladnosti",
            min_value=0.20,
            max_value=0.85,
            value=float(default_opacity),
            step=0.05,
            key=f"{widget_prefix}_op_{run_id}",
        )
    with c2:
        st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
        show_pins = st.checkbox("Prikaži točke potenciala in kandidatov", value=True, key=f"{widget_prefix}_pins_{run_id}")

    cache: dict[str, Any] = st.session_state["overlay_cache"]
    ckey = f"opn:{run_id}:conc"
    if ckey in cache and cache[ckey][0] and cache[ckey][1]:
        uri, bounds = cache[ckey]
    else:
        uri, bounds = raster_to_map_overlay_png(
            opn_res["concordance_class"],
            src_epsg="EPSG:3794",
            is_rgb=False,
            discrete_rgba_map=CONCORDANCE_RGBA_MAP,
            max_width=1400,
        )
        cache[ckey] = (uri, bounds)

    overlays = [
        {
            "name": "🏛️ Vrednotenje OPN (4 razredi + manjkajoči)",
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
        aoi_polygon_geojson=bundle.get("aoi_polygon_wgs84"),
        aoi_bbox_3794=mg["bbox_3794"],
        aoi_metric_crs="EPSG:3794",
        aoi_outline_label=f"Območje OPN primerjave ({mg['municipality_label']}, D96/TM)",
        height=470,
        lang="sl",
        add_layer_control=False,
    )

    # Optional official OPN residential outlines
    res_gj = opn_res.get("residential_geojson") or {}
    if res_gj.get("features"):
        fg_opn = folium.FeatureGroup(name="📐 Meje stanovanjskih površin OPN", show=True)
        folium.GeoJson(
            res_gj,
            style_function=lambda _f: {
                "color": "#0F172A",
                "weight": 1.4,
                "fillOpacity": 0.0,
            },
        ).add_to(fg_opn)
        fg_opn.add_to(fmap)

    if show_pins:
        pots = opn_res.get("top_potential_zones") or []
        if pots:
            fg_pot = folium.FeatureGroup(name="🔵 Top neizkoriščeni potenciali", show=True)
            for p in pots:
                clat, clon = p["centroid_wgs84"]
                pin_html = (
                    f"<div style='background:#2563EB;color:#FFFFFF;border:2px solid #FFFFFF;"
                    f"border-radius:999px;width:26px;height:26px;line-height:22px;text-align:center;"
                    f"font-weight:700;font-size:11px;box-shadow:0 2px 5px rgba(15,23,42,0.35);'>P{p['rank']}</div>"
                )
                folium.Marker(
                    location=[clat, clon],
                    icon=folium.DivIcon(html=pin_html, icon_size=(26, 26), icon_anchor=(13, 13)),
                    tooltip=f"<b>{p['label']}</b><br>Površina: {p['area_ha']:.2f} ha<br>MCDA ocena: {p['mean_score']:.1f}/100",
                ).add_to(fg_pot)
            fg_pot.add_to(fmap)

        cands = (mcda_res or {}).get("candidate_sites") or []
        if cands:
            fg_mcda = folium.FeatureGroup(name="🎯 Top-5 MCDA kandidatov (1–5)", show=True)
            for c in cands:
                clat, clon = c["centroid_wgs84"]
                pin_html = (
                    f"<div style='background:#0F766E;color:#FFFFFF;border:2px solid #FFFFFF;"
                    f"border-radius:999px;width:28px;height:28px;line-height:24px;text-align:center;"
                    f"font-weight:800;font-size:12px;box-shadow:0 2px 6px rgba(15,23,42,0.45);'>{c['rank']}</div>"
                )
                folium.Marker(
                    location=[clat, clon],
                    icon=folium.DivIcon(html=pin_html, icon_size=(28, 28), icon_anchor=(14, 14)),
                    tooltip=f"<b>{c['rank']}. {c['label']}</b><br>Površina: {c['area_ha']:.2f} ha<br>Ocena: {c['mean_score']:.1f}/100",
                ).add_to(fg_mcda)
            fg_mcda.add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    components.html(fmap.get_root().render(), height=480, scrolling=False)
    _render_opn_legend()


def _render_opn_download_guide() -> None:
    """Render concise, scannable Slovenian OPN download instructions beside/below OPN uploaders."""
    with st.expander("📖 Navodila: Kako prenesti uradni OPN (namensko rabo prostora)?", expanded=False):
        st.markdown(
            """
1. **Vir 1 — PIS (Prostorski informacijski sistem):** [https://pis.eprostor.gov.si/pis/prenos-podatkov](https://pis.eprostor.gov.si/pis/prenos-podatkov) → *Občinsko načrtovanje* → *Občinski prostorski načrt* → **Zaključeni akti - namenska raba prostora**.
2. **Vir 2 — eProstor JGP (GURS):** [https://ipi.eprostor.gov.si/jgp/](https://ipi.eprostor.gov.si/jgp/) → *Prostorski akti / Namenska raba prostora (OPN)* → prenesite sloj za izbrano občino.
3. **Podprti formati za uvoz:** `.gpkg` (*GeoPackage — priporočeno, podprt tudi 666 MB celoten sloj Slovenije `nrp_nrp_pas.gpkg` s prostorskim izrezom `bbox`*), `.geojson` ali `.zip` (*stisnjen Shapefile ali GeoPackage*). Koordinatni sistem **D96/TM (`EPSG:3794`)** ali **WGS84** se zazna samodejno.
4. **Oznake NRP v modelu:** `SS / SB / SK / SP` = stanovanjske površine, `CU` = centralne dejavnosti (mešana raba), `K1 / K2` = kmetijska zemljišča, `G` = gozd.
5. **Trajno shranjevanje:** Datoteko lahko enkrat naložite tukaj za takojšnjo analizo, jo shranite v `data/<obcina>/opn_nrp.gpkg` ali kot GitHub Release asset (`nrp_nrp_pas.gpkg`) za samodejno nalaganje za celotno Slovenijo.
            """
        )


@st.fragment
def _render_opn_workspace_studio(bundle: dict[str, Any], mcda_res: dict[str, Any]) -> None:
    """Interactive Workspace 4 Studio: Permissibility Map (Mode 1) & OPN Evaluation Matrix (Mode 2) + 300 DPI Exports."""
    app_mode = st.session_state.get("app_mode", "compliant")
    _render_active_mode_badge(
        "Presoja dopustnosti gradnje po prostorskih aktih"
        if app_mode == "compliant"
        else "Primerjava neodvisne MCDA z uradnim OPN (ločeno od že pozidanih naselij)"
    )
    _render_methodology_popover("ws4_opn")

    # Inline OPN uploader synced with session state (RAM-safe bbox streaming, re-clipped per bundle_id!)
    up_col, ctrl1, ctrl2 = st.columns([1.8, 1.2, 1.0])
    cur_bundle_id = str(st.session_state.get("bundle_id") or "")
    with up_col:
        inline_opn = st.file_uploader(
            "📂 Naloži uradni OPN (.geojson / .gpkg / .zip)",
            type=["geojson", "gpkg", "zip"],
            key="ws4_inline_opn_upload",
        )
        st.caption(
            "ℹ️ Za celotno Slovenijo (~666 MB `nrp_nrp_pas.gpkg`) aplikacija samodejno uporabi objavo iz "
            "GitHub Releases; tukaj lahko naložite samo manjši izrez posamezne občine (do 200 MB)."
        )
        if inline_opn is not None:
            up_sig = f"{inline_opn.name}:{getattr(inline_opn, 'size', 0)}:{cur_bundle_id}"
            if up_sig != st.session_state.get("opn_upload_sig", ""):
                with st.spinner(f"Berem uradni OPN ({inline_opn.name}) samo znotraj aktivne občine (bbox)..."):
                    parsed_gdf, opn_upload_err = load_opn_for_aoi(
                        inline_opn,
                        bundle["master_grid"]["bbox_3794"],
                        filename=inline_opn.name,
                    )
                st.session_state["opn_upload_sig"] = up_sig
                st.session_state["opn_result"] = None
                st.session_state["opn_run_id"] = None
                st.session_state["permissibility_result"] = None
                if parsed_gdf is not None and not parsed_gdf.empty:
                    st.session_state["opn_uploaded_gdf"] = parsed_gdf
                    st.session_state["opn_uploaded_name"] = inline_opn.name
                    st.session_state["opn_upload_error"] = ""
                else:
                    st.session_state["opn_uploaded_gdf"] = None
                    st.session_state["opn_uploaded_name"] = ""
                    st.session_state["opn_upload_error"] = (
                        opn_upload_err
                        or "Datoteke OPN ni bilo mogoče prebrati ali ne vsebuje poligonov znotraj aktivne občine."
                    )
        if st.session_state.get("opn_upload_error"):
            st.error(f"❌ **Napaka pri uvozu OPN:** {st.session_state['opn_upload_error']}")
        _render_opn_download_guide()
    with ctrl1:
        thresh = st.slider(
            "Prag primernosti modela (0–100)",
            min_value=45.0,
            max_value=85.0,
            step=5.0,
            key="opn_threshold",
        )
    with ctrl2:
        st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
        include_cu = st.checkbox("Vključi centralne dejavnosti (CU)", key="opn_include_cu")

    eff_opn_gdf = st.session_state.get("opn_uploaded_gdf")

    # Always show the Permissibility Map prominently in Mode 1
    if app_mode == "compliant":
        st.markdown("#### ⚖️ Karta dopustnosti stanovanjske gradnje (Način 1)")
        _render_permissibility_section(bundle, widget_prefix="ws4_perm", show_map_expanded=True)
        st.divider()

    opn_res = run_opn_comparison(
        bundle,
        mcda_res,
        opn_gdf=eff_opn_gdf,
        suitability_threshold=float(thresh),
        include_mixed_cu=bool(include_cu),
        mode=app_mode,
    )
    run_sig = f"{cur_bundle_id}_{app_mode}_{st.session_state.get('mcda_run_id', 'm')}_{int(thresh)}_{int(include_cu)}_{opn_res['opn_source_mode']}_{st.session_state['opn_uploaded_name']}"
    st.session_state["opn_result"] = opn_res
    st.session_state["opn_run_id"] = run_sig

    # Clear Provenance Banner + 1-Click Clipped Municipality OPN Export
    opn_prov = opn_res.get("opn_provenance") or {}
    if opn_res["opn_source_mode"] == "official":
        ban_c, exp_c = st.columns([2.4, 1.1])
        with ban_c:
            if opn_prov.get("is_github_release"):
                dl_date = opn_prov.get("downloaded_date") or "22. 12. 2026"
                st.success(
                    f"✅ **Uradni OPN (PIS — pis.eprostor.gov.si · Celotna Slovenija, avtomatsko obrezano na aktivno občino · "
                    f"Datum prenosa podatkov: {dl_date}).** Če so podatki za vašo občino zastareli, lahko zgoraj ročno naložite "
                    f"novejši OPN s portala PIS. *(Stolpec oznak: `{opn_res['nrp_column']}`)*"
                )
            else:
                st.success(
                    f"✅ **Uradni sloj OPN (NRP) aktiven** — vir: {opn_prov.get('source_name', 'Uradni OPN')} · "
                    f"stolpec oznak: `{opn_res['nrp_column']}`."
                )
        with exp_c:
            clipped_gdf = opn_res.get("opn_gdf_clipped")
            if clipped_gdf is not None and not clipped_gdf.empty:
                slug_opn = slugify_municipality_name(bundle["master_grid"]["municipality_label"]) or "obcina"
                gpkg_cache = st.session_state.setdefault("_clipped_opn_gpkg_cache", {})
                gpkg_ckey = f"{cur_bundle_id}:{st.session_state['opn_uploaded_name']}:{len(clipped_gdf)}"
                if gpkg_ckey not in gpkg_cache:
                    try:
                        gpkg_cache.clear()
                        gpkg_cache[gpkg_ckey] = export_clipped_opn_gpkg_bytes(clipped_gdf)
                    except Exception:
                        gpkg_cache[gpkg_ckey] = b""
                if gpkg_cache.get(gpkg_ckey):
                    st.download_button(
                        "💾 Izreži in prenesi OPN za to občino (.gpkg)",
                        data=gpkg_cache[gpkg_ckey],
                        file_name=f"{slug_opn}_opn_nrp.gpkg",
                        mime="application/geopackage+sqlite3",
                        use_container_width=True,
                        key=f"ws4_dl_clipped_opn_{gpkg_ckey}",
                    )
    else:
        st.info(
            "ℹ️ **Uradni OPN za to območje ni naložen.** Proxy OPN se NE uporablja kot vrednotenje občinskega OPN ali pravna presoja. "
            "Za popolno vrednotenje OPN naložite uradni občinski OPN (GeoJSON / GPKG / ZIP) "
            "s portala [pis.eprostor.gov.si/pis/prenos-podatkov](https://pis.eprostor.gov.si/pis/prenos-podatkov)."
        )

    _render_opn_kpi_strip(opn_res)
    _render_opn_map_fragment(bundle, mcda_res, opn_res, run_sig, widget_prefix="ws4_opn", default_opacity=0.60)
    pot_reasons = opn_res.get("potential_reasons") or []
    if opn_res.get("is_actual_opn_evaluation") and pot_reasons:
        with st.expander("🔎 Verjetni razlogi odstopanj (zakaj so primerna zemljišča zunaj OPN — MODRA)", expanded=False):
            st.dataframe(pd.DataFrame(pot_reasons), use_container_width=True, hide_index=True)

    # Analytical Charts & Tables (2 columns)
    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        cls_rows = opn_res["class_rows"]
        fig_conc = go.Figure(
            go.Bar(
                y=[r["short_sl"] for r in cls_rows],
                x=[r["area_ha"] for r in cls_rows],
                orientation="h",
                marker_color=[r["hex"] for r in cls_rows],
                text=[f"{r['area_ha']:.1f} ha ({r['pct_aoi']:.1f} %)" for r in cls_rows],
                textposition="auto",
            )
        )
        fig_conc.update_layout(
            title=dict(text="Matrika skladnosti z OPN [ha]", font=dict(size=13, color="#0F172A")),
            height=240,
            margin=dict(l=10, r=15, t=34, b=10),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Površina [ha]", gridcolor="#E2E8F0"),
            yaxis=dict(automargin=True),
        )
        st.plotly_chart(fig_conc, use_container_width=True)

        causes = [c for c in opn_res["conflict_causes"] if c["area_ha"] > 0]
        if causes:
            fig_c = go.Figure(
                go.Bar(
                    y=[c["vzrok"] for c in causes],
                    x=[c["area_ha"] for c in causes],
                    orientation="h",
                    marker_color="#E11D48",
                    text=[f"{c['area_ha']:.1f} ha ({c['pct_conflict']:.1f} %)" for c in causes],
                    textposition="auto",
                )
            )
            fig_c.update_layout(
                title=dict(text="Vzroki konfliktov (OPN stanovanjsko vs. model)", font=dict(size=13, color="#0F172A")),
                height=230,
                margin=dict(l=10, r=15, t=34, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(title="Površina [ha]", gridcolor="#E2E8F0"),
                yaxis=dict(automargin=True),
            )
            st.plotly_chart(fig_c, use_container_width=True)

    with col_r:
        st.markdown("##### Tabela skladnosti (D96/TM)")
        conc_df = pd.DataFrame(
            [
                {
                    "Razred skladnosti": r["short_sl"],
                    "Površina [ha]": r["area_ha"],
                    "Površina [km²]": r["area_km2"],
                    "Delež [%]": r["pct_aoi"],
                }
                for r in opn_res["class_rows"]
            ]
        )
        st.dataframe(conc_df, use_container_width=True, hide_index=True)

        if opn_res["nrp_breakdown"]:
            st.markdown("##### Razčlenitev po namenski rabi OPN (NRP)")
            st.dataframe(pd.DataFrame(opn_res["nrp_breakdown"]), use_container_width=True, hide_index=True)

        pots = opn_res["top_potential_zones"]
        if pots:
            st.markdown("##### 🔵 Top neizkoriščeni potenciali")
            pot_df = pd.DataFrame(
                [
                    {
                        "#": f"P{p['rank']}",
                        "Površina [ha]": p["area_ha"],
                        "MCDA ocena": p["mean_score"],
                        "D96/TM (E, N)": f"{p['centroid_d96'][0]:.0f}, {p['centroid_d96'][1]:.0f}",
                    }
                    for p in pots
                ]
            )
            st.dataframe(pot_df, use_container_width=True, hide_index=True)

    # Mode 2 Comparative View: Candidate Site Selection WITH vs. WITHOUT OPN Residential Land-Use Enforcement
    _cur_mode_ws4 = st.session_state.get("app_mode", "compliant")
    if _cur_mode_ws4 == "evaluate_opn" and opn_res.get("is_actual_opn_evaluation"):
        st.markdown("#### 🔀 Vpliv OPN na izbor kandidatnih lokacij (BREZ OPN vs. Z OPN omejitvijo)")
        show_opn_impact = st.toggle(
            "Prikaži primerjavo Top-5 kandidatnih lokacij BREZ OPN (Način 2) vs. Z upoštevanjem OPN (Način 1)",
            value=bool(st.session_state.get("ws4_show_opn_impact", False)),
            key=f"ws4_toggle_opn_impact_{run_sig}",
        )
        st.session_state["ws4_show_opn_impact"] = bool(show_opn_impact)
        if show_opn_impact:
            _typo_cmp = str(st.session_state.get("building_typology", "A"))
            mcda_with_opn = run_mcda_analysis(
                bundle,
                weights=mcda_res.get("weights_pct"),
                constraints=mcda_res.get("constraints_used"),
                mode="compliant",
                building_typology=_typo_cmp,
                opn_gdf=st.session_state.get("opn_uploaded_gdf"),
            )
            cands_no_opn = mcda_res.get("candidate_sites") or []
            cands_with_opn = mcda_with_opn.get("candidate_sites") or []
            cm_l, cm_r = st.columns(2)
            with cm_l:
                st.markdown(f"**🔍 BREZ OPN (Način 2 — neodvisna prostorska primernost):** {len(cands_no_opn)} kandidatov")
                if cands_no_opn:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "#": f"#{c['rank']}",
                                    "Lega": c.get("location_hint", "—"),
                                    "Površina [ha]": c["area_ha"],
                                    "MCDA ocena": c["mean_score"],
                                    "Naklon [°]": c.get("mean_slope_deg"),
                                }
                                for c in cands_no_opn[:5]
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Brez kandidatnih lokacij.")
            with cm_r:
                st.markdown(f"**🏗️ Z OPN (Način 1, Tip {_typo_cmp} — samo ZELENA dopustnost):** {len(cands_with_opn)} kandidatov")
                if cands_with_opn:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "#": f"#{c['rank']}",
                                    "Lega": c.get("location_hint", "—"),
                                    "Površina [ha]": c["area_ha"],
                                    "MCDA ocena": c["mean_score"],
                                    "Naklon [°]": c.get("mean_slope_deg"),
                                }
                                for c in cands_with_opn[:5]
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.warning(mcda_with_opn.get("no_candidate_message") or NO_CANDIDATE_MESSAGE_SL)

    # Publication Export Bar (300 DPI PNG / PDF + GeoTIFF + CSV)
    st.markdown("#### 🖨️ Izvoz kart (300 DPI, D96/TM) in podatkov za poročilo")
    if _cur_mode_ws4 == "evaluate_opn":
        st.caption(f"⚠️ {HYPOTHETICAL_MODE2_WARNING_SL}")
    slug = get_elaborat_municipality_slug(bundle)
    e1, e2, e3, e4, e5 = st.columns(5)
    with e1:
        png_opn = render_geonaselje_print_map(bundle, mcda_result=mcda_res, opn_result=opn_res, map_type="opn", app_mode=_cur_mode_ws4, fmt="png")
        st.download_button(
            "🖨️ Karta OPN (.png)",
            data=png_opn,
            file_name=f"geonaselje_opn_{slug}_300dpi.png",
            mime="image/png",
            use_container_width=True,
        )
    with e2:
        pdf_opn = render_geonaselje_print_map(bundle, mcda_result=mcda_res, opn_result=opn_res, map_type="opn", app_mode=_cur_mode_ws4, fmt="pdf")
        st.download_button(
            "📄 Karta OPN (.pdf)",
            data=pdf_opn,
            file_name=f"geonaselje_opn_{slug}_300dpi.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with e3:
        png_mcda = render_geonaselje_print_map(bundle, mcda_result=mcda_res, opn_result=opn_res, map_type="mcda", app_mode=_cur_mode_ws4, fmt="png")
        st.download_button(
            "🖨️ Karta MCDA (.png)",
            data=png_mcda,
            file_name=f"geonaselje_mcda_{slug}_300dpi.png",
            mime="image/png",
            use_container_width=True,
        )
    with e4:
        tif_opn = export_to_geotiff_bytes(opn_res["concordance_class"].astype(np.float32))
        st.download_button(
            "💾 Rastrska (.tif)",
            data=tif_opn,
            file_name=f"geonaselje_opn_skladnost_{slug}_d96tm.tif",
            mime="image/tiff",
            use_container_width=True,
        )
    with e5:
        csv_opn = conc_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "💾 Matrika (.csv)",
            data=csv_opn,
            file_name=f"geonaselje_opn_matrika_{slug}.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Part 4: 3D Terrain & Settlement Studio (PyDeck 3D + Plotly 3D)
# ---------------------------------------------------------------------------
def _render_3d_kpi_strip(ev: dict[str, Any]) -> None:
    target_u = int(ev.get("target_units", ev["n_units"]))
    achieved_u = int(ev.get("achieved_units", ev["n_units"]))
    lim_txt = str(ev.get("limiting_factor", ""))
    park_pm = int(ev.get("total_parking_spaces", 0))
    cut_m3 = float(ev.get("cut_m3", ev.get("total_cut_fill_m3", 0.0) * 0.5))
    fill_m3 = float(ev.get("fill_m3", ev.get("total_cut_fill_m3", 0.0) * 0.5))
    net_m3 = float(ev.get("net_balance_m3", cut_m3 - fill_m3))
    sun_h = float(ev.get("daily_sun_hours", ev.get("direct_sun_hours", 0.0)))
    sun_pct = float(ev.get("daily_unshaded_pct", ev.get("unshaded_pct", 0.0)))
    bal_color = "#0F766E" if abs(net_m3) <= 0.25 * max(1.0, cut_m3 + fill_m3) else "#B45309"

    html = f"""
    <div class="gn-kpi-grid">
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Stanovanja (doseženo / cilj)</div>
        <div class="gn-kpi-value">{achieved_u} / {target_u}</div>
        <div class="gn-kpi-sub">{ev['n_buildings']} stavb · {lim_txt or f"{ev['density_units_per_ha']:.1f} stan./ha"}</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Parkirišča · FZ / FI</div>
        <div class="gn-kpi-value">{park_pm} PM</div>
        <div class="gn-kpi-sub">FZ {ev['fz']:.3f} · FI {ev['fi']:.2f} · BTP {ev['total_btp_m2']:.0f} m²</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Zelene površine (FZP)</div>
        <div class="gn-kpi-value" style="color:#0F766E;">{ev['fzp_pct']:.1f} %</div>
        <div class="gn-kpi-sub">Ceste: {ev['road_length_m']:.0f} m ({ev['road_area_pct']:.1f} %)</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Dnevno sonce</div>
        <div class="gn-kpi-value">{sun_h:.1f} h/dan</div>
        <div class="gn-kpi-sub">{sun_pct:.1f} % nezasenčenosti</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Izkop / Nasip</div>
        <div class="gn-kpi-value">{cut_m3:,.0f} / {fill_m3:,.0f} m³</div>
        <div class="gn-kpi-sub" style="color:{bal_color};">Bilanca: {net_m3:+,.0f} m³ · naklon {ev['mean_building_slope_deg']:.1f}°</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Skupna ocena</div>
        <div class="gn-kpi-value" style="color:#0F766E;">{ev['composite_score']:.1f} / 100</div>
        <div class="gn-kpi-sub">Uravnoteženi indeks</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _render_3d_comparison_chart(eval_b: dict[str, Any]) -> None:
    cats = ["Osončenost", "Prilagojenost reliefu", "Izraba prostora", "Zelene površine"]
    fig = go.Figure()
    for ck in ("A", "B", "C"):
        ev = eval_b["evaluations"][ck]
        spec = CONCEPT_SPECS[ck]
        fig.add_trace(
            go.Bar(
                name=spec["short_sl"],
                x=cats,
                y=[ev["solar_score"], ev["relief_score"], ev["landuse_score"], ev["green_score"]],
                marker_color=spec["hex"],
                text=[f"{v:.0f}" for v in (ev["solar_score"], ev["relief_score"], ev["landuse_score"], ev["green_score"])],
                textposition="auto",
            )
        )
    fig.update_layout(
        barmode="group",
        title=dict(text="Primerjava zasnov A, B in C po kriterijih (0–100)", font=dict(size=13, color="#0F172A")),
        height=290,
        margin=dict(l=10, r=15, t=40, b=15),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        yaxis=dict(range=[0, 108], title="Ocena (0–100)", gridcolor="#E2E8F0"),
        legend=dict(orientation="h", y=1.08, x=0.0),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_3d_viewer_core(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any] | None,
    gen_b: dict[str, Any],
    eval_b: dict[str, Any],
    run_id: str,
    *,
    default_concept: str = "A",
    widget_prefix: str = "m3d",
    compact: bool = False,
    lod_level: str | None = None,
    selected_building_id: str | None = None,
    topology_report: dict[str, Any] | None = None,
    site_info: dict[str, Any] | None = None,
    design_params: SettlementDesignParams | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Core Interactive 3D Viewer: Concept A/B/C + LoD 0/1/2 + PyDeck/Plotly 3D + Location Context + Sun/Shadow."""
    c_keys = [k for k in ("A", "B", "C") if k in gen_b["concepts"]] or ["A", "B", "C"]
    c_labels = {
        k: (
            CONCEPT_SPECS[k]["short_sl"]
            if gen_b["concepts"][k].get("is_permissible", True)
            else f"❌ {CONCEPT_SPECS[k]['short_sl']} (Nedopustna)"
        )
        for k in c_keys
    }
    lod_keys = ["LoD 0", "LoD 1", "LoD 2"]

    if gen_b.get("is_hypothetical_mode2"):
        st.warning(f"⚠️ **{HYPOTHETICAL_MODE2_WARNING_SL}**")

    if not compact:
        r1_c1, r1_c2, r1_c3 = st.columns([1.4, 1.2, 1.2])
        with r1_c1:
            concept_key = st.pills(
                "Urbanistična zasnova",
                options=c_keys,
                default=default_concept if default_concept in c_keys else c_keys[0],
                format_func=lambda k: c_labels[k],
                key=f"{widget_prefix}_concept_{run_id}",
            ) or (default_concept if default_concept in c_keys else c_keys[0])
        with r1_c2:
            active_lod = st.pills(
                "Raven podrobnosti (LoD)",
                options=lod_keys,
                default=lod_level if lod_level in lod_keys else st.session_state.get("ws5_lod_level", "LoD 2"),
                format_func=lambda k: LOD_LEVEL_SPECS[k]["label_sl"],
                key=f"{widget_prefix}_lod_{run_id}",
            ) or "LoD 2"
            st.session_state["ws5_lod_level"] = active_lod
        with r1_c3:
            view_mode = st.pills(
                "3D Pogled",
                options=["pydeck", "plotly"],
                default="plotly",
                format_func=lambda x: "🌍 Satelit (PyDeck)" if x == "pydeck" else "⛰️ Teren 3D (Plotly)",
                key=f"{widget_prefix}_view_{run_id}",
            ) or "plotly"
    else:
        r1_c1, r1_c2 = st.columns([1.6, 1.4])
        with r1_c1:
            concept_key = st.pills(
                "Urbanistična zasnova",
                options=c_keys,
                default=default_concept if default_concept in c_keys else c_keys[0],
                format_func=lambda k: c_labels[k],
                key=f"{widget_prefix}_concept_{run_id}",
            ) or (default_concept if default_concept in c_keys else c_keys[0])
        with r1_c2:
            view_mode = st.pills(
                "3D Pogled",
                options=["pydeck", "plotly"],
                default="pydeck",
                format_func=lambda x: "🌍 3D Satelitski pogled (PyDeck)" if x == "pydeck" else "⛰️ 3D Model terena (Plotly)",
                key=f"{widget_prefix}_view_{run_id}",
            ) or "pydeck"
        active_lod = lod_level or "LoD 2"

    cur_eval = eval_b

    # Guard: if selected concept is legally Nedopustna in Mode 1, display explanation instead of fake buildings
    sel_concept_obj = gen_b["concepts"][concept_key]
    if not sel_concept_obj.get("is_permissible", True):
        st.error(
            f"🚫 **Zasnova {concept_key} je označena kot Nedopustna:** "
            f"{sel_concept_obj.get('inadmissible_reason_sl') or 'Tipologija po aktivnih prostorskih aktih ni dopustna.'}"
        )
        perm_opts = gen_b.get("permissible_concepts") or []
        if perm_opts:
            st.info(f"Izberite eno od dopustnih zasnov za to območje: **{', '.join(perm_opts)}**.")
        return concept_key, cur_eval, active_lod

    if not compact:
        s_col, h_col, x_col = st.columns([1.4, 1.2, 1.2])
        with s_col:
            season = st.pills(
                "Sezona senčenja",
                options=["winter", "equinox", "summer"],
                default=eval_b.get("season", "winter"),
                format_func=lambda s: SEASON_SPECS[s]["label_sl"],
                key=f"{widget_prefix}_season_{run_id}",
            ) or "winter"
        with h_col:
            hour = st.slider(
                "Ura sonca",
                min_value=9.0,
                max_value=15.0,
                value=float(eval_b.get("hour", 12.0)),
                step=1.0,
                format="%.0f:00",
                key=f"{widget_prefix}_hour_{run_id}",
            )
        with x_col:
            if view_mode == "plotly":
                z_exag = st.slider(
                    "Vertikalni poudarek reliefa",
                    min_value=1.0,
                    max_value=3.0,
                    value=1.6,
                    step=0.2,
                    format="%.1f×",
                    key=f"{widget_prefix}_zexag_{run_id}",
                )
                bm_3d = "satellite"
            else:
                bm_3d = st.selectbox(
                    "Podlaga 3D karte",
                    options=["satellite", "light"],
                    format_func=lambda x: "Satelitski posnetek (Esri)" if x == "satellite" else "Svetla arhitekturna (CARTO)",
                    key=f"{widget_prefix}_bm_{run_id}",
                )
                z_exag = 1.5

        if season != eval_b.get("season") or abs(hour - float(eval_b.get("hour", 12.0))) > 0.1:
            eval_cache = st.session_state.setdefault("_model_3d_cache", {})
            ev_key = f"eval:{run_id}:{season}:{hour:.1f}"
            if ev_key in eval_cache:
                cur_eval = eval_cache[ev_key]
            else:
                cur_eval = evaluate_settlement_concepts(gen_b, bundle, season=season, hour=hour)
                eval_cache[ev_key] = cur_eval
    else:
        bm_3d = "satellite"
        z_exag = 1.6

    # Auto-run & cache fast (<0.05 s) topological validation so 3D viewer AND Semantic Card are always synced
    topo_store = st.session_state.setdefault("ws5_topology_reports", {})
    topo_key = f"{run_id}:{concept_key}"
    full_topo = topology_report if topology_report is not None else topo_store.get(topo_key)
    if full_topo is None and not compact:
        eff_params = design_params or SettlementDesignParams(
            target_units=int((gen_b.get("design_params") or {}).get("target_units", 40)),
            max_site_area_ha=float((gen_b.get("design_params") or {}).get("max_site_area_ha", 2.5)),
            floors_override=str((gen_b.get("design_params") or {}).get("floors_override", "auto")),
            min_building_spacing_m=float((gen_b.get("design_params") or {}).get("min_building_spacing_m", 8.0)),
            min_boundary_setback_m=float((gen_b.get("design_params") or {}).get("min_boundary_setback_m", 4.0)),
            parking_per_unit=float((gen_b.get("design_params") or {}).get("parking_per_unit", 1.5)),
            underground_parking_for_blocks=bool((gen_b.get("design_params") or {}).get("underground_parking_for_blocks", True)),
            min_green_pct=float((gen_b.get("design_params") or {}).get("min_green_pct", 35.0)),
            pad_strategy=str((gen_b.get("design_params") or {}).get("pad_strategy", "balanced")),
        )
        full_topo = run_topological_validation(
            gen_b["concepts"][concept_key],
            site_info,
            bundle,
            eff_params,
            existing_buildings=gen_b.get("existing_buildings"),
        )
        topo_store[topo_key] = full_topo
    if full_topo is not None and not compact:
        st.session_state["active_topology_report"] = full_topo

    # Red error highlighting in 3D respects the user's checkbox, while semantic hover always gets full_topo
    eff_topo_3d = full_topo if (compact or st.session_state.get("ws5_highlight_topo_errors", True)) else None

    # Only highlight selected_building_id if it belongs to the active concept
    valid_ids = {b["id"] for b in gen_b["concepts"][concept_key]["proposed_buildings"]}
    eff_sel_id = selected_building_id if (selected_building_id in valid_ids) else (
        st.session_state.get("ws5_selected_bldg_id") if st.session_state.get("ws5_selected_bldg_id") in valid_ids else None
    )

    ev_item = cur_eval["evaluations"][concept_key]
    _render_3d_kpi_strip(ev_item)

    # Active relief extent (shared between Plotly 3D scene and 2D Location Context Map)
    terrain_extent_m = 700
    if view_mode == "plotly" and not compact:
        p_c1, p_c2 = st.columns([1.65, 1.55])
        with p_c1:
            surf_col_mode = st.pills(
                "Barvanje 3D reliefa",
                options=["elevation", "suitability", "satellite"],
                default="elevation",
                format_func=lambda x: {
                    "elevation": "⛰️ Nadmorska višina",
                    "suitability": "🎯 MCDA primernost",
                    "satellite": "🛰️ Izgled terena (Satelit)",
                }[x],
                key=f"{widget_prefix}_surfcol_{run_id}",
            ) or "elevation"
        with p_c2:
            terrain_extent_m = st.pills(
                "Obseg okoliškega reliefa",
                options=[350, 700, 1400],
                default=700,
                format_func=lambda m: {
                    350: "🏘️ Soseska (350 m)",
                    700: "🌄 Širša okolica (700 m)",
                    1400: "🏔️ Dolina in pobočja (1400 m)",
                }[m],
                key=f"{widget_prefix}_extent_{run_id}",
            ) or 700
    else:
        surf_col_mode = "elevation"

    # Compact 2D Location Context Map ("Kje se nahaja naselje v občini?") right above the 3D viewer
    if not compact:
        ce_c, cn_c = gen_b["centroid_d96"]
        clat_c, clon_c = gen_b["centroid_wgs84"]
        loc_hint = (site_info or {}).get("location_hint") or ""
        hint_badge = f" · **{loc_hint}**" if loc_hint else ""
        with st.expander(
            f"📍 Lokacija 3D naselja v občini — D96/TM (E {ce_c:.0f} m, N {cn_c:.0f} m) · WGS84 ({clat_c:.5f}°, {clon_c:.5f}°)",
            expanded=False,
        ):
            st.caption(
                f"🗺️ **{bundle['master_grid']['municipality_label']}**{hint_badge} · "
                f"Zelena meja = območje 3D zasnove ({gen_b['site_area_ha']:.2f} ha) · "
                f"Vijoličen črtkan okvir = obseg 3D reliefa ({terrain_extent_m} m) · "
                f"Oranžna črtkana = celotno MCDA kandidatno območje."
            )
            loc_map = build_3d_location_context_map(
                site_info,
                gen_b["concepts"][concept_key],
                bundle,
                terrain_radius_m=int(terrain_extent_m),
                gen_bundle=gen_b,
            )
            components.html(loc_map.get_root().render(), height=350, scrolling=False)

    if view_mode == "pydeck":
        st.caption(
            f"☀️ Sončni kot ({SEASON_SPECS[cur_eval['season']]['label_sl']}, {cur_eval['hour']:.0f}:00): "
            f"višina **{cur_eval['sun_alt_deg']:.1f}°**, azimut **{cur_eval['sun_az_deg']:.0f}°** · "
            f"Prikaz: **{LOD_LEVEL_SPECS[active_lod]['label_sl']}** · "
            f"Držite desni klik ali Ctrl+povlek za nagib in vrtenje v 3D."
        )
        deck = build_pydeck_3d_scene(
            gen_b,
            cur_eval,
            concept_key=concept_key,
            basemap_mode=bm_3d,
            lod_level=active_lod,
            selected_building_id=eff_sel_id,
            topology_report=eff_topo_3d,
        )
        st.pydeck_chart(deck, use_container_width=True, height=520)
    else:
        if compact:
            surf_col_mode = st.pills(
                "Barvanje 3D reliefa",
                options=["elevation", "suitability", "satellite"],
                default="elevation",
                format_func=lambda x: {
                    "elevation": "⛰️ Nadmorska višina",
                    "suitability": "🎯 MCDA primernost",
                    "satellite": "🛰️ Izgled terena (Satelit)",
                }[x],
                key=f"{widget_prefix}_surfcol_{run_id}",
            ) or "elevation"
        fig3d = build_plotly_3d_terrain_scene(
            gen_b,
            bundle,
            concept_key=concept_key,
            mcda_result=mcda_res,
            color_by=surf_col_mode,
            z_exag=float(z_exag),
            terrain_extent_m=int(terrain_extent_m),
            lod_level=active_lod,
            selected_building_id=eff_sel_id,
            topology_report=eff_topo_3d,
        )
        st.plotly_chart(fig3d, use_container_width=True)

    return concept_key, cur_eval, active_lod


@st.fragment
def _render_3d_viewer_fragment(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any] | None,
    gen_b: dict[str, Any],
    eval_b: dict[str, Any],
    run_id: str,
    *,
    default_concept: str = "A",
    widget_prefix: str = "m3d",
    compact: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Standalone fragment wrapper for Workspace 1 (AI Assistant) 3D preview."""
    ck, ev, _ = _render_3d_viewer_core(
        bundle,
        mcda_res,
        gen_b,
        eval_b,
        run_id,
        default_concept=default_concept,
        widget_prefix=widget_prefix,
        compact=compact,
    )
    return ck, ev


def _extract_drawn_polygon_geojson(draw_out: dict[str, Any] | None) -> dict[str, Any] | None:
    """Safely extract the latest valid Polygon/MultiPolygon GeoJSON geometry from ``st_folium`` Draw output."""
    if not isinstance(draw_out, dict):
        return None
    candidates: list[dict[str, Any]] = []
    lad = draw_out.get("last_active_drawing")
    if isinstance(lad, dict):
        candidates.append(lad)
    all_d = draw_out.get("all_drawings")
    if isinstance(all_d, list) and all_d:
        for item in reversed(all_d):
            if isinstance(item, dict):
                candidates.append(item)

    for feat in candidates:
        geom = feat.get("geometry") if feat.get("type") == "Feature" else feat
        if isinstance(geom, dict) and geom.get("type") in ("Polygon", "MultiPolygon"):
            coords = geom.get("coordinates")
            if coords:
                return geom
    return None


def _render_ws5_draw_polygon_panel(bundle: dict[str, Any], mcda_res: dict[str, Any] | None) -> dict[str, Any] | None:
    """Interactive Folium Draw map with GURS DOF 0.25m, Esri Satellite, and GURS Kataster nepremičnin (KN) WMS."""
    mg = bundle["master_grid"]
    saved_geom = st.session_state.get("custom_3d_polygon_wgs84")

    # Center map on existing drawn polygon, or Candidate #1, or AOI center
    c_lat, c_lon = float(mg["center_lat"]), float(mg["center_lon"])
    zoom_start = 15
    if saved_geom is not None:
        s_prev = build_site_info_from_polygon(saved_geom, label="Ročno narisano območje", is_d96=False)
        if s_prev is not None:
            c_lat, c_lon = s_prev["centroid_wgs84"]
            zoom_start = 16
    elif mcda_res and mcda_res.get("candidate_sites"):
        c_lat, c_lon = mcda_res["candidate_sites"][0]["centroid_wgs84"]
        zoom_start = 15

    m = folium.Map(location=[c_lat, c_lon], zoom_start=zoom_start, tiles=None, control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="🛰️ Satelitska podlaga (Esri)",
        max_zoom=19,
        show=True,
    ).add_to(m)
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
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="🛣️ Osnovna karta (OpenStreetMap)",
        max_zoom=19,
        show=False,
    ).add_to(m)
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
        show=True,
    ).add_to(m)

    if saved_geom is not None:
        folium.GeoJson(
            {"type": "Feature", "geometry": saved_geom, "properties": {"name": "Narisano območje zasnove"}},
            name="✅ Narisano območje zasnove",
            style_function=lambda _f: {
                "color": "#0F766E",
                "weight": 3,
                "fillColor": "#14B8A6",
                "fillOpacity": 0.25,
            },
        ).add_to(m)

    Draw(
        export=False,
        draw_options={
            "polygon": True,
            "rectangle": True,
            "circle": False,
            "polyline": False,
            "marker": False,
            "circlemarker": False,
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(m)
    Fullscreen(position="topleft").add_to(m)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    st.caption(
        "✏️ Uporabite orodje **Poligon** ali **Pravokotnik** na levi strani karte (lahko sledite mejam **GURS Katastra nepremičnin** "
        "in preklopite na **GURS Ortofoto 0,25 m** v zgornjem desnem meniju)."
    )
    draw_key = f"ws5_draw_map_{st.session_state['bundle_id']}_{st.session_state['ws5_draw_map_nonce']}"
    draw_out = st_folium(
        m,
        width=None,
        height=440,
        returned_objects=["last_active_drawing", "all_drawings"],
        key=draw_key,
    )

    new_geom = _extract_drawn_polygon_geojson(draw_out)
    if new_geom is not None:
        cand_info = build_site_info_from_polygon(new_geom, label="Ročno narisano območje", is_d96=False)
        if cand_info is not None:
            st.session_state["custom_3d_polygon_wgs84"] = cand_info["polygon_wgs84"]
            st.session_state["custom_3d_polygon_area_ha"] = cand_info["area_ha"]
            saved_geom = cand_info["polygon_wgs84"]

    site_info = (
        build_site_info_from_polygon(saved_geom, label="Ročno narisano območje", is_d96=False)
        if saved_geom is not None
        else None
    )

    info_c, btn_c = st.columns([3.0, 1.0])
    with info_c:
        if site_info is not None:
            st.success(
                f"✅ **Narisano območje:** {site_info['area_ha']:.2f} ha ({site_info['area_m2']:,.0f} m²) · "
                f"D96/TM ({site_info['centroid_d96'][0]:.0f}, {site_info['centroid_d96'][1]:.0f})"
            )
        else:
            st.info("Narišite poligon ali pravokotnik na karti (najmanj 400 m²), da se takoj generirajo 3D zasnove naselja.")
    with btn_c:
        if st.button("🗑️ Počisti poligon", use_container_width=True, key="ws5_clear_drawn_poly"):
            st.session_state["custom_3d_polygon_wgs84"] = None
            st.session_state["custom_3d_polygon_area_ha"] = 0.0
            st.session_state["ws5_draw_map_nonce"] = int(st.session_state.get("ws5_draw_map_nonce", 0)) + 1
            st.rerun()

    return site_info


def _render_ws5_upload_parcel_panel() -> dict[str, Any] | None:
    """Upload a cadastral parcel or site boundary file (.geojson / .gpkg / .zip) in EPSG:3794 or WGS84."""
    up = st.file_uploader(
        "📂 Naloži katastrsko parcelo ali mejo območja (.geojson, .gpkg, .zip Shapefile)",
        type=["geojson", "json", "gpkg", "zip"],
        key="ws5_parcel_uploader",
    )
    if up is not None and up.name != st.session_state.get("uploaded_3d_parcel_name"):
        gdf = _load_vector_from_source(up.getvalue(), up.name)
        if gdf is not None and not gdf.empty:
            poly_gdf = gdf[gdf.geometry.notnull() & gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
            if not poly_gdf.empty:
                poly_gdf["geometry"] = poly_gdf.geometry.buffer(0)
                poly_gdf = poly_gdf[~poly_gdf.geometry.is_empty].reset_index(drop=True)
                st.session_state["uploaded_3d_parcel_gdf"] = poly_gdf
                st.session_state["uploaded_3d_parcel_name"] = up.name
            else:
                st.warning("Datoteka ne vsebuje poligonskih geometrij (parcel).")
        else:
            st.warning("Datoteke ni bilo mogoče prebrati. Preverite, ali gre za veljaven GeoJSON, GeoPackage ali Shapefile ZIP.")

    gdf = st.session_state.get("uploaded_3d_parcel_gdf")
    if gdf is None or gdf.empty:
        st.info(
            "Naložite eno ali več katastrskih parcel (GURS KN, izvoz iz QGIS/eProstor) v formatu `.geojson`, `.gpkg` ali `.zip`. "
            "Koordinatni sistem D96/TM (`EPSG:3794`) ali WGS84 se zazna samodejno."
        )
        return None

    # Build human-readable parcel labels
    id_cols = [c for c in gdf.columns if str(c).lower() in ("parc_st", "parcela", "st_parcele", "eid_parcela", "oznaka", "ime", "name", "id")]
    labels: list[str] = []
    for idx, row in gdf.iterrows():
        area_m2 = float(row.geometry.area)
        tag = f"Parcela #{idx + 1}"
        if id_cols:
            val = row.get(id_cols[0])
            if val is not None and str(val).strip():
                tag = f"{id_cols[0]}: {val}"
        labels.append(f"{tag} ({area_m2 / 10000.0:.2f} ha · {area_m2:,.0f} m²)")

    if len(labels) == 1:
        selected_indices = [0]
    else:
        default_sel = labels[: min(3, len(labels))]
        chosen = st.multiselect(
            f"Izberite eno ali več parcel iz datoteke `{st.session_state.get('uploaded_3d_parcel_name', '')}`",
            options=labels,
            default=default_sel,
            key="ws5_uploaded_parcel_select",
        )
        selected_indices = [labels.index(lbl) for lbl in chosen] if chosen else [0]

    merged_d96 = unary_union([gdf.iloc[i].geometry for i in selected_indices])
    site_info = build_site_info_from_polygon(
        merged_d96,
        label=f"Uvožena parcela ({st.session_state.get('uploaded_3d_parcel_name', 'parcela')})",
        is_d96=True,
    )
    if site_info is not None:
        st.success(
            f"✅ **Izbrano uvoženo območje ({len(selected_indices)} parcel):** "
            f"{site_info['area_ha']:.2f} ha ({site_info['area_m2']:,.0f} m²) · "
            f"D96/TM ({site_info['centroid_d96'][0]:.0f}, {site_info['centroid_d96'][1]:.0f})"
        )
    else:
        st.warning("Izbrana parcela je premajhna (< 400 m²) ali neveljavna.")
    return site_info


def _render_polygon_intersection_panel(isect: dict[str, Any], app_mode: str) -> None:
    """Render mutually exclusive 4-category vector intersection breakdown bar + table (0% double-counting)."""
    st.markdown("#### 📐 Vektorski presek izbranega območja z dopustnostjo (EPSG:3794)")
    st.caption(
        f"Celotna površina izbranega območja: **{isect['total_area_m2']:,.1f} m²** "
        f"(**{isect['total_area_ha']:.3f} ha**) · Medsebojno izključujoča razdelitev (vsota = 100 %)."
    )
    bar_segs = []
    for row in isect["breakdown_rows"]:
        pct = float(row["Delež [%]"])
        if pct >= 0.4:
            bar_segs.append(
                f'<div style="width:{pct:.2f}%;background:{row["hex"]};height:14px;" '
                f'title="{row["Kategorija"]}: {row["Površina [ha]"]:.3f} ha ({pct:.1f} %)"></div>'
            )
    st.markdown(
        '<div style="display:flex;width:100%;border-radius:999px;overflow:hidden;border:1px solid #CBD5E1;margin-bottom:0.55rem;">'
        + "".join(bar_segs)
        + "</div>",
        unsafe_allow_html=True,
    )
    disp_df = pd.DataFrame(
        [
            {
                "Kategorija": r["Kategorija"],
                "Površina [m²]": r["Površina [m²]"],
                "Površina [ha]": r["Površina [ha]"],
                "Delež [%]": r["Delež [%]"],
                "Razlog / opis": r["Razlog / opis"],
            }
            for r in isect["breakdown_rows"]
        ]
    )
    st.dataframe(disp_df, use_container_width=True, hide_index=True)
    if app_mode == "compliant" and isect.get("is_partial_zelena"):
        st.info(
            f"🎯 **Vektorski izrez (Način 1):** 3D naselje se generira **izključno** znotraj dopustnega (ZELENEGA) dela "
            f"območja (**{isect['buildable_zelena_area_m2']:,.0f} m² / {isect['buildable_zelena_area_ha']:.3f} ha**, "
            f"tj. {isect['zelena_pct']:.1f} % izvirnega poligona)."
        )
    if isect.get("small_or_awkward_warning_sl"):
        st.warning(f"⚠️ {isect['small_or_awkward_warning_sl']}")


def _render_active_pip_panel(pip_rule: dict[str, Any] | None, app_mode: str) -> None:
    """Render concise card showing active EUP/OPN spatial implementation conditions (PIP)."""
    if not isinstance(pip_rule, dict):
        return
    pip = pip_rule.get("pip") or {}
    verified = bool(pip_rule.get("verified"))
    has_opn = bool(pip_rule.get("has_official_opn"))
    pnrp = str(pip_rule.get("pnrp_code") or "Ni podatka")
    eup = str(pip_rule.get("eup_code") or "—")
    act_t = str(pip_rule.get("act_type") or "OPN")
    al_t = ", ".join(pip_rule.get("allowed_typologies") or []) or "Brez (nedopustno)"
    ver_pill = (
        '<span style="padding:2px 8px;border-radius:999px;background:#ECFDF5;color:#065F46;border:1px solid #A7F3D0;font-size:11.5px;font-weight:700;">🟢 Verificiran občinski PIP</span>'
        if verified
        else (
            '<span style="padding:2px 8px;border-radius:999px;background:#FEFCE8;color:#854D0E;border:1px solid #FDE68A;font-size:11.5px;font-weight:700;">🟡 Splošna pravila PNRP (občinski PIP nepreverjen)</span>'
            if has_opn
            else '<span style="padding:2px 8px;border-radius:999px;background:#F1F5F9;color:#475569;border:1px solid #CBD5E1;font-size:11.5px;font-weight:700;">⚪ Uradni OPN ni naložen</span>'
        )
    )
    items = []
    if pip.get("max_floors") is not None:
        items.append(f"<b>Max etaže:</b> {pip['max_floors']}")
    if pip.get("max_height_m") is not None:
        items.append(f"<b>Max višina:</b> {pip['max_height_m']} m")
    if pip.get("max_fz") is not None:
        items.append(f"<b>Max FZ:</b> {pip['max_fz']}")
    if pip.get("max_fi") is not None:
        items.append(f"<b>Max FI:</b> {pip['max_fi']}")
    if pip.get("min_green_pct") is not None:
        items.append(f"<b>Min FZP:</b> {pip['min_green_pct']:.0f} %")
    if pip.get("min_setback_m") is not None:
        items.append(f"<b>Odmik meja:</b> ≥{pip['min_setback_m']} m")
    if pip.get("min_spacing_m") is not None:
        items.append(f"<b>Razmik stavb:</b> ≥{pip['min_spacing_m']} m")
    if pip.get("min_parcel_m2") is not None:
        items.append(f"<b>Min parcela:</b> {pip['min_parcel_m2']:.0f} m²")
    if pip.get("parking_per_unit") is not None:
        items.append(f"<b>Parkirišča:</b> ≥{pip['parking_per_unit']} PM/stan.")
    pip_line = " · ".join(items) if items else "Ni evidentiranih številčnih PIP omejitev."
    mode_txt = "V Načinu 1 se PIP meje samodejno upoštevajo (uporabnik lahko določi le strožje pogoje)." if app_mode == "compliant" else "V Načinu 2 so PIP prikazani le informativno (raziskovalni scenarij)."
    st.markdown(
        f'<div style="padding:0.65rem 0.9rem;border-radius:10px;background:#F8FAFC;border:1px solid #CBD5E1;margin:0.4rem 0 0.65rem 0;font-size:0.84rem;color:#334155;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:4px;">'
        f'<div><b>📜 Aktivni prostorski izvedbeni pogoji (PIP):</b> {act_t} · PNRP <code>{pnrp}</code> · EUP <code>{eup}</code> · Dopustne tipologije: <b>{al_t}</b></div>'
        f'{ver_pill}</div>'
        f'<div style="margin-bottom:3px;">{pip_line}</div>'
        f'<div style="font-size:0.78rem;color:#64748B;">{mode_txt} Vir: {pip_rule.get("article_ref") or "—"}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


@st.fragment
def _render_workspace_5_studio(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any] | None,
    opn_res: dict[str, Any] | None,
) -> None:
    """Full Interactive Workspace 5: 3-Mode Site Picker + Vector Intersection + PIP Enforcement + 3D Studio + Compliance Audit."""
    _cur_mode_ws5 = st.session_state.get("app_mode", "compliant")
    _render_active_mode_badge(
        "Avtomatska izbira in narisani poligoni se vektorsko sekajo z dopustnostjo (ZELENA) in PIP pogoji."
        if _cur_mode_ws5 == "compliant"
        else "Raziskovalna hipotetična 3D zasnova (tudi izven veljavnega OPN)."
    )
    if _cur_mode_ws5 == "evaluate_opn":
        st.warning(f"⚠️ **{HYPOTHETICAL_MODE2_WARNING_SL}**")

    # Apply pending 1-click PIP adaptation BEFORE rendering parameter widgets (clamped to slider bounds)
    if "_adapt_ws5_to_pip" in st.session_state:
        _ad = st.session_state.pop("_adapt_ws5_to_pip") or {}
        if "floors_override" in _ad and _ad["floors_override"] in FLOORS_OVERRIDE_SPECS:
            st.session_state["ws5_floors_override"] = _ad["floors_override"]
            st.session_state["ws5_floors_sel"] = _ad["floors_override"]
        if "min_building_spacing_m" in _ad:
            _v_sp = max(4.0, min(16.0, float(_ad["min_building_spacing_m"])))
            st.session_state["ws5_min_spacing_m"] = _v_sp
            st.session_state["ws5_spacing_sl"] = _v_sp
        if "min_boundary_setback_m" in _ad:
            _v_sb = max(3.0, min(10.0, float(_ad["min_boundary_setback_m"])))
            st.session_state["ws5_min_setback_m"] = _v_sb
            st.session_state["ws5_setback_sl"] = _v_sb
        if "parking_per_unit" in _ad:
            _v_pk = max(1.0, min(2.5, round(float(_ad["parking_per_unit"]), 1)))
            st.session_state["ws5_parking_per_unit"] = _v_pk
            st.session_state["ws5_park_sl"] = _v_pk
        if "min_green_pct" in _ad:
            _v_gr = max(20, min(65, int(round(float(_ad["min_green_pct"]) / 5.0) * 5)))
            st.session_state["ws5_min_green_pct"] = _v_gr
            st.session_state["ws5_green_sl"] = _v_gr

    mode_labels = {
        "mcda": "🎯 Avtomatsko MCDA območje (Top 5)",
        "draw": "✏️ Ročno nariši območje na karti",
        "upload": "📂 Uvozi katastrsko parcelo (.geojson / .gpkg / .zip)",
    }
    picked_mode = st.pills(
        "Vir območja za 3D zasnovo naselja",
        options=["mcda", "draw", "upload"],
        default=st.session_state.get("ws5_site_mode", "mcda"),
        format_func=lambda k: mode_labels[k],
        key="ws5_site_mode_pills",
    )
    if picked_mode is not None:
        st.session_state["ws5_site_mode"] = picked_mode
    site_mode = str(st.session_state.get("ws5_site_mode", "mcda"))

    site_info: dict[str, Any] | None = None
    is_custom_poly = False
    site_sig = "center"
    poly_isect: dict[str, Any] | None = None
    active_pip_rule: dict[str, Any] | None = None

    if site_mode == "mcda":
        cands = (mcda_res or {}).get("candidate_sites") or []
        sel_site = st.session_state.get("selected_candidate_site")
        if cands:
            cand_labels = [
                f"#{c['rank']} — {c['area_ha']:.2f} ha · ocena {c['mean_score']:.1f}/100 · {c.get('location_hint', '')} · D96/TM ({c['centroid_d96'][0]:.0f}, {c['centroid_d96'][1]:.0f})"
                for c in cands
            ]
            default_idx = 0
            if sel_site:
                for i, c in enumerate(cands):
                    if c["rank"] == sel_site.get("rank"):
                        default_idx = i
                        break
            chosen_lbl = st.selectbox(
                "🎯 Izberi kandidatno območje (iz Top-5 MCDA)",
                options=cand_labels,
                index=default_idx,
                key="ws5_candidate_selector",
            )
            site_info = cands[cand_labels.index(chosen_lbl)]
            st.session_state["selected_candidate_site"] = site_info
            site_sig = f"mcda_r{int(site_info['rank'])}"
        elif _cur_mode_ws5 == "compliant":
            st.error((mcda_res or {}).get("no_candidate_message") or NO_CANDIDATE_MESSAGE_SL)
            st.info(
                "V **Načinu 1 (Načrtovanje v skladu s prostorskimi akti)** avtomatsko generiranje naselja "
                "na nedopustnih (RDEČIH), pogojnih (RUMENIH) ali nepreverjenih (SIVIH) površinah ni dovoljeno. "
                "Naložite uradni občinski OPN, preverite tipologijo stavb v **3. MCDA** ali preklopite na "
                "**✏️ Ročno nariši območje** oziroma **Način 2 (Vrednotenje smiselnosti OPN)**."
            )
            _render_switch_to_mode2_button("ws5_nocands")
            return
        else:
            st.info("Uporabljeno je središčno območje analize (2,25 ha), saj MCDA še ni našel povezanih kandidatnih območij.")
    elif site_mode == "draw":
        is_custom_poly = True
        site_info = _render_ws5_draw_polygon_panel(bundle, mcda_res)
        if site_info is None:
            return
        site_sig = f"draw_{site_info['area_m2']:.0f}_{site_info['centroid_d96'][0]:.0f}_{site_info['centroid_d96'][1]:.0f}"
    else:
        is_custom_poly = True
        site_info = _render_ws5_upload_parcel_panel()
        if site_info is None:
            return
        site_sig = f"up_{site_info['area_m2']:.0f}_{site_info['centroid_d96'][0]:.0f}_{site_info['centroid_d96'][1]:.0f}"

    # EXACT VECTOR INTERSECTION for drawn polygons & imported cadastral parcels (EPSG:3794)
    if is_custom_poly and site_info is not None and site_info.get("polygon_d96") is not None:
        _active_typo_ws5 = str(st.session_state.get("building_typology", "A"))
        if _cur_mode_ws5 == "compliant":
            _t_pick = st.pills(
                "Tipologija za presojo dopustnosti izbranega poligona (Način 1)",
                options=["A", "B", "C"],
                default=_active_typo_ws5 if _active_typo_ws5 in ("A", "B", "C") else "A",
                format_func=lambda k: BUILDING_TYPOLOGY_SPECS[k]["label_sl"],
                key="ws5_custom_poly_typo_pills",
            )
            if _t_pick is not None:
                _active_typo_ws5 = _t_pick
                st.session_state["building_typology"] = _t_pick

        poly_isect = intersect_polygon_with_permissibility(
            site_info["polygon_d96"],
            bundle,
            building_typology=_active_typo_ws5,
            opn_gdf=st.session_state.get("opn_uploaded_gdf"),
            min_setback_m=float(st.session_state.get("ws5_min_setback_m", 4.0)),
        )
        active_pip_rule = poly_isect.get("active_pip_rule")
        _render_polygon_intersection_panel(poly_isect, _cur_mode_ws5)

        if _cur_mode_ws5 == "compliant":
            if not poly_isect["can_generate_mode1"]:
                st.error(f"🚫 {poly_isect['block_reason_sl']}")
                _render_switch_to_mode2_button("ws5_polyblock")
                return
            # Clip 3D generation STRICTLY to the exact ZELENA intersection polygon!
            zelena_site = build_site_info_from_polygon(
                poly_isect["buildable_zelena_poly_d96"],
                label=f"{site_info.get('label', 'Območje')} (ZELENI vektorski presek)",
                is_d96=True,
                rank=int(site_info.get("rank", 0)),
            )
            if zelena_site is None:
                st.error(f"🚫 {poly_isect['block_reason_sl'] or 'Preostali ZELENI del območja ni primeren za gradnjo.'}")
                return
            site_info = zelena_site
            site_sig = f"{site_sig}_zel_{site_info['area_m2']:.0f}_{_active_typo_ws5}"

    # Resolve active EUP/OPN PIP rule for MCDA candidate sites (if not already resolved from vector intersection)
    if active_pip_rule is None and site_info is not None and site_info.get("polygon_d96") is not None:
        active_pip_rule = resolve_site_pip_rule(
            site_info["polygon_d96"],
            bundle,
            opn_gdf=st.session_state.get("opn_uploaded_gdf"),
        )
    _render_active_pip_panel(active_pip_rule, _cur_mode_ws5)

    # Parametric Urban Design Controls Panel
    with st.expander("⚙️ Parametri zasnove naselja (stanovanja, etažnost, odmiki, parkirišča, FZP)", expanded=True):
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            target_units = st.slider(
                "Ciljno št. stanovanj",
                min_value=1,
                max_value=250,
                value=max(1, min(250, int(st.session_state.get("ws5_target_units", 40)))),
                step=1,
                key="ws5_target_units_sl",
            )
            st.session_state["ws5_target_units"] = int(target_units)
        with p2:
            floors_opts = list(FLOORS_OVERRIDE_SPECS.keys())
            cur_fl = st.session_state.get("ws5_floors_override", "auto")
            floors_override = st.selectbox(
                "Etažnost objektov",
                options=floors_opts,
                index=floors_opts.index(cur_fl) if cur_fl in floors_opts else 0,
                format_func=lambda k: FLOORS_OVERRIDE_SPECS[k]["label_sl"],
                key="ws5_floors_sel",
            )
            st.session_state["ws5_floors_override"] = floors_override
        with p3:
            pad_opts = list(PAD_STRATEGY_SPECS.keys())
            cur_pad = st.session_state.get("ws5_pad_strategy", "balanced")
            pad_strategy = st.selectbox(
                "Način niveliranja platoja",
                options=pad_opts,
                index=pad_opts.index(cur_pad) if cur_pad in pad_opts else 0,
                format_func=lambda k: PAD_STRATEGY_SPECS[k]["label_sl"],
                key="ws5_pad_sel",
            )
            st.session_state["ws5_pad_strategy"] = pad_strategy
        with p4:
            if not is_custom_poly:
                max_site_area_ha = st.slider(
                    "Površina jedra naselja [ha]",
                    min_value=0.5,
                    max_value=6.0,
                    value=float(st.session_state.get("ws5_core_area_ha", 2.5)),
                    step=0.5,
                    key="ws5_core_area_slider",
                )
                st.session_state["ws5_core_area_ha"] = float(max_site_area_ha)
            else:
                max_site_area_ha = float(site_info.get("area_ha", 2.5))
                st.metric("Površina dopustne parcele", f"{max_site_area_ha:.2f} ha", help="Uporabljen je natančen vektorski poligon.")

        q1, q2, q3, q4 = st.columns(4)
        with q1:
            min_spacing_m = st.slider(
                "Min. odmik med stavbami [m]",
                min_value=4.0,
                max_value=16.0,
                value=float(st.session_state.get("ws5_min_spacing_m", 8.0)),
                step=1.0,
                key="ws5_spacing_sl",
            )
            st.session_state["ws5_min_spacing_m"] = float(min_spacing_m)
        with q2:
            min_setback_m = st.slider(
                "Min. odmik od meje [m]",
                min_value=3.0,
                max_value=10.0,
                value=float(st.session_state.get("ws5_min_setback_m", 4.0)),
                step=0.5,
                key="ws5_setback_sl",
            )
            st.session_state["ws5_min_setback_m"] = float(min_setback_m)
        with q3:
            parking_per_unit = st.slider(
                "Parkirišča [PM / stan.]",
                min_value=1.0,
                max_value=2.5,
                value=float(st.session_state.get("ws5_parking_per_unit", 1.5)),
                step=0.1,
                key="ws5_park_sl",
            )
            st.session_state["ws5_parking_per_unit"] = float(parking_per_unit)
        with q4:
            min_green_pct = st.slider(
                "Min. zelene površine FZP [%]",
                min_value=20,
                max_value=65,
                value=int(st.session_state.get("ws5_min_green_pct", 35)),
                step=5,
                key="ws5_green_sl",
            )
            st.session_state["ws5_min_green_pct"] = int(min_green_pct)

        underground_c = st.checkbox(
            "Podzemna garaža za večstanovanjske objekte (Zasnova C — 75 % PM pod zemljo za več zelenih površin)",
            value=bool(st.session_state.get("ws5_underground_parking_c", True)),
            key="ws5_ug_park_c",
        )
        st.session_state["ws5_underground_parking_c"] = bool(underground_c)

    design_params = SettlementDesignParams(
        target_units=int(target_units),
        max_site_area_ha=float(max_site_area_ha),
        floors_override=str(floors_override),
        min_building_spacing_m=float(min_spacing_m),
        min_boundary_setback_m=float(min_setback_m),
        parking_per_unit=float(parking_per_unit),
        underground_parking_for_blocks=bool(underground_c),
        min_green_pct=float(min_green_pct),
        pad_strategy=str(pad_strategy),
        is_custom_polygon=bool(is_custom_poly),
        app_mode=_cur_mode_ws5,
        pip_rule=active_pip_rule,
        enforce_pip_limits=(_cur_mode_ws5 == "compliant"),
    )

    # Check user parameters against active PIP limits & offer 1-click adaptation button in Mode 1
    pip_check = check_pip_parameter_conflicts(design_params, active_pip_rule, app_mode=_cur_mode_ws5)
    if pip_check["has_conflicts"]:
        conf_lines = "\n".join(f"- **{c['label_sl']}:** {c['message_sl']}" for c in pip_check["conflicts"])
        if _cur_mode_ws5 == "compliant":
            st.warning(
                f"⚠️ **Opozorilo glede prostorskih izvedbenih pogojev (PIP):**\n{conf_lines}\n\n"
                "V **Načinu 1** 3D model samodejno upošteva najvišje dovoljene PIP omejitve (uporabnik lahko določi le strožje pogoje)."
            )
            if st.button("🔧 Prilagodi parametre dovoljenim PIP mejam", type="secondary", key=f"ws5_adapt_pip_{site_sig}"):
                ad_p = pip_check["adapted_params"]
                st.session_state["_adapt_ws5_to_pip"] = {
                    "floors_override": ad_p.floors_override,
                    "min_building_spacing_m": ad_p.min_building_spacing_m,
                    "min_boundary_setback_m": ad_p.min_boundary_setback_m,
                    "parking_per_unit": ad_p.parking_per_unit,
                    "min_green_pct": ad_p.min_green_pct,
                }
                st.rerun(scope="fragment")
        else:
            st.info(
                f"ℹ️ **Odstopanje od evidentiranih PIP (dovoljeno v Načinu 2 — raziskovalni scenarij):**\n{conf_lines}"
            )

    _pip_sig = f"{(active_pip_rule or {}).get('pnrp_code', 'none')}_{int(bool((active_pip_rule or {}).get('verified')))}"
    params_sig = (
        f"m{_cur_mode_ws5}_p{_pip_sig}_u{design_params.target_units}_a{design_params.max_site_area_ha:.1f}_fl{design_params.floors_override}_"
        f"sp{design_params.min_building_spacing_m:.1f}_sb{design_params.min_boundary_setback_m:.1f}_"
        f"pk{design_params.parking_per_unit:.1f}_ug{int(design_params.underground_parking_for_blocks)}_"
        f"gr{design_params.min_green_pct:.0f}_ps{design_params.pad_strategy}"
    )
    run_sig = f"{st.session_state['bundle_id']}_{site_sig}_{params_sig}"
    m3d_cache = st.session_state.setdefault("_model_3d_cache", {})
    cache_key = f"gen_eval:{run_sig}:winter:12.0"
    if cache_key in m3d_cache:
        gen_b, eval_b = m3d_cache[cache_key]
    else:
        gen_b = generate_settlement_concepts(
            site_info,
            bundle,
            params=design_params,
            mcda_result=mcda_res,
            app_mode=_cur_mode_ws5,
            pip_rule=active_pip_rule,
        )
        eval_b = evaluate_settlement_concepts(gen_b, bundle, season="winter", hour=12.0)
        # Keep cache bounded so RAM stays tiny on Streamlit Cloud
        if len(m3d_cache) > 24:
            m3d_cache.clear()
        m3d_cache[cache_key] = (gen_b, eval_b)

    if gen_b.get("is_core_extracted"):
        site_rank = int(site_info["rank"]) if site_info else 0
        st.info(
            f"📐 **3D zasnova soseske:** {gen_b['site_area_ha']:.2f} ha "
            f"(najbolje ocenjeno jedro znotraj kandidatnega območja #{site_rank}, skupaj {gen_b['full_site_area_ha']:.1f} ha)."
        )

    active_concept, final_eval, active_lod = _render_3d_viewer_core(
        bundle,
        mcda_res,
        gen_b,
        eval_b,
        run_sig,
        default_concept=eval_b["recommended_key"],
        widget_prefix="ws5_3d",
        compact=False,
        site_info=site_info,
        design_params=design_params,
    )

    concept_obj = gen_b["concepts"][active_concept]
    topo_key = f"{run_sig}:{active_concept}"
    topo_store = st.session_state.setdefault("ws5_topology_reports", {})

    # Ensure active_topo is ALWAYS computed & synced (fast <0.05 s) so Semantic Card never shows stale "Ni preverjeno"
    if topo_key not in topo_store or topo_store[topo_key] is None:
        topo_store[topo_key] = run_topological_validation(
            concept_obj,
            site_info,
            bundle,
            design_params,
            existing_buildings=gen_b.get("existing_buildings"),
        )
    st.session_state["active_topology_report"] = topo_store[topo_key]

    # -----------------------------------------------------------------------
    # 5-Rule Topological Validation Panel (with Crimson Red 3D Highlighting)
    # -----------------------------------------------------------------------
    st.markdown("#### 🔍 Topološka kontrola 3D zasnove (5 pravil)")
    t_btn_c, t_tog_c, t_info_c = st.columns([1.4, 1.5, 2.1])
    with t_btn_c:
        if st.button("🔍 Zaženi topološko kontrolo", type="primary", use_container_width=True, key=f"ws5_run_topo_{topo_key}"):
            fresh_topo = run_topological_validation(
                concept_obj,
                site_info,
                bundle,
                design_params,
                existing_buildings=gen_b.get("existing_buildings"),
            )
            topo_store[topo_key] = fresh_topo
            st.session_state["active_topology_report"] = fresh_topo
            st.rerun(scope="fragment")
    with t_tog_c:
        hl_err = st.checkbox(
            "🔴 Označi problematične stavbe v 3D",
            value=bool(st.session_state.get("ws5_highlight_topo_errors", True)),
            key=f"ws5_hl_topo_{topo_key}",
        )
        if hl_err != st.session_state.get("ws5_highlight_topo_errors", True):
            st.session_state["ws5_highlight_topo_errors"] = bool(hl_err)
            st.rerun(scope="fragment")
    active_topo = topo_store.get(topo_key) or st.session_state.get("active_topology_report")
    with t_info_c:
        if active_topo is not None:
            if active_topo["invalid_count"] == 0:
                st.success(
                    f"✅ Vseh **{active_topo['total_buildings']}** stavb je topološko skladnih ({active_topo['pass_rate_pct']:.1f} %)."
                )
            else:
                st.error(
                    f"❌ **{active_topo['invalid_count']} / {active_topo['total_buildings']}** stavb ne izpolnjuje vseh pravil "
                    f"(skladnost {active_topo['pass_rate_pct']:.1f} %)."
                )
        else:
            st.caption("Preveri prekrivanje stavb, minimalne odmike, dostop do ceste, lego na terenu in mejo gradbenega območja.")

    if active_topo is not None:
        r_pills = []
        for rk in ("overlap", "spacing_setback", "road_access", "terrain_fit", "within_boundary"):
            rs = active_topo["rule_summary"][rk]
            if rs["passed"]:
                r_pills.append(
                    f'<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:#ECFDF5;'
                    f'color:#065F46;border:1px solid #A7F3D0;font-size:0.82rem;font-weight:600;margin-right:6px;margin-bottom:6px;">'
                    f'✅ {rs["short_sl"]}</span>'
                )
            else:
                r_pills.append(
                    f'<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:#FEF2F2;'
                    f'color:#991B1B;border:1px solid #FECACA;font-size:0.82rem;font-weight:600;margin-right:6px;margin-bottom:6px;">'
                    f'❌ {rs["short_sl"]} ({rs["fail_count"]})</span>'
                )
        st.markdown("<div>" + "".join(r_pills) + "</div>", unsafe_allow_html=True)
        if active_topo["issues_table"]:
            st.markdown("##### Tabela topoloških napak")
            st.dataframe(pd.DataFrame(active_topo["issues_table"]), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # Post-Generation Regulatory & Geometric Compliance Audit Table
    # -----------------------------------------------------------------------
    st.markdown("#### 📋 Preveritev skladnosti 3D zasnove s prostorskimi pogoji (PIP)")
    comp_audit = run_compliance_audit(
        concept_obj,
        site_info,
        bundle,
        design_params,
        pip_rule=active_pip_rule,
        polygon_intersection=poly_isect,
        topology_report=active_topo,
        app_mode=_cur_mode_ws5,
    )
    if _cur_mode_ws5 == "evaluate_opn":
        st.warning(f"⚠️ **{HYPOTHETICAL_MODE2_WARNING_SL}**")
    elif comp_audit["fail_count"] > 0:
        st.error(
            f"🔴 **Zasnova NI skladna ({comp_audit['fail_count']} neizpolnjenih pogojev)** · "
            f"Izpolnjeno: {comp_audit['pass_count']} · Pogojno: {comp_audit['conditional_count']} · "
            f"Ni bilo mogoče preveriti: {comp_audit['unverified_count']}."
        )
    elif comp_audit["is_compliant"]:
        st.success(
            f"🟢 **Vsi preverjeni pogoji so izpolnjeni ({comp_audit['pass_count']}/{comp_audit['total_checks']})** "
            f"(informativna prostorska preveritev)."
        )
    else:
        st.warning(
            f"🟡 **{comp_audit['overall_status']}** · "
            f"Izpolnjeno: {comp_audit['pass_count']} · Pogojno: {comp_audit['conditional_count']} · "
            f"Ni bilo mogoče preveriti: {comp_audit['unverified_count']} · Neizpolnjeno: {comp_audit['fail_count']}."
        )

    def _style_compliance_status(val: Any) -> str:
        sp = COMPLIANCE_STATUS_SPECS.get(str(val))
        if sp:
            return f"background-color: {sp['bg']}; color: {sp['fg']}; font-weight: 700;"
        return ""

    audit_df = comp_audit["audit_df"]
    try:
        st.dataframe(
            audit_df.style.map(_style_compliance_status, subset=["Rezultat preverjanja"]),
            use_container_width=True,
            hide_index=True,
        )
    except Exception:
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

    _slug_ca = get_elaborat_municipality_slug(bundle)
    ca_c1, ca_c2 = st.columns([1.4, 2.6])
    with ca_c1:
        st.download_button(
            "💾 Prenesi tabelo skladnosti (.csv)",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name=f"geonaselje_skladnost_{active_concept}_{_slug_ca}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"ws5_dl_compliance_csv_{topo_key}",
        )
    with ca_c2:
        st.caption(f"ℹ️ {comp_audit['disclaimer_sl']}")

    # -----------------------------------------------------------------------
    # Interactive Semantic Building Inspector (Click Footprint + Selectbox)
    # -----------------------------------------------------------------------
    st.markdown("#### 🏢 Semantični pregledovalnik posamezne stavbe")
    bldg_list = concept_obj.get("proposed_buildings") or []
    if bldg_list:
        bldg_ids = [b["id"] for b in bldg_list]
        cur_sel_id = st.session_state.get("ws5_selected_bldg_id")
        if cur_sel_id not in bldg_ids:
            cur_sel_id = bldg_ids[0]
            st.session_state["ws5_selected_bldg_id"] = cur_sel_id

        insp_left, insp_right = st.columns([1.25, 1.75])
        with insp_left:
            picked_id = st.selectbox(
                "Izberi stavbo po ID (ali klikni na tloris spodaj)",
                options=bldg_ids,
                index=bldg_ids.index(cur_sel_id),
                key=f"ws5_bldg_selbox_{topo_key}",
            )
            if picked_id != cur_sel_id:
                st.session_state["ws5_selected_bldg_id"] = picked_id
                st.rerun(scope="fragment")

            fig_sel = build_building_selector_map_figure(
                concept_obj,
                gen_b,
                selected_building_id=cur_sel_id,
                topology_report=active_topo if st.session_state.get("ws5_highlight_topo_errors", True) else None,
            )
            sel_ev = st.plotly_chart(
                fig_sel,
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key=f"ws5_bldg_clickmap_{topo_key}",
            )
            try:
                pts = (sel_ev or {}).get("selection", {}).get("points", [])
                if pts:
                    clicked_bid = pts[0].get("customdata")
                    if clicked_bid in bldg_ids and clicked_bid != cur_sel_id:
                        st.session_state["ws5_selected_bldg_id"] = clicked_bid
                        st.rerun(scope="fragment")
            except Exception:
                pass

        with insp_right:
            sel_bldg = next((b for b in bldg_list if b["id"] == cur_sel_id), bldg_list[0])
            rec = get_building_semantic_record(sel_bldg, topology_report=active_topo, lod_level=active_lod)
            topo_badge_bg = "#ECFDF5" if rec["topology_valid"] else "#FEF2F2"
            topo_badge_fg = "#065F46" if rec["topology_valid"] else "#991B1B"
            st.markdown(
                f"""
                <div class="gn-card" style="padding:0.9rem 1.05rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;flex-wrap:wrap;gap:6px;">
                    <div style="font-size:1.05rem;font-weight:700;color:#0F172A;">🏢 {rec['id']} — {rec['typology_and_roof']}</div>
                    <span style="padding:3px 10px;border-radius:999px;background:{topo_badge_bg};color:{topo_badge_fg};font-size:0.80rem;font-weight:600;">{rec['topology_status']}</span>
                  </div>
                  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0.65rem;font-size:0.84rem;color:#334155;">
                    <div style="background:#F8FAFC;padding:0.55rem 0.7rem;border-radius:8px;border:1px solid #E2E8F0;">
                      <div style="font-weight:700;color:#0F766E;margin-bottom:4px;">📍 Identifikacija in lega</div>
                      <div><b>D96/TM:</b> {rec['d96_str']}</div>
                      <div><b>WGS84:</b> {rec['wgs84_str']}</div>
                      <div><b>Kota platoja:</b> {rec['z_pad_m']:.2f} m n.m.</div>
                    </div>
                    <div style="background:#F8FAFC;padding:0.55rem 0.7rem;border-radius:8px;border:1px solid #E2E8F0;">
                      <div style="font-weight:700;color:#0F766E;margin-bottom:4px;">📐 Geometrija ({active_lod})</div>
                      <div><b>Etažnost:</b> {rec['floors_sl']} ({rec['floors']} et.)</div>
                      <div><b>Kap / Sleme:</b> {rec['eave_height_m']:.1f} m / {rec['ridge_height_m']:.1f} m</div>
                      <div><b>Tloris / BTP:</b> {rec['footprint_m2']:.0f} m² / {rec['btp_m2']:.0f} m²</div>
                      <div><b>Prostornina ({active_lod}):</b> {rec['volume_m3']:,.0f} m³</div>
                    </div>
                    <div style="background:#F8FAFC;padding:0.55rem 0.7rem;border-radius:8px;border:1px solid #E2E8F0;">
                      <div style="font-weight:700;color:#0F766E;margin-bottom:4px;">🏠 Program in raba</div>
                      <div><b>Število stanovanj:</b> {rec['units']}</div>
                      <div><b>Parkirna mesta:</b> {rec['parking_spaces']} PM</div>
                      <div><b>Streha:</b> {rec['roof_type_sl']}</div>
                    </div>
                    <div style="background:#F8FAFC;padding:0.55rem 0.7rem;border-radius:8px;border:1px solid #E2E8F0;">
                      <div style="font-weight:700;color:#0F766E;margin-bottom:4px;">☀️ Okolje in zemeljska dela</div>
                      <div><b>Sonce:</b> {rec['daily_sun_hours']:.1f} h/dan ({rec['daily_unshaded_pct']:.1f} %)</div>
                      <div><b>Izkop / Nasip:</b> {rec['cut_m3']:.0f} m³ / {rec['fill_m3']:.0f} m³</div>
                      <div><b>Bilanca:</b> {rec['net_balance_m3']:+.0f} m³ · naklon {rec['slope_deg']:.1f}°</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            sem_df = build_buildings_semantic_dataframe(concept_obj, topology_report=active_topo, lod_level=active_lod)
            slug_s = get_elaborat_municipality_slug(bundle)
            st.download_button(
                "💾 Prenesi semantično tabelo stavb (.csv)",
                data=sem_df.to_csv(index=False).encode("utf-8"),
                file_name=f"geonaselje_semantika_stavb_{active_concept}_{slug_s}.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"ws5_dl_sem_csv_{topo_key}",
            )

    st.session_state["model_3d_result"] = {
        "gen": gen_b,
        "eval": final_eval,
        "active_concept": active_concept,
        "site_info": site_info,
        "lod_level": active_lod,
        "topology_report": active_topo,
    }
    st.session_state["model_3d_run_id"] = run_sig

    # 2-Column Thesis-Ready Engineering Row: 2D Geodetic Cross-Section & Hourly Solar Curve
    st.markdown("#### 📐 Geodetski prerez terena (Izkop / Nasip) in urni potek osončenosti")
    ch_left, ch_right = st.columns(2)
    with ch_left:
        xsec_axis = st.pills(
            "Smer 2D prereza terena",
            options=["steepest", "ew"],
            default=st.session_state.get("ws5_xsec_axis", "steepest"),
            format_func=lambda a: "⬇️ Glavna padnica (največji naklon)" if a == "steepest" else "↔️ Prečni prerez (Z–V)",
            key=f"ws5_xsec_axis_{run_sig}",
        ) or "steepest"
        st.session_state["ws5_xsec_axis"] = xsec_axis
        fig_xsec = build_terrain_cross_section_figure(
            gen_b["concepts"][active_concept],
            bundle,
            axis=xsec_axis,
        )
        st.plotly_chart(fig_xsec, use_container_width=True)
    with ch_right:
        st.caption("Urni model osončenosti vključuje sence predlaganih stavb, sosednjih OSM stavb ter senčenje horizonta reliefa (DMR).")
        fig_solar = build_hourly_solar_curve_figure(final_eval)
        st.plotly_chart(fig_solar, use_container_width=True)

    st.success(f"🏆 **Priporočilo modela:** {final_eval['recommended_reason_sl']}")

    st.markdown("#### 📊 Primerjava urbanističnih zasnov (A vs. B vs. C)")
    st.dataframe(final_eval["comparison_df"], use_container_width=True, hide_index=True)
    _render_3d_comparison_chart(final_eval)

    # -----------------------------------------------------------------------
    # 3D Multi-Site Benchmark Across Top-5 MCDA Locations (2D vs. 3D Reality)
    # -----------------------------------------------------------------------
    cands_for_bench = (mcda_res or {}).get("candidate_sites") or []
    if len(cands_for_bench) >= 2:
        st.markdown("#### 🏆 3D primerjava vseh Top 5 lokacij (2D MCDA vs. 3D realnost)")
        st.caption(
            "Preveri, ali lokacija #1 iz 2D večkriterijske analize (MCDA) ostane najboljša tudi po dejanski 3D postavitvi "
            f"enakega naselja (**{CONCEPT_SPECS[active_concept]['short_sl']}**, enaki parametri, odmiki, parkirišča in FZP)."
        )
        bench_cache = st.session_state.setdefault("_benchmark_top5_cache", {})
        bench_season = str(final_eval.get("season", "winter"))
        bench_key = f"{st.session_state['bundle_id']}_{active_concept}_{params_sig}_{bench_season}"

        b_btn_c, b_stat_c = st.columns([1.8, 2.2])
        with b_btn_c:
            if st.button(
                f"🚀 Primerjaj enako naselje na vseh {min(5, len(cands_for_bench))} MCDA lokacijah",
                type="primary",
                use_container_width=True,
                key=f"ws5_run_bench_{bench_key}",
            ):
                with st.spinner("Izvajam 3D postavitev, urno osončenost, bilanco izkopov in topološko kontrolo za Top 5 lokacij..."):
                    bench_cache[bench_key] = benchmark_top5_sites_in_3d(
                        cands_for_bench,
                        bundle,
                        concept_key=active_concept,
                        params=design_params,
                        season=bench_season,
                        mcda_result=mcda_res,
                        app_mode=_cur_mode_ws5,
                        opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                    )
                st.rerun(scope="fragment")
        bench_res = bench_cache.get(bench_key)
        with b_stat_c:
            if bench_res is not None:
                w3 = bench_res.get("winner_3d")
                if w3:
                    st.caption(
                        f"Aktivna primerjava: **{CONCEPT_SPECS[active_concept]['short_sl']}** · "
                        f"Sezona: **{SEASON_SPECS.get(bench_season, {}).get('label_sl', bench_season)}** · "
                        f"3D zmagovalec: **Lokacija #{w3['rank_2d']}** ({w3['score_3d']:.1f}/100)"
                    )

        if bench_res is not None:
            if bench_res.get("is_hypothetical_mode2"):
                st.warning(f"⚠️ **{HYPOTHETICAL_MODE2_WARNING_SL}**")
            if bench_res.get("rank_changed"):
                st.warning(f"🔄 {bench_res['benchmark_summary_sl']}")
            else:
                st.success(f"✅ {bench_res['benchmark_summary_sl']}")

            st.dataframe(bench_res["comparison_df"], use_container_width=True, hide_index=True)

            bc1, bc2 = st.columns(2)
            with bc1:
                st.plotly_chart(build_benchmark_rank_chart(bench_res), use_container_width=True)
            with bc2:
                st.plotly_chart(build_benchmark_earthwork_solar_chart(bench_res), use_container_width=True)

            ba1, ba2 = st.columns(2)
            with ba1:
                w3 = bench_res.get("winner_3d")
                if w3 is not None and st.button(
                    f"🔍 Odpri 3D zmagovalca (Lokacija #{w3['rank_2d']}) v pregledovalniku",
                    use_container_width=True,
                    key=f"ws5_open_3d_winner_{bench_key}",
                ):
                    st.session_state["ws5_site_mode"] = "mcda"
                    st.session_state["selected_candidate_site"] = w3["site_info"]
                    st.rerun(scope="fragment")
            with ba2:
                slug_b = get_elaborat_municipality_slug(bundle)
                st.download_button(
                    "💾 Prenesi primerjavo Top 5 (.csv)",
                    data=bench_res["comparison_df"].to_csv(index=False).encode("utf-8"),
                    file_name=f"geonaselje_top5_3d_primerjava_{active_concept}_{slug_b}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"ws5_dl_bench_csv_{bench_key}",
                )

    # -----------------------------------------------------------------------
    # Complete Seminar / Thesis Export Bar + Validated CityJSON v2.0 (EPSG:3794)
    # -----------------------------------------------------------------------
    st.markdown("#### 💾 Izvoz 3D modela (CityJSON v2.0, GeoJSON) in celovitega tehničnega poročila")
    if _cur_mode_ws5 == "evaluate_opn":
        st.warning(f"⚠️ **{HYPOTHETICAL_MODE2_WARNING_SL}**")
    slug = get_elaborat_municipality_slug(bundle)

    # Build & structurally validate CityJSON v2.0 for active concept + active LoD
    _cj_dict, cj_bytes, cj_val = export_settlement_to_cityjson(
        concept_obj,
        site_info,
        bundle,
        lod_level=active_lod,
        include_roads=True,
        include_green=True,
        topology_report=active_topo,
    )
    st.session_state["active_cityjson_validation"] = cj_val
    st.session_state["active_compliance_audit"] = comp_audit
    lod_slug = active_lod.lower().replace(" ", "")

    cj_c1, cj_c2 = st.columns([1.8, 2.2])
    with cj_c1:
        st.download_button(
            f"🧊 Prenesi 3D model v CityJSON v2.0 ({active_lod}, .city.json)",
            data=cj_bytes,
            file_name=f"geonaselje_{slug}_{active_concept}_{lod_slug}.city.json",
            mime="application/json",
            type="primary",
            use_container_width=True,
            key=f"ws5_dl_cityjson_{topo_key}_{lod_slug}",
        )
    with cj_c2:
        st.link_button(
            "🌐 Odpri v pregledovalniku ninja.cityjson.org",
            url="https://ninja.cityjson.org/",
            use_container_width=True,
        )

    if cj_val["is_valid"]:
        st.markdown(
            f'<div style="padding:6px 12px;border-radius:8px;background:#ECFDF5;border:1px solid #A7F3D0;'
            f'color:#065F46;font-size:0.83rem;margin-bottom:0.6rem;">'
            f'✅ <b>Veljaven CityJSON v2.0</b> · <code>EPSG:3794 (D96/TM)</code> · '
            f'<b>{cj_val["n_city_objects"]}</b> objektov ({cj_val["n_buildings"]} stavb) · '
            f'<b>{cj_val["n_vertices"]}</b> kvantiziranih oglišč · '
            f'<b>{cj_val["n_semantic_surfaces"]}</b> semantičnih ploskev (LoD {cj_val["lod"]}). '
            f'Preneseno datoteko <code>.city.json</code> lahko povlečete neposredno v <b>Ninja</b> ali <b>QGIS (CityJSON Loader)</b>.'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning("CityJSON opozorilo: " + "; ".join(cj_val["errors"][:3]))

    rep_pdf_bytes = build_full_elaborat_pdf(
        bundle,
        mcda_result=mcda_res,
        opn_result=opn_res,
        model_3d_gen=gen_b,
        model_3d_eval=final_eval,
        permissibility_result=st.session_state.get("permissibility_result"),
        sensitivity_result=st.session_state.get("mcda_sensitivity_result"),
        topology_report=active_topo,
        benchmark_result=bench_res if len(cands_for_bench) >= 2 else None,
        cityjson_validation=cj_val,
        compliance_audit=comp_audit,
        parcel_comparison_result=st.session_state.get("pa_last_result"),
        app_mode=_cur_mode_ws5,
        lod_level=active_lod,
    )

    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        gj_bytes = export_concept_geojson(gen_b, concept_key=active_concept)
        st.download_button(
            f"💾 3D zasnova {active_concept} (.geojson)",
            data=gj_bytes,
            file_name=f"geonaselje_3d_zasnova_{active_concept}_{slug}.geojson",
            mime="application/geo+json",
            use_container_width=True,
        )
    with ex2:
        csv_comp = final_eval["comparison_df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "💾 Primerjava zasnov (.csv)",
            data=csv_comp,
            file_name=f"geonaselje_primerjava_zasnov_{slug}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex3:
        st.download_button(
            "📄 Prenesi celoten elaborat (.pdf)",
            data=rep_pdf_bytes,
            file_name=f"geonaselje_3d_elaborat_{slug}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def _pa_next_parcel_letter(existing: list[dict[str, Any]]) -> str:
    used = {str(p.get("name", "")).strip() for p in existing}
    for i in range(26):
        cand = f"Parcela {chr(65 + i)}"
        if cand not in used:
            return cand
    return f"Parcela #{len(existing) + 1}"


def _pa_style_comparison_table(df_display: pd.DataFrame, raw_df: pd.DataFrame) -> Any:
    """Highlight best values per indicator in green and prohibited/non-fit cells in soft red."""
    styles = pd.DataFrame("", index=df_display.index, columns=df_display.columns)
    best_css = "background-color: #DCFCE7; color: #14532D; font-weight: 700;"
    bad_css = "background-color: #FEE2E2; color: #991B1B; font-weight: 600;"

    # Higher is better columns
    for col in (
        "Površina parcele [m²]",
        "Uporabna površina [m²]",
        "Zimsko sonce (21. 12.) [h]",
        "Poletno sonce (21. 6.) [h]",
        "Ocena 2D-analize",
        "Ocena po 3D-modeliranju",
    ):
        if col in raw_df.columns:
            s = pd.to_numeric(raw_df[col], errors="coerce").dropna()
            if not s.empty:
                best_val = s.max()
                for idx in s[s == best_val].index:
                    if idx in styles.index and col in styles.columns:
                        styles.loc[idx, col] = best_css

    # Lower is better columns
    for col in (
        "Nakupna cena [€]",
        "Povprečni naklon [°]",
        "Št. dodatnih preveritev",
        "Stroški priprave zemljišča [€]",
        "Skupni ocenjeni stroški [€]",
    ):
        if col in raw_df.columns:
            s = pd.to_numeric(raw_df[col], errors="coerce").dropna()
            if not s.empty:
                best_val = s.min()
                for idx in s[s == best_val].index:
                    if idx in styles.index and col in styles.columns:
                        styles.loc[idx, col] = best_css

    # Helper numeric columns for Solar (max) & Earthworks (min)
    if "_solar_num" in raw_df.columns and "Osončenost" in styles.columns:
        s = pd.to_numeric(raw_df["_solar_num"], errors="coerce").dropna()
        if not s.empty:
            best_val = s.max()
            for idx in s[s == best_val].index:
                if idx in styles.index:
                    styles.loc[idx, "Osončenost"] = best_css

    if "_ew_num" in raw_df.columns and "Količina izkopa in nasipa" in styles.columns:
        s = pd.to_numeric(raw_df["_ew_num"], errors="coerce").dropna()
        if not s.empty:
            best_val = s.min()
            for idx in s[s == best_val].index:
                if idx in styles.index:
                    styles.loc[idx, "Količina izkopa in nasipa"] = best_css

    # Text status highlights
    for idx in df_display.index:
        if "Končna uvrstitev" in df_display.columns:
            val = str(df_display.loc[idx, "Končna uvrstitev"])
            if val == "#1":
                styles.loc[idx, "Končna uvrstitev"] = best_css
            elif "Ni mogoče" in val:
                styles.loc[idx, "Končna uvrstitev"] = bad_css
        if "Možnost umestitve želene hiše" in df_display.columns:
            val = str(df_display.loc[idx, "Možnost umestitve želene hiše"])
            if val.startswith("Da"):
                styles.loc[idx, "Možnost umestitve želene hiše"] = best_css
            elif "Ni mogoče" in val:
                styles.loc[idx, "Možnost umestitve želene hiše"] = bad_css
        if "Dopustnost gradnje" in df_display.columns:
            val = str(df_display.loc[idx, "Dopustnost gradnje"])
            if val.startswith("ZELENA"):
                styles.loc[idx, "Dopustnost gradnje"] = best_css
            elif "RDEČA" in val:
                styles.loc[idx, "Dopustnost gradnje"] = bad_css

    return df_display.style.apply(lambda _: styles, axis=None)


def _render_cadastral_parcel_finder_panel(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any] | None,
    parcels_list: list[dict[str, Any]],
    cur_mode: str,
    cur_typo: str,
) -> None:
    """Real Cadastral Parcels (GURS KN / GPKG / GeoJSON / SHP): Mode A (Auto Search) & Mode B (Targeted Selection)."""
    from pyproj import Transformer as _TfKp
    from shapely.geometry import mapping as _kp_mapping
    from shapely.ops import transform as _kp_transform

    cur_bid = st.session_state.get("bundle_id")
    if st.session_state.get("kp_bundle_id") != cur_bid:
        st.session_state["kp_loaded_gdf"] = None
        st.session_state["kp_source_label"] = ""
        st.session_state["kp_fetch_warning"] = ""
        st.session_state["kp_analysis_res"] = None
        st.session_state["kp_top5_3d_res"] = None
        st.session_state["kp_cluster_res"] = None
        st.session_state["kp_parcel_prices"] = {}
        st.session_state["kp_bundle_id"] = cur_bid

    with st.container(border=True):
        st.markdown("### 🏛️ Dejanske katastrske parcele (GURS KN / uvoz) — Način A (iskanje) in Način B (izbor)")
        sm_opts = ["mode_a", "mode_b"]
        cur_sm = str(st.session_state.get("kp_search_mode", "mode_a"))
        if cur_sm not in sm_opts:
            cur_sm = "mode_a"
        sel_sm = st.pills(
            "Način iskanja katastrskih parcel",
            options=sm_opts,
            default=cur_sm,
            format_func=lambda m: (
                "🔍 Način A: Nimam še izbrane parcele (samodejno iskanje)"
                if m == "mode_a"
                else "📍 Način B: Že imam izbrano parcelo (klik / K.O. + št. / uvoz)"
            ),
            key="kp_search_mode_pills",
        ) or cur_sm
        st.session_state["kp_search_mode"] = sel_sm

        # Source loader row: Official GURS KN WFS/OGC OR Manual File Upload (NEVER synthetic!)
        lc1, lc2 = st.columns([1.2, 1.4])
        with lc1:
            if st.button("🏛️ Naloži dejanske parcele GURS KN (WFS / OGC)", type="primary", use_container_width=True, key="kp_btn_fetch_gurs"):
                mg = bundle["master_grid"]
                bb = mg.get("bbox_3794")
                if bb:
                    with st.spinner("Pridobivam uradne vektorske parcele GURS Katastra nepremičnin v D96/TM …"):
                        f_res = fetch_gurs_cadastral_parcels(bb, max_features=350)
                    if f_res["status"] == "ok" and not f_res["gdf"].empty:
                        st.session_state["kp_loaded_gdf"] = f_res["gdf"]
                        st.session_state["kp_source_label"] = f_res["source_label"]
                        st.session_state["kp_fetch_warning"] = ""
                        st.session_state["kp_analysis_res"] = None
                        st.session_state["kp_top5_3d_res"] = None
                        st.session_state["kp_cluster_res"] = None
                    else:
                        st.session_state["kp_loaded_gdf"] = None
                        st.session_state["kp_source_label"] = ""
                        st.session_state["kp_fetch_warning"] = f_res["warning_sl"]
        with lc2:
            up_kp = st.file_uploader(
                "Ali ročno naložite dejanske parcele (.gpkg, .geojson, .zip SHP)",
                type=["gpkg", "geojson", "json", "zip"],
                key="kp_file_uploader",
                label_visibility="collapsed",
            )
            if up_kp is not None and st.button("📥 Naloži uvožene katastrske parcele", use_container_width=True, key="kp_btn_load_upload"):
                u_res = load_uploaded_cadastral_parcels(up_kp.getvalue(), up_kp.name)
                if u_res["status"] == "ok":
                    st.session_state["kp_loaded_gdf"] = u_res["gdf"]
                    st.session_state["kp_source_label"] = u_res["source_label"]
                    st.session_state["kp_fetch_warning"] = ""
                    st.session_state["kp_analysis_res"] = None
                    st.session_state["kp_top5_3d_res"] = None
                    st.session_state["kp_cluster_res"] = None
                else:
                    st.session_state["kp_fetch_warning"] = u_res["warning_sl"]

        if st.session_state.get("kp_fetch_warning"):
            st.warning(f"⚠️ {st.session_state['kp_fetch_warning']}")

        kp_gdf = st.session_state.get("kp_loaded_gdf")
        if kp_gdf is not None and not kp_gdf.empty:
            st.success(f"✅ Naloženih **{len(kp_gdf)}** dejanskih katastrskih parcel ({st.session_state.get('kp_source_label', 'D96/TM')}).")
        else:
            st.caption("Kliknite zgornji gumb za pridobitev dejanskih parcel GURS KN ali naložite izvoz parcel iz eProstora (GPKG/GeoJSON/SHP ZIP).")

        # User Requirements Controls (shared by Mode A & Mode B)
        with st.expander("⚙️ Zahteve uporabnika (površina, naklon, osončenost, hiša, vrt, proračun)", expanded=(sel_sm == "mode_a")):
            rq1, rq2, rq3, rq4 = st.columns(4)
            with rq1:
                req_purpose = st.selectbox(
                    "Namen gradnje",
                    options=["enostanovanjska_hisa", "stanovanjsko_naselje"],
                    format_func=lambda p: "Enostanovanjska hiša" if p == "enostanovanjska_hisa" else "Stanovanjsko naselje",
                    key="kp_req_purpose",
                )
                req_min_a = st.number_input("Min. površina parcele [m²]", min_value=100.0, max_value=20000.0, value=400.0, step=50.0, key="kp_req_min_a")
                req_max_a = st.number_input("Maks. površina parcele [m²]", min_value=200.0, max_value=100000.0, value=5000.0, step=100.0, key="kp_req_max_a")
            with rq2:
                req_min_u = st.number_input("Min. uporabna površina [m²]", min_value=100.0, max_value=20000.0, value=300.0, step=50.0, key="kp_req_min_u")
                req_max_sl = st.number_input("Maks. naklon terena [°]", min_value=2.0, max_value=35.0, value=16.0, step=1.0, key="kp_req_max_sl")
                req_min_sol = st.number_input("Min. osončenost [0–100]", min_value=0.0, max_value=100.0, value=45.0, step=5.0, key="kp_req_min_sol")
            with rq3:
                req_max_rd = st.number_input("Maks. oddaljenost ceste [m]", min_value=20.0, max_value=3000.0, value=250.0, step=25.0, key="kp_req_max_rd")
                req_max_sv = st.number_input("Maks. oddaljenost storitev [m]", min_value=100.0, max_value=10000.0, value=2500.0, step=100.0, key="kp_req_max_sv")
                req_min_g = st.number_input("Min. površina vrta [m²]", min_value=0.0, max_value=5000.0, value=150.0, step=25.0, key="kp_req_min_g")
            with rq4:
                req_hw = st.number_input("Želena širina hiše [m]", min_value=5.0, max_value=30.0, value=12.0, step=0.5, key="kp_req_hw")
                req_hl = st.number_input("Želena dolžina hiše [m]", min_value=5.0, max_value=30.0, value=10.0, step=0.5, key="kp_req_hl")
                req_bud = st.number_input("Maks. proračun [€] (0 = brez omejitve)", min_value=0.0, max_value=5000000.0, value=0.0, step=10000.0, key="kp_req_bud")
            rq5, rq6 = st.columns(2)
            with rq5:
                req_fl = st.selectbox("Število etaž", options=[1, 2, 3], index=1, key="kp_req_fl")
            with rq6:
                req_sb = st.number_input("Min. odmiki od mej [m]", min_value=1.5, max_value=10.0, value=4.0, step=0.5, key="kp_req_sb")

            reqs_obj = ParcelSearchRequirements(
                building_purpose=str(req_purpose),
                min_area_m2=float(req_min_a),
                max_area_m2=float(req_max_a),
                min_usable_area_m2=float(req_min_u),
                max_slope_deg=float(req_max_sl),
                min_solar_index=float(req_min_sol),
                max_road_dist_m=float(req_max_rd),
                max_services_dist_m=float(req_max_sv),
                house_width_m=float(req_hw),
                house_length_m=float(req_hl),
                house_floors=int(req_fl),
                min_setback_m=float(req_sb),
                min_garden_m2=float(req_min_g),
                max_budget_eur=float(req_bud) if req_bud > 0 else None,
            )

        if kp_gdf is None or kp_gdf.empty:
            return

        # MODE A: Automatic search & OPN compliance ranking across loaded real cadastral parcels
        if sel_sm == "mode_a":
            if st.button("🔎 Analiziraj in razvrsti vse naložene katastrske parcele (D96/TM + OPN + zazidljivost)", type="primary", use_container_width=True, key="kp_btn_run_mode_a"):
                with st.spinner("Izvajam consko prostorsko analizo, OPN dopustnost in geometrijsko zazidljivost …"):
                    st.session_state["kp_analysis_res"] = analyze_cadastral_parcels(
                        kp_gdf,
                        bundle,
                        mcda_result=mcda_res,
                        requirements=reqs_obj,
                        app_mode=cur_mode,
                        building_typology=cur_typo,
                        opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                        check_buildability=True,
                    )
                    st.session_state["kp_top5_3d_res"] = None
                    st.session_state["kp_cluster_res"] = None

            kp_res = st.session_state.get("kp_analysis_res")
            if kp_res is not None:
                cts = kp_res["counts_by_status"]
                km1, km2, km3, km4 = st.columns(4)
                with km1:
                    st.metric("🟢 ZELENA (ustrezne)", cts.get("ZELENA", 0))
                with km2:
                    st.metric("🟡 RUMENA (pogojne)", cts.get("RUMENA", 0))
                with km3:
                    st.metric("🔴 RDEČA (izključene)", cts.get("RDEČA", 0))
                with km4:
                    st.metric("⚪ SIVA (premalo pod.)", cts.get("SIVA", 0))

                if kp_res.get("missing_regimes_sl"):
                    st.caption("⚠️ Manjkajoči uradni varstveni sloji (NE pomenijo odsotnosti omejitev): " + ", ".join(kp_res["missing_regimes_sl"]))

                st.dataframe(kp_res["summary_df"], use_container_width=True, hide_index=True)

                # Top 5 real parcels: optional asking prices + 3D identical-house re-ranking
                top5_pool = (kp_res["recommended_records"] or kp_res["recommended_relaxed_records"])[:5]
                if top5_pool:
                    with st.expander(f"🏗️ 3D prerazvrstitev Top {len(top5_pool)} dejanskih parcel (enaka hiša + nakupne cene)", expanded=True):
                        st.caption(
                            "Vnesite znano nakupno ceno za posamezno parcelo (`0` = **Ni podatka** — neznana cena se NIKOLI ne obravnava kot 0 € "
                            "in se izključi iz primerjave skupnih nakupnih stroškov)."
                        )
                        p_prices_state: dict[str, dict[str, Any]] = st.session_state.setdefault("kp_parcel_prices", {})
                        for idx_p, rec_p in enumerate(top5_pool):
                            pid_k = str(rec_p["parcel_id"])
                            cur_cfg = p_prices_state.get(pid_k) or {}
                            pc1, pc2, pc3 = st.columns([1.8, 0.9, 1.1])
                            with pc1:
                                st.markdown(f"**{idx_p + 1}. {rec_p['name']}** ({rec_p['total_area_m2']:,.0f} m² · uporabno {rec_p['usable_area_m2']:,.0f} m²)")
                            with pc2:
                                p_mode_sel = st.selectbox(
                                    "Način cene",
                                    options=["total", "per_m2"],
                                    index=0 if cur_cfg.get("price_mode", "total") == "total" else 1,
                                    format_func=lambda m: "Skupaj [€]" if m == "total" else "Na m² [€/m²]",
                                    key=f"kp_pmode_{idx_p}",
                                    label_visibility="collapsed",
                                )
                            with pc3:
                                def_val = (
                                    float(cur_cfg.get("asking_price_eur") or 0.0)
                                    if p_mode_sel == "total"
                                    else float(cur_cfg.get("price_per_m2_eur") or 0.0)
                                )
                                entered_v = st.number_input(
                                    "Cena (0 = Ni podatka)",
                                    min_value=0.0,
                                    max_value=5000000.0 if p_mode_sel == "total" else 5000.0,
                                    value=def_val,
                                    step=5000.0 if p_mode_sel == "total" else 10.0,
                                    key=f"kp_pval_{idx_p}",
                                    label_visibility="collapsed",
                                )
                            p_prices_state[pid_k] = {
                                "price_mode": p_mode_sel,
                                "asking_price_eur": float(entered_v) if (p_mode_sel == "total" and entered_v > 0) else None,
                                "price_per_m2_eur": float(entered_v) if (p_mode_sel == "per_m2" and entered_v > 0) else None,
                            }

                        act_c1, act_c2 = st.columns([1.2, 1.0])
                        with act_c1:
                            if st.button(
                                f"🏗️ Izvedi 3D analizo in prerazvrstitev Top {len(top5_pool)} parcel",
                                type="primary",
                                use_container_width=True,
                                key="kp_btn_run_top5_3d",
                            ):
                                cur_pa_w = {k: float(st.session_state.get(f"pa_w_{k}", DEFAULT_PARCEL_WEIGHTS[k])) for k in PARCEL_CRITERIA_KEYS}
                                with st.spinner("Umeščam enako 3D hišo na Top 5 dejanskih parcel (izkop/nasip, solsticij, dovoz, stroški) …"):
                                    st.session_state["kp_top5_3d_res"] = rerank_top_cadastral_parcels_3d(
                                        kp_res,
                                        bundle,
                                        top_n=5,
                                        weights=cur_pa_w,
                                        preset_key=str(st.session_state.get("pa_preset_key", "uravnotezena_izbira")),
                                        house_spec=HouseSpec(
                                            width_m=reqs_obj.house_width_m,
                                            length_m=reqs_obj.house_length_m,
                                            floors=reqs_obj.house_floors,
                                            setback_m=reqs_obj.min_setback_m,
                                        ),
                                        parcel_prices=p_prices_state,
                                        unit_assumptions=st.session_state.get("pa_unit_assumptions"),
                                        app_mode=cur_mode,
                                        building_typology=cur_typo,
                                        opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                                    )
                        with act_c2:
                            if st.button(
                                f"➕ Prenesi Top {len(top5_pool)} parcel v studio spodaj",
                                use_container_width=True,
                                key="kp_btn_send_top3",
                            ):
                                parcels_list.clear()
                                for r_add in top5_pool:
                                    pcfg = p_prices_state.get(str(r_add["parcel_id"])) or {}
                                    parcels_list.append(
                                        {
                                            "id": uuid.uuid4().hex[:8],
                                            "name": r_add["name"],
                                            "source": "gurs_kn",
                                            "polygon_d96": r_add["polygon_d96"],
                                            "asking_price_eur": pcfg.get("asking_price_eur") or r_add.get("asking_price_eur"),
                                            "price_per_m2_eur": pcfg.get("price_per_m2_eur"),
                                            "price_mode": pcfg.get("price_mode", "total"),
                                            "manual_road_distance_m": None,
                                            "manual_driveway_eur": None,
                                            "manual_utilities_eur": None,
                                        }
                                    )
                                st.session_state["pa_last_result"] = None
                                st.rerun()

                        top5_res = st.session_state.get("kp_top5_3d_res")
                        if top5_res is not None and top5_res.get("status") == "ok":
                            st.markdown("**Primerjava 2D ranga vs. 3D ranga (enaka hiša na vseh parcelah):**")
                            _df_2d3d_show = top5_res["summary_2d_vs_3d_df"].copy()
                            for _oc_col in ("Ocena 2D", "Ocena 3D", "Nezasenčenost [%]"):
                                if _oc_col in _df_2d3d_show.columns:
                                    _df_2d3d_show[_oc_col] = _df_2d3d_show[_oc_col].apply(
                                        lambda v: "—" if (v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "None", "nan")) else v
                                    )
                            st.dataframe(_df_2d3d_show, use_container_width=True, hide_index=True)
                            st.markdown("**Finančna primerjava dejanskih parcel (srednji scenarij):**")
                            st.dataframe(top5_res["financial_df"], use_container_width=True, hide_index=True)
                            if top5_res.get("cost_basis_sl"):
                                st.caption(f"ℹ️ {top5_res['cost_basis_sl']}")

                elif cur_mode == "compliant":
                    st.warning("V Načinu 1 nobena izmed naloženih parcel ni v kategoriji ZELENA — preverite stolpec Status OPN ali preklopite na Način 2 za raziskovalni pregled.")

                # Settlement Clustering when namen gradnje == "stanovanjsko_naselje" (also accessible via expander)
                is_settlement_purpose = reqs_obj.building_purpose == "stanovanjsko_naselje"
                with st.expander(
                    "🏘️ Združevanje sosednjih zazidljivih parcel v stanovanjsko naselje (Zasnova A / B / C)",
                    expanded=is_settlement_purpose,
                ):
                    st.warning(f"⚖️ {SETTLEMENT_CLUSTERING_LEGAL_NOTE_SL}")
                    cl_c1, cl_c2 = st.columns([1.0, 1.4])
                    with cl_c1:
                        min_cl_m2 = st.number_input(
                            "Min. površina razvojnega sklopa [m²]",
                            min_value=800.0,
                            max_value=50000.0,
                            value=2000.0,
                            step=250.0,
                            key="kp_cluster_min_m2",
                        )
                    with cl_c2:
                        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                        if st.button(
                            "🏘️ Poišči sosednje razvojne sklope in primerjaj Zasnovo A / B / C",
                            type="primary" if is_settlement_purpose else "secondary",
                            use_container_width=True,
                            key="kp_btn_cluster_settlement",
                        ):
                            with st.spinner("Združujem sosednje zazidljive parcele in ocenjujem Zasnovo A, B in C v 3D …"):
                                st.session_state["kp_cluster_res"] = cluster_adjacent_parcels_for_settlement(
                                    kp_res,
                                    bundle,
                                    app_mode=cur_mode,
                                    mcda_result=mcda_res,
                                    min_cluster_area_m2=float(min_cl_m2),
                                    run_abc_concepts=True,
                                )

                    cl_res = st.session_state.get("kp_cluster_res")
                    if cl_res is not None:
                        if cl_res["status"] == "ok" and cl_res["clusters"]:
                            st.success(f"✅ {cl_res['message_sl']}")
                            st.dataframe(cl_res["summary_df"], use_container_width=True, hide_index=True)
                            st.markdown("**Primerjava urbanističnih zasnov A, B in C na dejanskih sklopih parcel:**")
                            st.dataframe(cl_res["concepts_comparison_df"], use_container_width=True, hide_index=True)

                            cl_opts = [c["label_sl"] for c in cl_res["clusters"]]
                            sel_cl_lbl = st.selectbox(
                                "Prenesi razvojni sklop v 3D delovno okolje (Zavihek 4)",
                                options=cl_opts,
                                key="kp_cluster_sel_ws4",
                            )
                            if st.button("🚀 Odpri izbrani sklop v 3D zasnovah (Zavihek 4)", key="kp_btn_cluster_to_ws4"):
                                chosen_cl = cl_res["clusters"][cl_opts.index(sel_cl_lbl)]
                                if chosen_cl.get("site_info") is not None:
                                    st.session_state["selected_candidate_site"] = chosen_cl["site_info"]
                                if chosen_cl.get("gen_bundle") is not None and chosen_cl.get("eval_bundle") is not None:
                                    st.session_state["model_3d_result"] = {
                                        "gen": chosen_cl["gen_bundle"],
                                        "eval": chosen_cl["eval_bundle"],
                                    }
                                st.success(f"✅ Sklop **{chosen_cl['cluster_id']}** je naložen v 3D zasnove (Zavihek 4).")
                        else:
                            st.info(cl_res.get("message_sl", "Ni ustreznih sklopov parcel."))

                # --- INTERACTIVE CADASTRAL PARCEL MAP (9 toggleable layers + scrollable popups) ---
                with st.expander("🗺️ Interaktivna karta dejanskih parcel (ortofoto, meje, OPN, MCDA, omejitve, stavbe, Top 5)", expanded=True):
                    all_recs_m = kp_res.get("records") or []
                    sel_pid_cur = st.session_state.get("kp_map_selected_pid")
                    imap = build_interactive_cadastral_parcel_map(
                        bundle,
                        kp_res,
                        top5_3d_res=st.session_state.get("kp_top5_3d_res"),
                        mcda_result=mcda_res,
                        opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                        selected_parcel_id=sel_pid_cur,
                    )
                    map_ret = st_folium(
                        imap,
                        height=500,
                        use_container_width=True,
                        returned_objects=["last_clicked"],
                        key="kp_interactive_parcel_map",
                    )
                    clk_m = (map_ret or {}).get("last_clicked")
                    if isinstance(clk_m, dict) and clk_m.get("lat") is not None and clk_m.get("lng") is not None:
                        hit_clk = select_parcel_by_click(kp_gdf, float(clk_m["lat"]), float(clk_m["lng"]))
                        if hit_clk is not None:
                            st.session_state["kp_map_selected_pid"] = str(hit_clk["parcel_id"])
                            sel_pid_cur = str(hit_clk["parcel_id"])

                    if all_recs_m:
                        rec_opts = [f"{r['name']} · {r['legal_status_sl']} ({r['total_area_m2']:,.0f} m²)" for r in all_recs_m[:80]]
                        def_idx = 0
                        if sel_pid_cur:
                            for ii_r, rr in enumerate(all_recs_m[:80]):
                                if str(rr["parcel_id"]) == str(sel_pid_cur):
                                    def_idx = ii_r
                                    break
                        sel_rec_lbl = st.selectbox(
                            "Izbrana parcela na karti (kliknite parcelo ali izberite iz seznama)",
                            options=rec_opts,
                            index=def_idx,
                            key="kp_map_sel_parcel_box",
                        )
                        chosen_rec = all_recs_m[rec_opts.index(sel_rec_lbl)]
                        st.session_state["kp_map_selected_pid"] = str(chosen_rec["parcel_id"])

                        ba1, ba2 = st.columns(2)
                        with ba1:
                            if st.button("➕ Dodaj v primerjavo", type="primary", use_container_width=True, key="kp_map_btn_add_compare"):
                                pcfg_sel = (st.session_state.get("kp_parcel_prices") or {}).get(str(chosen_rec["parcel_id"])) or {}
                                parcels_list.append(
                                    {
                                        "id": uuid.uuid4().hex[:8],
                                        "name": chosen_rec["name"],
                                        "source": "gurs_kn",
                                        "polygon_d96": chosen_rec["polygon_d96"],
                                        "asking_price_eur": pcfg_sel.get("asking_price_eur") or chosen_rec.get("asking_price_eur"),
                                        "price_per_m2_eur": pcfg_sel.get("price_per_m2_eur"),
                                        "price_mode": pcfg_sel.get("price_mode", "total"),
                                        "manual_road_distance_m": None,
                                        "manual_driveway_eur": None,
                                        "manual_utilities_eur": None,
                                    }
                                )
                                st.session_state["pa_last_result"] = None
                                st.success(f"✅ Parcela **{chosen_rec['name']}** je dodana v primerjavo parcel spodaj.")
                                st.rerun()
                        with ba2:
                            if st.button("🏠 Prikaži možnosti pozidave", use_container_width=True, key="kp_map_btn_show_buildability"):
                                st.session_state["kp_show_buildability_pid"] = str(chosen_rec["parcel_id"])

                        if st.session_state.get("kp_show_buildability_pid") == str(chosen_rec["parcel_id"]):
                            bld_info = chosen_rec.get("buildability") or check_parcel_buildability(
                                chosen_rec["polygon_d96"],
                                bundle,
                                house_width_m=reqs_obj.house_width_m,
                                house_length_m=reqs_obj.house_length_m,
                                house_floors=reqs_obj.house_floors,
                                min_setback_m=reqs_obj.min_setback_m,
                                min_garden_m2=reqs_obj.min_garden_m2,
                                app_mode=cur_mode,
                                building_typology=cur_typo,
                                opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                                precomputed_isect=chosen_rec.get("intersection"),
                            )
                            st.markdown(f"#### 🏠 Možnosti pozidave — {chosen_rec['name']}")
                            bm1, bm2, bm3, bm4 = st.columns(4)
                            with bm1:
                                st.metric("Gradbeno polje (po odmiku)", f"{bld_info.get('buildable_envelope_area_m2', 0.0):,.0f} m²")
                            with bm2:
                                st.metric("Uporabljen odmik", f"{bld_info.get('effective_setback_m', reqs_obj.min_setback_m):.1f} m")
                            with bm3:
                                st.metric("Preostali vrt", f"{bld_info.get('remaining_garden_m2', 0.0):,.0f} m²")
                            with bm4:
                                ew_b = bld_info.get("total_earthworks_m3")
                                st.metric("Zemeljska dela (hiša)", f"{ew_b:,.0f} m³" if ew_b is not None else "—")
                            st.info(
                                f"**Status:** {bld_info.get('status_sl', '—')}  |  "
                                f"**Dovoz:** {bld_info.get('driveway_status_sl', '—')}  |  "
                                f"**Parkirišča ({bld_info.get('parking_spaces', 2)} PM):** "
                                f"{'✅ Da' if bld_info.get('parking_feasible') else '🚫 Ne'}"
                            )
                            for rej_s in bld_info.get("rejection_reasons_sl") or []:
                                st.error(f"🚫 {rej_s}")
                            for wrn_s in bld_info.get("warnings_sl") or []:
                                st.warning(f"⚠️ {wrn_s}")

                # --- FINAL TOP-5 COMPARISON TABLE (13 COLUMNS) & FULL EXPORTS (PDF / CSV / GeoJSON / CityJSON v2.0) ---
                with st.expander("🏆 Končna primerjalna tabela Top 5 dejanskih parcel in izvoz (PDF / CSV / GeoJSON / CityJSON v2.0)", expanded=True):
                    final_rep = build_final_top5_cadastral_report(
                        kp_res,
                        top5_3d_res=st.session_state.get("kp_top5_3d_res"),
                        max_items=5,
                    )
                    if final_rep.get("fewer_than_5_note_sl"):
                        st.info(final_rep["fewer_than_5_note_sl"])
                    if not final_rep["table_df"].empty:
                        st.dataframe(final_rep["table_df"], use_container_width=True, hide_index=True)
                        st.markdown("**Kratka utemeljitev izbranih parcel:**")
                        for j_item in final_rep.get("justifications") or []:
                            st.markdown(f"- **#{j_item['rank']}:** {j_item['text_sl']}")
                    else:
                        st.warning("Nobena parcela ne izpolnjuje vseh pogojev za uvrstitev na seznam primernih parcel.")

                    if final_rep.get("excluded_summary"):
                        with st.container(border=True):
                            st.markdown(f"**📋 Razlogi izključitve preostalih parcel ({len(final_rep['excluded_summary'])}):**")
                            for ex_it in final_rep["excluded_summary"][:15]:
                                st.markdown(f"- **{ex_it['parcel_label']}** `[{ex_it['legal_class']}]`: {ex_it['reason_sl']}")

                    # 4 Export Formats: PDF, CSV, GeoJSON, CityJSON v2.0
                    muni_slug_kp = get_elaborat_municipality_slug(bundle)
                    ex1, ex2, ex3, ex4 = st.columns(4)
                    with ex1:
                        pdf_top5 = render_cadastral_top5_pdf(
                            final_rep,
                            bundle,
                            cadastral_analysis=kp_res,
                            cluster_res=st.session_state.get("kp_cluster_res"),
                        )
                        st.download_button(
                            "📄 Poročilo Top 5 (.pdf)",
                            data=pdf_top5,
                            file_name=f"geonaselje_3d_parcele_top5_{muni_slug_kp}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            key="kp_dl_pdf",
                        )
                    with ex2:
                        csv_top5 = export_cadastral_results_csv(final_rep)
                        st.download_button(
                            "📊 Tabela Top 5 (.csv)",
                            data=csv_top5,
                            file_name=f"geonaselje_3d_parcele_top5_{muni_slug_kp}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="kp_dl_csv",
                        )
                    with ex3:
                        gj_kp = export_cadastral_results_geojson(
                            kp_res,
                            top5_3d_res=st.session_state.get("kp_top5_3d_res"),
                        )
                        st.download_button(
                            "🌍 Parcele + stavbe (.geojson)",
                            data=gj_kp,
                            file_name=f"geonaselje_3d_parcele_{muni_slug_kp}.geojson",
                            mime="application/geo+json",
                            use_container_width=True,
                            key="kp_dl_geojson",
                        )
                    with ex4:
                        cj_bytes, cj_val = export_cadastral_results_cityjson(
                            kp_res,
                            bundle,
                            top5_3d_res=st.session_state.get("kp_top5_3d_res"),
                        )
                        st.download_button(
                            "🧊 3D hiše CityJSON v2.0",
                            data=cj_bytes,
                            file_name=f"geonaselje_3d_parcele_{muni_slug_kp}.city.json",
                            mime="application/json",
                            use_container_width=True,
                            key="kp_dl_cityjson",
                        )

                    st.warning(f"⚖️ {CADASTRAL_DECISION_DISCLAIMER_SL}")

        # MODE B: Select concrete parcel(s) by K.O. + parcel number OR clicking on map
        else:
            b1, b2 = st.columns([1.0, 1.2])
            with b1:
                st.markdown("**Iskanje po K.O. in parcelni številki**")
                ko_q = st.text_input("Katastrska občina (ime ali šifra K.O.)", value="", key="kp_ko_query")
                pn_q = st.text_input("Parcelna številka (npr. 123/4)", value="", key="kp_pn_query")
                filt_gdf = filter_parcels_by_ko_and_number(kp_gdf, ko_query=ko_q, parcel_number_query=pn_q)
                if filt_gdf is not None and not filt_gdf.empty:
                    opts_b = [
                        f"Parc. {r['parcel_number']} · K.O. {r['ko_name']} ({r['area_m2']:,.0f} m²)"
                        for _, r in filt_gdf.head(60).iterrows()
                    ]
                    sel_b_lbl = st.selectbox("Najdene parcele", options=opts_b, key="kp_modeb_sel")
                    if st.button("➕ Dodaj izbrano parcelo v primerjavo", type="primary", use_container_width=True, key="kp_btn_add_ko_parcel"):
                        r_chosen = filt_gdf.iloc[opts_b.index(sel_b_lbl)]
                        parcels_list.append(
                            {
                                "id": uuid.uuid4().hex[:8],
                                "name": f"Parc. {r_chosen['parcel_number']} (K.O. {r_chosen['ko_name']})" if r_chosen["ko_name"] != "Ni podatka" else f"Parc. {r_chosen['parcel_number']}",
                                "source": "gurs_kn",
                                "polygon_d96": r_chosen.geometry,
                                "asking_price_eur": r_chosen.get("asking_price_eur"),
                                "price_per_m2_eur": None,
                                "price_mode": "total",
                                "manual_road_distance_m": None,
                                "manual_driveway_eur": None,
                                "manual_utilities_eur": None,
                            }
                        )
                        st.session_state["pa_last_result"] = None
                        st.rerun()
                else:
                    st.caption("Ni ujemajočih parcel za ta filter.")

            with b2:
                st.markdown("**Kliknite na parcelo na karti za dodajanje**")
                to_wgs_kp = _TfKp.from_crs("EPSG:3794", "EPSG:4326", always_xy=True).transform
                mg_kp = bundle["master_grid"]
                km = folium.Map(location=[float(mg_kp["center_lat"]), float(mg_kp["center_lon"])], zoom_start=16, tiles=None, control_scale=True)
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    attr="Esri World Imagery",
                    name="🛰️ Satelitska podlaga",
                    max_zoom=19,
                    show=True,
                ).add_to(km)
                folium.WmsTileLayer(
                    url=GURS_WMS_ENDPOINT,
                    layers=GURS_KN_LAYERS,
                    fmt="image/png",
                    transparent=True,
                    version="1.1.1",
                    attr="© GURS — Kataster nepremičnin",
                    name="📐 GURS Kataster nepremičnin",
                    overlay=True,
                    control=True,
                    show=True,
                ).add_to(km)
                kp_bounds: list[list[float]] = []
                for _, rk_row in kp_gdf.head(80).iterrows():
                    try:
                        gw = _kp_transform(to_wgs_kp, rk_row.geometry)
                        minx, miny, maxx, maxy = gw.bounds
                        kp_bounds.extend([[miny, minx], [maxy, maxx]])
                        folium.GeoJson(
                            {"type": "Feature", "geometry": _kp_mapping(gw), "properties": {"p": str(rk_row["parcel_number"])}},
                            tooltip=f"Parc. {rk_row['parcel_number']} ({rk_row['area_m2']:,.0f} m²)",
                            style_function=lambda _f: {"color": "#0EA5E9", "weight": 1.8, "fillColor": "#38BDF8", "fillOpacity": 0.14},
                        ).add_to(km)
                    except Exception:
                        continue
                if kp_bounds:
                    km.fit_bounds(kp_bounds, padding=(20, 20))
                folium.LayerControl(collapsed=True).add_to(km)
                click_out = st_folium(km, height=280, use_container_width=True, returned_objects=["last_clicked"], key="kp_modeb_click_map")
                lc_pt = (click_out or {}).get("last_clicked")
                if isinstance(lc_pt, dict) and lc_pt.get("lat") is not None and lc_pt.get("lng") is not None:
                    hit_p = select_parcel_by_click(kp_gdf, float(lc_pt["lat"]), float(lc_pt["lng"]))
                    if hit_p is not None:
                        st.caption(f"Izbrana s klikom: **Parc. {hit_p['parcel_number']}** (K.O. {hit_p['ko_name']}, {hit_p['area_m2']:,.0f} m²)")
                        if st.button("➕ Dodaj kliknjeno parcelo", type="primary", key="kp_btn_add_clicked"):
                            parcels_list.append(
                                {
                                    "id": uuid.uuid4().hex[:8],
                                    "name": f"Parc. {hit_p['parcel_number']} (K.O. {hit_p['ko_name']})" if hit_p["ko_name"] != "Ni podatka" else f"Parc. {hit_p['parcel_number']}",
                                    "source": "gurs_kn",
                                    "polygon_d96": hit_p["geometry"],
                                    "asking_price_eur": hit_p.get("asking_price_eur"),
                                    "price_per_m2_eur": None,
                                    "price_mode": "total",
                                    "manual_road_distance_m": None,
                                    "manual_driveway_eur": None,
                                    "manual_utilities_eur": None,
                                }
                            )
                            st.session_state["pa_last_result"] = None
                            st.rerun()


@st.fragment
def _render_parcel_comparison_studio(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any] | None,
) -> None:
    """Interactive 8-Criteria Parcel Comparison, 3-Scenario Financial Estimator & 2D-vs-3D House Re-Ranking Studio."""
    from pyproj import Transformer as _PyprojTransformer
    from shapely.geometry import mapping as _shp_mapping, shape as _shp_shape
    from shapely.ops import transform as _shp_transform

    cur_mode = str(st.session_state.get("app_mode", "compliant"))
    cur_typo = str(st.session_state.get("building_typology", "A"))
    cur_bid = st.session_state.get("bundle_id")

    _render_active_mode_badge(
        "Pravne prepovedi (RDEČA/SIVA v Načinu 1) so trde izključitve — visoka ocena ostalih kriterijev jih ne more preseči."
        if cur_mode == "compliant"
        else "Način 2: raziskovalna primerjava parcel neodvisno od veljavnega OPN."
    )

    # Reset parcel list automatically when switching municipality/bundle
    if st.session_state.get("pa_parcels_bundle_id") != cur_bid:
        st.session_state["pa_parcels_list"] = []
        st.session_state["pa_parcels_bundle_id"] = cur_bid
        st.session_state["pa_last_result"] = None

    # Auto-seed up to 3 parcels from MCDA candidates if list is empty and candidates exist
    parcels_list: list[dict[str, Any]] = st.session_state.setdefault("pa_parcels_list", [])
    mcda_cands = (mcda_res or {}).get("candidate_sites") or []
    if not parcels_list and mcda_cands:
        to_d96 = _PyprojTransformer.from_crs("EPSG:4326", "EPSG:3794", always_xy=True).transform
        for idx, c in enumerate(mcda_cands[:3]):
            poly_wgs = c.get("polygon_wgs84")
            if poly_wgs:
                try:
                    p_d96 = _shp_transform(to_d96, _shp_shape(poly_wgs))
                    if not p_d96.is_valid:
                        p_d96 = p_d96.buffer(0)
                    # Cap huge candidate patches to a realistic ~1000–2500 m² comparison plot around centroid if > 2 ha
                    if float(p_d96.area) > 20000.0:
                        cx, cy = float(p_d96.representative_point().x), float(p_d96.representative_point().y)
                        from shapely.geometry import box as _shp_box

                        sub = p_d96.intersection(_shp_box(cx - 22.0, cy - 18.0, cx + 22.0, cy + 18.0))
                        if not sub.is_empty and float(sub.area) >= 350.0:
                            p_d96 = sub
                    parcels_list.append(
                        {
                            "id": uuid.uuid4().hex[:8],
                            "name": f"Parcela {chr(65 + idx)} (MCDA #{c.get('rank', idx + 1)})",
                            "source": "mcda",
                            "polygon_d96": p_d96,
                            "asking_price_eur": None,
                            "price_per_m2_eur": None,
                            "price_mode": "total",
                            "manual_road_distance_m": None,
                            "manual_driveway_eur": None,
                            "manual_utilities_eur": None,
                        }
                    )
                except Exception:
                    continue

    # ------------------------------------------------------------------
    # STEP 1: Parcel Manager (Add from MCDA, Draw on Map, or Upload)
    # ------------------------------------------------------------------
    st.markdown(
        """
        <div class="gn-card">
          <h3 style="margin-bottom:0.25rem;">🏡 Primerjava parcel (8 kriterijev · stroški · 2D vs. 3D umestitev hiše)</h3>
          <p style="color:#475569;font-size:0.9rem;margin-bottom:0;">
            Primerjajte 2 ali več konkretnih parcel (Parcela A, B, C …) v <strong>D96/TM (EPSG:3794)</strong>:
            določite nakupne cene, prilagodite 8 uteži ali scenarij, na vsako parcelo 3D umestite <strong>enako želeno hišo</strong>
            in preverite, kako 3D relief, izkopi, osončenost in uporabni vrt spremenijo končno uvrstitev.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_cadastral_parcel_finder_panel(bundle, mcda_res, parcels_list, cur_mode, cur_typo)

    with st.expander(f"📍 1. Izbor in dodajanje parcel za primerjavo (trenutno: {len(parcels_list)})", expanded=(len(parcels_list) < 2)):
        src_tabs = st.tabs(
            [
                "✏️ Nariši parcelo na karti",
                "📁 Uvozi parcele (.geojson / .gpkg / .zip)",
                "🎯 Dodaj iz MCDA kandidatov",
            ]
        )

        # Tab A: Draw parcel polygon on interactive map
        with src_tabs[0]:
            mg = bundle["master_grid"]
            c_lat, c_lon = float(mg["center_lat"]), float(mg["center_lon"])
            if parcels_list:
                try:
                    to_wgs = _PyprojTransformer.from_crs("EPSG:3794", "EPSG:4326", always_xy=True).transform
                    pt0 = _shp_transform(to_wgs, parcels_list[-1]["polygon_d96"].centroid)
                    c_lat, c_lon = float(pt0.y), float(pt0.x)
                except Exception:
                    pass
            dm = folium.Map(location=[c_lat, c_lon], zoom_start=16, tiles=None, control_scale=True)
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri World Imagery",
                name="🛰️ Satelitska podlaga (Esri)",
                max_zoom=19,
                show=True,
            ).add_to(dm)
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
            ).add_to(dm)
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
                show=True,
            ).add_to(dm)

            # Show already added parcels on the draw map
            to_wgs_fn = _PyprojTransformer.from_crs("EPSG:3794", "EPSG:4326", always_xy=True).transform
            all_bounds: list[list[float]] = []
            for p_item in parcels_list:
                try:
                    g_w = _shp_transform(to_wgs_fn, p_item["polygon_d96"])
                    minx, miny, maxx, maxy = g_w.bounds
                    all_bounds.extend([[miny, minx], [maxy, maxx]])
                    folium.GeoJson(
                        {"type": "Feature", "geometry": _shp_mapping(g_w), "properties": {"name": p_item["name"]}},
                        name=p_item["name"],
                        tooltip=p_item["name"],
                        style_function=lambda _f: {
                            "color": "#0F766E",
                            "weight": 2.5,
                            "fillColor": "#14B8A6",
                            "fillOpacity": 0.22,
                        },
                    ).add_to(dm)
                except Exception:
                    continue
            if all_bounds:
                dm.fit_bounds(all_bounds, padding=(28, 28))

            Draw(
                export=False,
                draw_options={
                    "polygon": True,
                    "rectangle": True,
                    "circle": False,
                    "polyline": False,
                    "marker": False,
                    "circlemarker": False,
                },
                edit_options={"edit": False, "remove": False},
            ).add_to(dm)
            Fullscreen(position="topleft").add_to(dm)
            folium.LayerControl(collapsed=True).add_to(dm)

            draw_out = st_folium(
                dm,
                height=380,
                use_container_width=True,
                returned_objects=["last_active_drawing"],
                key=f"pa_draw_map_{st.session_state.get('pa_draw_map_nonce', 0)}",
            )
            last_feat = (draw_out or {}).get("last_active_drawing")
            dc1, dc2 = st.columns([2.2, 1.2])
            with dc1:
                new_draw_name = st.text_input(
                    "Ime nove narisane parcele",
                    value=_pa_next_parcel_letter(parcels_list),
                    key="pa_new_draw_name",
                )
            with dc2:
                st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
                if st.button("➕ Dodaj narisano parcelo", type="primary", use_container_width=True, key="pa_btn_add_drawn"):
                    if isinstance(last_feat, dict) and isinstance(last_feat.get("geometry"), dict):
                        try:
                            to_d96_fn = _PyprojTransformer.from_crs("EPSG:4326", "EPSG:3794", always_xy=True).transform
                            g_d96 = _shp_transform(to_d96_fn, _shp_shape(last_feat["geometry"]))
                            if not g_d96.is_valid:
                                g_d96 = g_d96.buffer(0)
                            if not g_d96.is_empty and float(g_d96.area) >= 80.0:
                                parcels_list.append(
                                    {
                                        "id": uuid.uuid4().hex[:8],
                                        "name": new_draw_name.strip() or _pa_next_parcel_letter(parcels_list),
                                        "source": "draw",
                                        "polygon_d96": g_d96,
                                        "asking_price_eur": None,
                                        "price_per_m2_eur": None,
                                        "price_mode": "total",
                                        "manual_road_distance_m": None,
                                        "manual_driveway_eur": None,
                                        "manual_utilities_eur": None,
                                    }
                                )
                                st.session_state["pa_draw_map_nonce"] = int(st.session_state.get("pa_draw_map_nonce", 0)) + 1
                                st.session_state["pa_last_result"] = None
                                st.rerun()
                            else:
                                st.warning("Narisana parcela je premajhna (< 80 m²).")
                        except Exception as exc:
                            st.warning(f"Napaka pri branju poligona: {exc}")
                    else:
                        st.info("Najprej na karti z orodjem za poligon ali pravokotnik narišite mejo parcele.")

        # Tab B: Upload GeoJSON / GPKG / ZIP parcels
        with src_tabs[1]:
            up_pa = st.file_uploader(
                "Naložite več parcel v eni datoteki (.geojson, .gpkg, .zip)",
                type=["geojson", "json", "gpkg", "zip"],
                key="pa_parcel_uploader",
            )
            if up_pa is not None and st.button("📥 Uvozi parcele v primerjavo", type="primary", key="pa_btn_import_up"):
                gdf_up = _load_vector_from_source(up_pa.getvalue(), up_pa.name)
                if gdf_up is not None and not gdf_up.empty:
                    poly_gdf = gdf_up[gdf_up.geometry.notnull() & gdf_up.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
                    id_cols = [c for c in poly_gdf.columns if str(c).lower() in ("parc_st", "parcela", "st_parcele", "oznaka", "ime", "name", "id")]
                    added_n = 0
                    for idx_r, row in poly_gdf.head(12).iterrows():
                        geom = row.geometry.buffer(0) if not row.geometry.is_valid else row.geometry
                        if geom.is_empty or float(geom.area) < 80.0:
                            continue
                        lbl = _pa_next_parcel_letter(parcels_list)
                        if id_cols and row.get(id_cols[0]) is not None and str(row.get(id_cols[0])).strip():
                            lbl = f"Parcela {row.get(id_cols[0])}"
                        parcels_list.append(
                            {
                                "id": uuid.uuid4().hex[:8],
                                "name": lbl,
                                "source": "upload",
                                "polygon_d96": geom,
                                "asking_price_eur": None,
                                "price_per_m2_eur": None,
                                "price_mode": "total",
                                "manual_road_distance_m": None,
                                "manual_driveway_eur": None,
                                "manual_utilities_eur": None,
                            }
                        )
                        added_n += 1
                    if added_n > 0:
                        st.session_state["pa_last_result"] = None
                        st.success(f"Uvoženih {added_n} parcel.")
                        st.rerun()
                    else:
                        st.warning("V datoteki ni veljavnih poligonskih parcel (≥ 80 m²).")
                else:
                    st.warning("Datoteke ni bilo mogoče prebrati.")

        # Tab C: Add from MCDA candidates
        with src_tabs[2]:
            if not mcda_cands:
                st.info("Za to območje/način trenutno ni MCDA kandidatov — parcele lahko narišete ali uvozite v sosednjih zavihkih.")
            else:
                cand_opts = [
                    f"#{c.get('rank', i + 1)} — {c.get('area_ha', 0):.2f} ha (ocena {c.get('mean_score', 0):.1f}/100)"
                    for i, c in enumerate(mcda_cands)
                ]
                mc1, mc2 = st.columns([2.2, 1.2])
                with mc1:
                    sel_c = st.selectbox("Izberi MCDA kandidata", options=cand_opts, key="pa_mcda_cand_sel")
                with mc2:
                    st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
                    if st.button("➕ Dodaj kandidata", use_container_width=True, key="pa_btn_add_mcda"):
                        ci = cand_opts.index(sel_c)
                        c_obj = mcda_cands[ci]
                        if c_obj.get("polygon_wgs84"):
                            to_d96_fn = _PyprojTransformer.from_crs("EPSG:4326", "EPSG:3794", always_xy=True).transform
                            p_d96 = _shp_transform(to_d96_fn, _shp_shape(c_obj["polygon_wgs84"]))
                            if not p_d96.is_valid:
                                p_d96 = p_d96.buffer(0)
                            if float(p_d96.area) > 20000.0:
                                from shapely.geometry import box as _shp_box

                                cx, cy = float(p_d96.representative_point().x), float(p_d96.representative_point().y)
                                sub = p_d96.intersection(_shp_box(cx - 22.0, cy - 18.0, cx + 22.0, cy + 18.0))
                                if not sub.is_empty and float(sub.area) >= 350.0:
                                    p_d96 = sub
                            parcels_list.append(
                                {
                                    "id": uuid.uuid4().hex[:8],
                                    "name": f"{_pa_next_parcel_letter(parcels_list)} (MCDA #{c_obj.get('rank', ci + 1)})",
                                    "source": "mcda",
                                    "polygon_d96": p_d96,
                                    "asking_price_eur": None,
                                    "price_per_m2_eur": None,
                                    "price_mode": "total",
                                    "manual_road_distance_m": None,
                                    "manual_driveway_eur": None,
                                    "manual_utilities_eur": None,
                                }
                            )
                            st.session_state["pa_last_result"] = None
                            st.rerun()

    if len(parcels_list) < 2:
        st.info(
            f"Trenutno imate v primerjavi **{len(parcels_list)}** parcel. Za smiselno primerjavo dodajte vsaj **2 parceli** "
            "(narišite jih na karti zgoraj, uvozite GeoJSON/GPKG/ZIP ali jih dodajte iz MCDA kandidatov)."
        )
        if not parcels_list:
            return

    # ------------------------------------------------------------------
    # STEP 2: Per-Parcel Asking Prices & Optional Manual Overrides
    # ------------------------------------------------------------------
    st.markdown("#### 💶 2. Nakupne cene in neobvezni ročni vnosi po parcelah")
    st.caption(
        "Vnesite skupno ceno [€] ali ceno na m² [€/m²] (samodejno sinhronizirano). "
        "Prazno / 0 pomeni **Neznano** — aplikacija nikoli ne izmišlja skritih tržnih cen."
    )
    remove_ids: list[str] = []
    cols_per_row = min(3, max(1, len(parcels_list)))
    for row_start in range(0, len(parcels_list), cols_per_row):
        row_items = parcels_list[row_start : row_start + cols_per_row]
        pcols = st.columns(len(row_items))
        for col_ui, p_item in zip(pcols, row_items):
            pid = p_item["id"]
            area_m2 = round(float(p_item["polygon_d96"].area), 1)
            with col_ui:
                with st.container(border=True):
                    h1, h2 = st.columns([3.5, 1.0])
                    with h1:
                        p_item["name"] = st.text_input(
                            "Naziv parcele",
                            value=str(p_item["name"]),
                            key=f"pa_name_{pid}",
                            label_visibility="collapsed",
                        )
                    with h2:
                        if st.button("🗑️", key=f"pa_del_{pid}", help="Odstrani parcelo"):
                            remove_ids.append(pid)
                    st.caption(f"Površina: **{area_m2:,.0f} m²** ({area_m2 / 10000.0:.3f} ha)")

                    pmode_opts = ["total", "per_m2"]
                    cur_pm = p_item.get("price_mode", "total")
                    sel_pm = st.pills(
                        "Vnos cene",
                        options=pmode_opts,
                        default=cur_pm if cur_pm in pmode_opts else "total",
                        format_func=lambda m: "Skupna cena [€]" if m == "total" else "Cena na m² [€/m²]",
                        key=f"pa_pmode_{pid}",
                    ) or cur_pm
                    p_item["price_mode"] = sel_pm

                    if sel_pm == "total":
                        cur_tot = float(p_item.get("asking_price_eur") or 0.0)
                        val_tot = st.number_input(
                            "Nakupna cena [€] (0 = Neznano)",
                            min_value=0.0,
                            max_value=5000000.0,
                            value=cur_tot,
                            step=5000.0,
                            key=f"pa_ptot_{pid}",
                        )
                        p_item["asking_price_eur"] = val_tot if val_tot > 0 else None
                        p_item["price_per_m2_eur"] = round(val_tot / area_m2, 2) if (val_tot > 0 and area_m2 > 0) else None
                        if p_item["price_per_m2_eur"] is not None:
                            st.caption(f"≈ **{p_item['price_per_m2_eur']:.1f} €/m²**")
                    else:
                        cur_m2 = float(p_item.get("price_per_m2_eur") or 0.0)
                        val_m2 = st.number_input(
                            "Cena [€/m²] (0 = Neznano)",
                            min_value=0.0,
                            max_value=5000.0,
                            value=cur_m2,
                            step=10.0,
                            key=f"pa_pm2_{pid}",
                        )
                        p_item["price_per_m2_eur"] = val_m2 if val_m2 > 0 else None
                        p_item["asking_price_eur"] = round(val_m2 * area_m2, 2) if val_m2 > 0 else None
                        if p_item["asking_price_eur"] is not None:
                            st.caption(f"Skupaj ≈ **{fmt_eur(p_item['asking_price_eur'])}**")

                    with st.expander("⚙️ Manjkajoči podatki (dovoz / komunala)", expanded=False):
                        m_road = st.number_input(
                            "Ročna razdalja do ceste [m] (0 = samodejno OSM / Neznano)",
                            min_value=0.0,
                            max_value=2000.0,
                            value=float(p_item.get("manual_road_distance_m") or 0.0),
                            step=10.0,
                            key=f"pa_mroad_{pid}",
                        )
                        p_item["manual_road_distance_m"] = m_road if m_road > 0 else None
                        m_drv = st.number_input(
                            "Ročni strošek dovoza [€] (0 = samodejno / Neznano)",
                            min_value=0.0,
                            max_value=500000.0,
                            value=float(p_item.get("manual_driveway_eur") or 0.0),
                            step=1000.0,
                            key=f"pa_mdrv_{pid}",
                        )
                        p_item["manual_driveway_eur"] = m_drv if m_drv > 0 else None
                        m_utl = st.number_input(
                            "Ročni strošek komunalnih priključkov [€] (0 = Neznano brez GJI)",
                            min_value=0.0,
                            max_value=500000.0,
                            value=float(p_item.get("manual_utilities_eur") or 0.0),
                            step=1000.0,
                            key=f"pa_mutl_{pid}",
                        )
                        p_item["manual_utilities_eur"] = m_utl if m_utl > 0 else None

    if remove_ids:
        st.session_state["pa_parcels_list"] = [p for p in parcels_list if p["id"] not in remove_ids]
        st.session_state["pa_last_result"] = None
        st.rerun()

    # ------------------------------------------------------------------
    # STEP 3: 8-Criteria Weights, 6 Preset Scenarios, Unit Costs & House Spec
    # ------------------------------------------------------------------
    st.markdown("#### ⚖️ 3. Uteži (8 kriterijev), prednastavljeni scenariji in enaka želena hiša za 3D")

    preset_keys = list(PARCEL_PRESET_SCENARIOS.keys())
    cur_preset = str(st.session_state.get("pa_preset_key", "uravnotezena_izbira"))
    if cur_preset not in preset_keys:
        cur_preset = "uravnotezena_izbira"

    chosen_preset = st.pills(
        "Izberite prednastavljeni scenarij uporabnika (6 scenarijev)",
        options=preset_keys,
        default=cur_preset,
        format_func=lambda k: PARCEL_PRESET_SCENARIOS[k]["short_sl"],
        key="pa_preset_pills",
    ) or cur_preset

    if chosen_preset != cur_preset:
        st.session_state["pa_preset_key"] = chosen_preset
        for pk, pv in PARCEL_PRESET_SCENARIOS[chosen_preset]["weights"].items():
            st.session_state[f"pa_w_{pk}"] = int(round(pv))
        st.session_state["pa_last_result"] = None
        st.rerun()

    st.caption(f"Aktivni scenarij: **{PARCEL_PRESET_SCENARIOS[chosen_preset]['label_sl']}** — {PARCEL_PRESET_SCENARIOS[chosen_preset]['desc_sl']}")

    w_raw: dict[str, float] = {}
    with st.expander("🎚️ Prilagodi uteži vseh 8 kriterijev (samodejna normalizacija na 100 %)", expanded=False):
        wc1, wc2 = st.columns(2)
        for i_k, pk in enumerate(PARCEL_CRITERIA_KEYS):
            meta = PARCEL_CRITERIA_META[pk]
            target_col = wc1 if i_k < 4 else wc2
            with target_col:
                w_raw[pk] = float(
                    st.slider(
                        f"{meta['label_sl']} [%]",
                        min_value=0,
                        max_value=50,
                        value=int(st.session_state.get(f"pa_w_{pk}", int(round(DEFAULT_PARCEL_WEIGHTS[pk])))),
                        step=1,
                        help=meta["desc_sl"],
                        key=f"pa_w_{pk}",
                    )
                )
    if not w_raw:
        w_raw = {pk: float(st.session_state.get(f"pa_w_{pk}", DEFAULT_PARCEL_WEIGHTS[pk])) for pk in PARCEL_CRITERIA_KEYS}

    w_norm_pct = normalize_parcel_weights_pct(w_raw)
    st.caption(
        "Normalizirane uteži (vsota = 100 %): "
        + " · ".join(f"{PARCEL_CRITERIA_META[k]['short_sl']} **{w_norm_pct[k]:.1f} %**" for k in PARCEL_CRITERIA_KEYS)
    )

    c_house, c_costs = st.columns([1.35, 1.0])
    with c_house:
        with st.expander("🏠 Parametri enake želene hiše za 3D umestitev na vse parcele", expanded=True):
            hc1, hc2, hc3, hc4 = st.columns(4)
            with hc1:
                h_w = st.number_input("Širina [m]", min_value=6.0, max_value=24.0, value=12.0, step=0.5, key="pa_house_w")
            with hc2:
                h_l = st.number_input("Dolžina [m]", min_value=6.0, max_value=24.0, value=10.0, step=0.5, key="pa_house_l")
            with hc3:
                h_fl = st.selectbox("Etaže", options=[1, 2, 3], index=1, key="pa_house_fl")
            with hc4:
                h_sb = st.number_input("Odmik od mej [m]", min_value=1.5, max_value=10.0, value=4.0, step=0.5, key="pa_house_sb")
            hc5, hc6, hc7 = st.columns(3)
            with hc5:
                h_roof = st.selectbox(
                    "Oblika strehe",
                    options=["gable", "hip", "shed", "flat_parapet"],
                    format_func=lambda r: {"gable": "Dvokapnica", "hip": "Štirikapnica", "shed": "Enokapnica", "flat_parapet": "Ravna streha"}[r],
                    key="pa_house_roof",
                )
            with hc6:
                h_pad = st.selectbox(
                    "Izravnava terena",
                    options=["balanced", "cut_only", "fill_min"],
                    format_func=lambda p: {"balanced": "Uravnotežen izkop/nasip", "cut_only": "Samo izkop", "fill_min": "Min. nasip"}[p],
                    key="pa_house_pad",
                )
            with hc7:
                h_seas = st.selectbox(
                    "Osončenost (letni čas)",
                    options=["winter", "equinox", "summer"],
                    format_func=lambda s: {"winter": "Zima (21. dec.)", "equinox": "Enakonočje", "summer": "Poletje (21. jun.)"}[s],
                    key="pa_house_seas",
                )
            house_spec = HouseSpec(
                width_m=float(h_w),
                length_m=float(h_l),
                floors=int(h_fl),
                height_m=round(float(h_fl) * 3.0 + (1.5 if h_roof != "flat_parapet" else 0.5), 1),
                roof_form=str(h_roof),
                setback_m=float(h_sb),
                pad_strategy=str(h_pad),
                season=str(h_seas),
            )

    with c_costs:
        with st.expander("🧾 Uporabniške predpostavke enotnih cen (ne uradne tržne cene!)", expanded=False):
            st.caption("Privzete vrednosti so zgolj nastavljiva izhodišča — prilagodite jih svojim ponudbam.")
            ua = dict(st.session_state.get("pa_unit_assumptions") or DEFAULT_UNIT_COST_ASSUMPTIONS)
            ua["excavation_eur_m3"] = st.number_input("Izkop zemljine [€/m³]", min_value=5.0, max_value=120.0, value=float(ua["excavation_eur_m3"]), step=1.0, key="pa_u_exc")
            ua["fill_eur_m3"] = st.number_input("Nasip in utrjevanje [€/m³]", min_value=5.0, max_value=120.0, value=float(ua["fill_eur_m3"]), step=1.0, key="pa_u_fill")
            ua["soil_haulage_eur_m3"] = st.number_input("Odvoz/dovoz zemljine [€/m³]", min_value=2.0, max_value=80.0, value=float(ua["soil_haulage_eur_m3"]), step=1.0, key="pa_u_haul")
            ua["retaining_wall_eur_m2"] = st.number_input("Podporni zid [€/m²]", min_value=80.0, max_value=800.0, value=float(ua["retaining_wall_eur_m2"]), step=10.0, key="pa_u_wall")
            ua["driveway_eur_m"] = st.number_input("Ureditev dovoza [€/m]", min_value=30.0, max_value=600.0, value=float(ua["driveway_eur_m"]), step=10.0, key="pa_u_drv")
            ua["scenario_spread_pct"] = st.slider("Razpon scenarijev (± %)", min_value=5, max_value=35, value=int(round(float(ua["scenario_spread_pct"]))), step=1, key="pa_u_spread")
            st.session_state["pa_unit_assumptions"] = ua

    # Signature-based in-memory caching: switching weights, presets, prices, or house specs recalculates
    # immediately on cached spatial_bundle (zero DEM/OSM/OPN re-downloads); sorting/export reuses result instantly.
    import json as _pa_json

    pa_sig_obj = {
        "bid": cur_bid,
        "mode": cur_mode,
        "typo": cur_typo,
        "preset": chosen_preset,
        "weights": {k: round(float(w_raw[k]), 3) for k in PARCEL_CRITERIA_KEYS},
        "house": house_spec.to_dict(),
        "units": st.session_state["pa_unit_assumptions"],
        "parcels": [
            {
                "id": p["id"],
                "name": p["name"],
                "ap": p.get("asking_price_eur"),
                "pm2": p.get("price_per_m2_eur"),
                "pm": p.get("price_mode"),
                "mr": p.get("manual_road_distance_m"),
                "md": p.get("manual_driveway_eur"),
                "mu": p.get("manual_utilities_eur"),
            }
            for p in parcels_list
        ],
    }
    pa_sig = _pa_json.dumps(pa_sig_obj, sort_keys=True, default=str)

    run_pa = st.button("🚀 Izvedi 2D + 3D primerjavo parcel in finančno oceno", type="primary", use_container_width=True, key="pa_btn_run")
    if run_pa or st.session_state.get("pa_last_result") is None or st.session_state.get("pa_last_sig") != pa_sig:
        with st.spinner("Izvajam 2D ocenjevanje, 3D optimizacijo lege enake hiše na DMR in finančne scenarije …"):
            pa_res = compare_parcels_2d_vs_3d(
                parcels_list,
                bundle,
                weights=w_raw,
                preset_key=chosen_preset,
                house_spec=house_spec,
                unit_assumptions=st.session_state["pa_unit_assumptions"],
                app_mode=cur_mode,
                building_typology=cur_typo,
                opn_gdf=st.session_state.get("opn_uploaded_gdf"),
            )
            st.session_state["pa_last_result"] = pa_res
            st.session_state["pa_last_sig"] = pa_sig

    pa_res = st.session_state.get("pa_last_result")
    if not pa_res or not pa_res.get("parcels_ordered_3d"):
        return

    ordered_3d = pa_res["parcels_ordered_3d"]
    rec = pa_res["recommendation"]

    # Data reliability badge strip (worst/overall across compared parcels)
    confs = [r["data_confidence"] for r in ordered_3d]
    min_conf = min(confs, key=lambda c: c["score_pct"])
    st.markdown(
        f"<div style='padding:0.55rem 0.9rem;border-radius:10px;background:#F8FAFC;border:1px solid #CBD5E1;margin:0.4rem 0 0.7rem 0;"
        f"display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'>"
        f"<div><b>📊 Zanesljivost vhodnih podatkov:</b> "
        f"<span style='padding:2px 10px;border-radius:999px;background:{min_conf['color']}20;color:{min_conf['color']};"
        f"border:1px solid {min_conf['color']}55;font-weight:700;font-size:0.84rem;'>{min_conf['badge_sl']} ({min_conf['score_pct']:.0f} %)</span></div>"
        f"<div style='font-size:0.8rem;color:#64748B;'>Manjkajoči sloji: {', '.join(min_conf['missing_items_sl'][:4]) or 'Brez'}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # RESULT 1: Interactive Sortable & Highlighted Comparison Table (14 Indicators)
    # ------------------------------------------------------------------
    st.markdown("### 📋 Primerjalna tabela parcel (vseh 14 kazalnikov)")
    raw_df: pd.DataFrame = pa_res["comparison_df"].copy()
    sort_options = {
        "Končna uvrstitev (3D)": ("_rank_num", True),
        "Ocena po 3D-modeliranju (najvišja najprej)": ("Ocena po 3D-modeliranju", False),
        "Ocena 2D-analize (najvišja najprej)": ("Ocena 2D-analize", False),
        "Skupni ocenjeni stroški (najnižji najprej)": ("Skupni ocenjeni stroški [€]", True),
        "Nakupna cena (najnižja najprej)": ("Nakupna cena [€]", True),
        "Stroški priprave zemljišča (najnižji najprej)": ("Stroški priprave zemljišča [€]", True),
        "Povprečni naklon (najmanjši najprej)": ("Povprečni naklon [°]", True),
        "Zimsko sonce 21. 12. (največ najprej)": ("Zimsko sonce (21. 12.) [h]", False),
        "Osončenost (največja najprej)": ("_solar_num", False),
        "Uporabna površina (največja najprej)": ("Uporabna površina [m²]", False),
        "Količina izkopa in nasipa (najmanjša najprej)": ("_ew_num", True),
    }
    sel_sort = st.selectbox("Razvrsti tabelo po kriteriju", options=list(sort_options.keys()), key="pa_sort_col")
    sort_col, sort_asc = sort_options[sel_sort]
    raw_sorted = raw_df.sort_values(by=sort_col, ascending=sort_asc, na_position="last").reset_index(drop=True)

    visible_cols = [c for c in raw_sorted.columns if not c.startswith("_")]
    disp_df = raw_sorted[visible_cols].copy()
    for eur_c in ("Nakupna cena [€]", "Stroški priprave zemljišča [€]", "Skupni ocenjeni stroški [€]"):
        disp_df[eur_c] = disp_df[eur_c].apply(lambda v: fmt_eur(None if pd.isna(v) else float(v)))
    for num_c, fmt_s in (
        ("Površina parcele [m²]", "{:,.0f}"),
        ("Uporabna površina [m²]", "{:,.0f}"),
        ("Povprečni naklon [°]", "{:.1f}°"),
        ("Zimsko sonce (21. 12.) [h]", "{:.1f} h"),
        ("Poletno sonce (21. 6.) [h]", "{:.1f} h"),
        ("Ocena 2D-analize", "{:.1f}"),
        ("Ocena po 3D-modeliranju", "{:.1f}"),
    ):
        if num_c in disp_df.columns:
            disp_df[num_c] = disp_df[num_c].apply(lambda v: "Neznano" if pd.isna(v) else fmt_s.format(float(v)))

    st.dataframe(_pa_style_comparison_table(disp_df, raw_sorted), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # RESULT 2: 3-Scenario Financial Breakdown (Optimistični / Srednji / Pesimistični)
    # ------------------------------------------------------------------
    st.markdown("### 💶 Predhodna finančna primerjava parcel (3 scenariji)")
    fin_rows: list[dict[str, Any]] = []
    for r in ordered_3d:
        c3 = r["cost_3d"]
        for sc_key in ("optimistic", "base", "pessimistic"):
            sc = c3[sc_key]
            fin_rows.append(
                {
                    "Parcela": r["name"],
                    "Scenarij": sc["label_sl"],
                    "Nakupna cena": fmt_eur(sc["purchase_price_eur"]),
                    "Izkop in nasip": fmt_eur(sc["earthworks_cut_fill_eur"]),
                    "Odvoz/dovoz zemljine": fmt_eur(sc["soil_balance_haulage_eur"]),
                    "Podporne konstrukcije": fmt_eur(sc["retaining_wall_eur"]),
                    "Ureditev dovoza": fmt_eur(sc["driveway_eur"]),
                    "Komunalni priključki": fmt_eur(sc["utilities_eur"]),
                    "Priprava skupaj": fmt_eur(sc["prep_cost_eur"]),
                    "Skupni ocenjeni stroški": fmt_eur(sc["total_cost_eur"]),
                    "Cena / m² uporabne": (f"{sc['cost_per_usable_m2_eur']:,.0f} €/m²".replace(",", ".") if sc["cost_per_usable_m2_eur"] is not None else "Neznano"),
                }
            )
    st.dataframe(pd.DataFrame(fin_rows), use_container_width=True, hide_index=True)

    if pa_res.get("cost_differences"):
        cd_cols = st.columns(min(3, len(pa_res["cost_differences"])))
        for col_cd, cd in zip(cd_cols, pa_res["cost_differences"][:3]):
            with col_cd:
                st.metric(cd["primerjava"], fmt_eur(abs(cd["razlika_eur"])), delta=cd["opis_sl"])

    # Pragmatic "Točka preloma" (Cost Break-Even) Calculator when >= 2 parcels are compared
    if len(ordered_3d) >= 2:
        with st.expander("⚖️ Točka preloma (Break-Even) — Kdaj dražja ravna parcela postane skupno cenejša?", expanded=True):
            be_param = st.pills(
                "Parameter občutljivosti stroškov",
                options=["excavation", "retaining_wall"],
                default="excavation",
                format_func=lambda k: "🚧 Cena izkopa / zemeljskih del [€/m³]" if k == "excavation" else "🧱 Cena podpornega zidu [€/m²]",
                key="pa_breakeven_param_pills",
            ) or "excavation"
            be_res = compute_parcel_breakeven(
                pa_res,
                parameter=be_param,
                unit_assumptions=st.session_state.get("pa_unit_assumptions"),
            )
            if be_res.get("status") == "ok":
                if be_res.get("crossings"):
                    st.success(f"📌 **Točka preloma:** {be_res['summary_sl']}")
                else:
                    st.info(f"ℹ️ {be_res['summary_sl']}")
                st.plotly_chart(build_breakeven_figure(be_res), use_container_width=True)
            else:
                st.info(f"ℹ️ {be_res.get('summary_sl')}")

    # ------------------------------------------------------------------
    # RESULT 3: True 2D-vs-3D Re-Ranking + Placement Map + Criteria Chart
    # ------------------------------------------------------------------
    st.markdown("### 🔄 Primerjava uvrstitev: 2D analiza vs. 3D umestitev enake hiše")
    if pa_res.get("rank_flipped") and pa_res.get("winner"):
        w = pa_res["winner"]
        st.success(
            f"📌 **3D modeliranje je spremenilo zmagovalno parcelo!** "
            f"**{w['name']}** se je povzpela z **#{w['rank_2d']} mesta (2D)** na **#1 mesto (3D)**."
        )

    st.dataframe(pa_res["rank_changes_df"], use_container_width=True, hide_index=True)

    viz_c1, viz_c2 = st.columns([1.15, 1.0])
    with viz_c1:
        st.plotly_chart(build_parcel_criteria_impact_figure(pa_res), use_container_width=True)
    with viz_c2:
        # Overview Folium map of parcels + placed identical 3D house footprints + DEM least-cost driveways
        to_wgs_map = _PyprojTransformer.from_crs("EPSG:3794", "EPSG:4326", always_xy=True).transform
        res_bounds: list[list[float]] = []
        pm = folium.Map(location=[float(bundle["master_grid"]["center_lat"]), float(bundle["master_grid"]["center_lon"])], zoom_start=16, tiles=None, control_scale=True)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="🛰️ Satelitska podlaga (Esri)",
            max_zoom=19,
            show=True,
        ).add_to(pm)
        folium.WmsTileLayer(
            url=GURS_WMS_ENDPOINT,
            layers=GURS_KN_LAYERS,
            fmt="image/png",
            transparent=True,
            version="1.1.1",
            attr="© GURS — Kataster nepremičnin",
            name="📐 GURS Kataster nepremičnin",
            overlay=True,
            control=True,
            show=True,
        ).add_to(pm)
        for r in ordered_3d:
            g_w = _shp_transform(to_wgs_map, r["polygon_d96"])
            minx, miny, maxx, maxy = g_w.bounds
            res_bounds.extend([[miny, minx], [maxy, maxx]])
            p_col = "#16A34A" if r["rank_3d"] == 1 else ("#0EA5E9" if r["eligible_3d"] else "#DC2626")
            folium.GeoJson(
                {"type": "Feature", "geometry": _shp_mapping(g_w), "properties": {"name": r["name"]}},
                name=f"Parcela: {r['name']}",
                tooltip=f"{r['name']} · 3D rang: #{r['rank_3d']}" if r["rank_3d"] else f"{r['name']} · Ni mogoče umestiti",
                style_function=lambda _f, c=p_col: {"color": c, "weight": 3, "fillColor": c, "fillOpacity": 0.18},
            ).add_to(pm)
            if r["placement_3d"]["fits"] and r["placement_3d"]["house_poly_wgs84"] is not None:
                folium.GeoJson(
                    {"type": "Feature", "geometry": r["placement_3d"]["house_poly_wgs84"], "properties": {"name": r["name"]}},
                    name=f"Hiša 3D ({r['name']})",
                    tooltip=(
                        f"Hiša na {r['name']} · Orientacija {r['placement_3d']['orientation_deg']:.0f}° · "
                        f"Izkop/nasip {r['placement_3d']['total_earthworks_m3']:.0f} m³ · "
                        f"Sonce {r['placement_3d']['actual_solar_hours']:.1f} h/dan"
                    ),
                    style_function=lambda _f: {"color": "#0F172A", "weight": 2.5, "fillColor": "#F59E0B", "fillOpacity": 0.72},
                ).add_to(pm)
            drv_r = r.get("driveway_route") or {}
            if drv_r.get("status") == "ok" and drv_r.get("route_coords_wgs84"):
                d_col = "#DC2626" if drv_r.get("slope_warning_level") == "critical" else (
                    "#D97706" if drv_r.get("slope_warning_level") == "warning" else "#0F766E"
                )
                folium.PolyLine(
                    locations=drv_r["route_coords_wgs84"],
                    color=d_col,
                    weight=3.2,
                    dash_array="6, 6",
                    tooltip=(
                        f"Dovoz ({r['name']}): {drv_r['route_length_m']:.0f} m · "
                        f"povpr. {drv_r['avg_slope_pct']:.1f} % · maks. {drv_r['max_slope_pct']:.1f} %"
                    ),
                ).add_to(pm)
        if res_bounds:
            pm.fit_bounds(res_bounds, padding=(28, 28))
        Fullscreen(position="topleft").add_to(pm)
        folium.LayerControl(collapsed=True).add_to(pm)
        st_folium(pm, height=380, use_container_width=True, returned_objects=[], key="pa_result_map")

    with st.expander("📐 Metodologija izračuna 2D in 3D ocen", expanded=False):
        st.markdown(pa_res["methodology_sl"])

    # ------------------------------------------------------------------
    # RESULT 3b: 3D Viewshed/Privacy Line-of-Sight & Winter vs. Summer Solstice
    # ------------------------------------------------------------------
    fitted_parcels = [r for r in ordered_3d if r["placement_3d"].get("fits")]
    if fitted_parcels:
        st.markdown("### 👁️ 3D razgled, zasebnost in solsticijska osončenost (21. 12. vs. 21. 6.)")
        f_names = [r["name"] for r in fitted_parcels]
        sel_vp_name = st.selectbox(
            "Izberite parcelo za podroben 3D razgled in solsticijsko analizo",
            options=f_names,
            key="pa_viewshed_parcel_sel",
        )
        sel_r = next((r for r in fitted_parcels if r["name"] == sel_vp_name), fitted_parcels[0])
        vw = sel_r["placement_3d"].get("viewshed") or {}
        sol_st = sel_r["placement_3d"].get("solstice") or {}

        vm1, vm2, vm3, vm4, vm5 = st.columns(5)
        with vm1:
            st.metric("Odprt razgled (> 150 m)", f"{vw.get('odprt_razgled_pct', 0.0):.0f} %", delta=vw.get("dominant_vista_sl", "—"))
        with vm2:
            st.metric("Južni razgled (J/JV/JZ)", f"{vw.get('juzni_razgled_pct', 0.0):.0f} %")
        with vm3:
            st.metric("Ocena zasebnosti", f"{vw.get('zasebnost_ocena', 0.0):.0f} / 100", delta=f"{vw.get('close_buildings_40m', 0)} stavb < 40 m")
        with vm4:
            st.metric("Zimsko sonce (21. 12.)", f"{sol_st.get('winter_sun_hours', 0.0):.1f} h")
        with vm5:
            st.metric("Poletno sonce (21. 6.)", f"{sol_st.get('summer_sun_hours', 0.0):.1f} h")

        if sol_st.get("winter_shadow_warning_sl"):
            st.warning(f"⚠️ {sol_st['winter_shadow_warning_sl']}")
        if sol_st.get("summer_overheating_note_sl"):
            st.caption(f"☀️ {sol_st['summer_overheating_note_sl']}")

        vc1, vc2 = st.columns(2)
        with vc1:
            st.plotly_chart(build_viewshed_polar_figure(vw, parcel_name=sel_r["name"]), use_container_width=True)
        with vc2:
            st.plotly_chart(build_solstice_comparison_figure(sol_st, parcel_name=sel_r["name"]), use_container_width=True)
        if vw.get("notes_sl"):
            st.caption(f"ℹ️ {vw['notes_sl']}")

        # DEM Least-Cost Driveway Profile for selected parcel
        sel_drv = sel_r.get("driveway_route") or {}
        st.markdown(f"#### 🛣️ Optimalna trasa dovoza po DMR ({sel_r['name']})")
        if sel_drv.get("status") == "ok":
            dm1, dm2, dm3 = st.columns(3)
            with dm1:
                st.metric("Dolžina trase dovoza", f"{sel_drv['route_length_m']:.0f} m", delta=f"Zračna razdalja: {sel_drv['straight_line_m']:.0f} m")
            with dm2:
                st.metric("Povprečni naklon dovoza", f"{sel_drv['avg_slope_pct']:.1f} %")
            with dm3:
                st.metric("Maksimalni naklon dovoza", f"{sel_drv['max_slope_pct']:.1f} %")
            if sel_drv.get("slope_warning_level") == "critical":
                st.error(f"🚨 {sel_drv['slope_warning_sl']}")
            elif sel_drv.get("slope_warning_level") == "warning":
                st.warning(f"⚠️ {sel_drv['slope_warning_sl']}")
            else:
                st.success(f"✅ {sel_drv['slope_warning_sl']}")
            st.plotly_chart(build_driveway_profile_figure(sel_drv, parcel_name=sel_r["name"]), use_container_width=True)
        else:
            st.info(f"ℹ️ **Dovozna pot:** {sel_drv.get('slope_warning_sl', 'Ni podatka (OSM cestno omrežje ni dosegljivo)')}.")

    # ------------------------------------------------------------------
    # RESULT 3c: 1-Page Printable Field Parcel Card PDF & On-Site Sky Photo Checker
    # ------------------------------------------------------------------
    st.markdown("### 📋 Terenska priprava za ogled parcele")
    card_col1, card_col2 = st.columns([1.4, 1.2])
    with card_col1:
        all_p_names = [r["name"] for r in ordered_3d]
        card_parcel_name = st.selectbox(
            "Parcela za 1-stransko terensko kartico (A4 PDF)",
            options=all_p_names,
            key="pa_field_card_parcel_sel",
        )
        card_rec = next((r for r in ordered_3d if r["name"] == card_parcel_name), ordered_3d[0])
    with card_col2:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        card_pdf_bytes = render_field_parcel_card_pdf(card_rec, bundle)
        card_slug = slugify_municipality_name(card_rec["name"]) or "parcela"
        st.download_button(
            "📋 Prenesi 1-stransko terensko kartico parcele (.pdf)",
            data=card_pdf_bytes,
            file_name=f"geonaselje_terenska_kartica_{card_slug}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
            key="pa_btn_field_card_pdf",
        )

    with st.expander("📷 Terenska fotografija neba (preveritev dejanskih ovir / dreves)", expanded=False):
        st.caption(
            "Naložite fotografijo s terena (običajna fotografija s telefonom proti južnemu obzorju ali 360° ribje oko navzgor). "
            "Analiza dopolnjuje satelitski model DMR (30 m), saj zazna lokalna drevesa, napušče in sosednje zidove."
        )
        up_sky = st.file_uploader(
            "Naložite terensko fotografijo neba (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
            key="pa_sky_photo_uploader",
        )
        sc1, sc2, sc3 = st.columns([1.15, 1.0, 1.15])
        with sc1:
            sky_mode = st.selectbox(
                "Tip fotografije",
                options=["horizon", "fisheye"],
                format_func=lambda m: "Običajna fotografija obzorja" if m == "horizon" else "Ribje oko 360° (navzgor)",
                key="pa_sky_mode_sel",
            )
        with sc2:
            sky_az = st.number_input(
                "Azimut pogleda [°] (180° = Jug)",
                min_value=0,
                max_value=359,
                value=180,
                step=5,
                key="pa_sky_az_in",
            )
        with sc3:
            sky_sens = st.slider(
                "Občutljivost zaznave neba",
                min_value=-1.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                help="Pozitivne vrednosti vključijo več svetlih oblakov kot nebo; negativne strožje izločijo ovire.",
                key="pa_sky_sens_sl",
            )

        if up_sky is not None:
            sky_res = analyze_sky_photo(
                up_sky.getvalue(),
                sensitivity=float(sky_sens),
                view_azimuth_deg=float(sky_az),
                photo_mode=str(sky_mode),
            )
            sm1, sm2, sm3 = st.columns(3)
            with sm1:
                st.metric("Odprto nebo v kadru", f"{sky_res['open_sky_pct']:.1f} %")
            with sm2:
                st.metric("Povprečna višina ovir", f"{sky_res['mean_horizon_elev_deg']:.1f}°")
            with sm3:
                st.metric("Najvišja lokalna ovira", f"{sky_res['max_obstacle_elev_deg']:.1f}°")

            img_c1, img_c2 = st.columns([1.05, 1.0])
            with img_c1:
                st.image(
                    sky_res["overlay_png_bytes"],
                    caption="Preveritev segmentacije (zeleno = odprto nebo · rdeče = zaznane ovire · oranžna črta = obzorje)",
                    use_container_width=True,
                )
            with img_c2:
                st.plotly_chart(build_sky_horizon_profile_figure(sky_res), use_container_width=True)
            st.info(f"ℹ️ {sky_res['interpretation_sl']}")

    # ------------------------------------------------------------------
    # RESULT 4: Comprehensive Human-Readable Slovenian Recommendation
    # ------------------------------------------------------------------
    st.markdown("### 🧭 Končno priporočilo uporabniku")
    box_border = "#16A34A" if rec["has_winner"] else "#DC2626"
    box_bg = "#F0FDF4" if rec["has_winner"] else "#FEF2F2"
    st.markdown(
        f"<div style='padding:1.0rem 1.15rem;border-radius:12px;background:{box_bg};border:1.5px solid {box_border};margin-bottom:0.8rem;'>"
        f"<h4 style='margin:0 0 0.45rem 0;color:#0F172A;'>{rec['headline_sl']}</h4>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown(rec["narrative_md"])

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown("#### ⚠️ Slabosti priporočene parcele")
        for s_item in rec["slabosti_sl"]:
            st.markdown(f"- {s_item}")
    with rc2:
        st.markdown("#### ❓ Manjkajoči podatki")
        for m_item in rec["manjkajoci_podatki_sl"]:
            st.markdown(f"- {m_item}")
    with rc3:
        st.markdown("#### ✅ Seznam preveritev pred nakupom")
        for ch_item in rec["preveritve_pred_nakupom_sl"]:
            st.markdown(f"- {ch_item}")

    slug_pa = get_elaborat_municipality_slug(bundle)
    pa_pdf_bytes, _ = _build_session_elaborat_pdf(bundle)
    pa_gj_feats: list[dict[str, Any]] = []
    to_wgs_exp = _PyprojTransformer.from_crs("EPSG:3794", "EPSG:4326", always_xy=True).transform
    for r in ordered_3d:
        pa_gj_feats.append(
            {
                "type": "Feature",
                "geometry": _shp_mapping(_shp_transform(to_wgs_exp, r["polygon_d96"])),
                "properties": {
                    "layer": "parcel",
                    "name": r["name"],
                    "rank_2d": r["rank_2d"],
                    "rank_3d": r["rank_3d"],
                    "score_2d": r["score_2d"],
                    "score_3d": r["score_3d"],
                    "fits_3d": r["placement_3d"]["fits"],
                    "total_cost_base_eur": r["cost_3d"]["base"]["total_cost_eur"],
                },
            }
        )
        if r["placement_3d"]["fits"] and r["placement_3d"]["house_poly_wgs84"] is not None:
            pa_gj_feats.append(
                {
                    "type": "Feature",
                    "geometry": r["placement_3d"]["house_poly_wgs84"],
                    "properties": {
                        "layer": "placed_house_3d",
                        "parcel_name": r["name"],
                        "orientation_deg": r["placement_3d"]["orientation_deg"],
                        "cut_m3": r["placement_3d"]["cut_m3"],
                        "fill_m3": r["placement_3d"]["fill_m3"],
                        "actual_solar_hours": r["placement_3d"]["actual_solar_hours"],
                    },
                }
            )
    pa_gj_bytes = _pa_json.dumps({"type": "FeatureCollection", "features": pa_gj_feats}, ensure_ascii=False, indent=2).encode("utf-8")

    exp_c1, exp_c2, exp_c3 = st.columns(3)
    with exp_c1:
        st.download_button(
            "💾 Primerjalna tabela parcel (.csv)",
            data=disp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"geonaselje_primerjava_parcel_{slug_pa}.csv",
            mime="text/csv",
            use_container_width=True,
            key="pa_btn_dl_csv",
        )
    with exp_c2:
        st.download_button(
            "🗺️ Parcele + 3D umestitve hiš (.geojson)",
            data=pa_gj_bytes,
            file_name=f"geonaselje_parcele_3d_{slug_pa}.geojson",
            mime="application/geo+json",
            use_container_width=True,
            key="pa_btn_dl_geojson",
        )
    with exp_c3:
        st.download_button(
            "📄 Celoten PDF elaborat (.pdf)",
            data=pa_pdf_bytes,
            file_name=get_elaborat_pdf_filename(bundle),
            mime="application/pdf",
            use_container_width=True,
            key="pa_btn_dl_pdf",
        )

    st.info(f"ℹ️ **Omejitev odgovornosti:** {INFORMATIVE_DISCLAIMER_SL}")


# ---------------------------------------------------------------------------
# Sidebar — Decluttered AOI Selector, Official Uploaders & Gemini Config
# ---------------------------------------------------------------------------
def _collect_uploaded_files(
    up_lidar: Any,
    up_flood: Any,
    up_landslide: Any,
    up_opn: Any,
) -> dict[str, tuple[str, Any]]:
    out: dict[str, tuple[str, Any]] = {}
    for key, fobj in (
        ("lidar_dmr", up_lidar),
        ("poplave_drsv", up_flood),
        ("plazljivost_geozs", up_landslide),
        ("opn_nrp", up_opn),
    ):
        if fobj is not None:
            if key == "opn_nrp":
                # Pass stream object directly so load_opn_for_aoi streams large 666 MB .gpkg to disk
                out[key] = (str(fobj.name), fobj)
            else:
                out[key] = (str(fobj.name), fobj.getvalue())
    return out


def _trigger_load_spatial_bundle(
    lat: float,
    lon: float,
    radius_m: int,
    resolution_m: int | None,
    municipality_key: str | None,
    place_label: str,
    uploaded_files: dict[str, tuple[str, bytes]],
    aoi_polygon_d96: Any | None = None,
    aoi_polygon_wgs84: dict[str, Any] | None = None,
) -> None:
    prog_bar = st.progress(0.05, text="Začenjam nalaganje prostorskih podatkov (D96/TM)...")
    try:
        bundle = load_all_spatial_factors(
            lat=lat,
            lon=lon,
            radius_m=float(radius_m),
            resolution_m=float(resolution_m) if resolution_m else None,
            municipality_key=municipality_key,
            place_label=place_label,
            uploaded_files=uploaded_files,
            progress_cb=lambda pct, msg: prog_bar.progress(min(1.0, max(0.0, float(pct))), text=msg),
            aoi_polygon_d96=aoi_polygon_d96,
            aoi_polygon_wgs84=aoi_polygon_wgs84,
        )
        st.session_state["spatial_bundle"] = bundle
        st.session_state["bundle_id"] = uuid.uuid4().hex[:10]
        st.session_state["overlay_cache"] = {}
        st.session_state["_model_3d_cache"] = {}
        st.session_state["mcda_result"] = None
        st.session_state["mcda_run_id"] = None
        st.session_state["opn_result"] = None
        st.session_state["opn_run_id"] = None
        st.session_state["model_3d_result"] = None
        st.session_state["model_3d_run_id"] = None
        st.session_state["selected_candidate_site"] = None
        st.session_state["custom_3d_polygon_wgs84"] = None
        st.session_state["custom_3d_polygon_area_ha"] = 0.0
        st.session_state["ws5_draw_map_nonce"] = int(st.session_state.get("ws5_draw_map_nonce", 0)) + 1
        st.session_state["aoi_lat"] = bundle["master_grid"]["center_lat"]
        st.session_state["aoi_lon"] = bundle["master_grid"]["center_lon"]
        st.session_state["aoi_label"] = bundle["master_grid"]["municipality_label"]
        st.session_state["aoi_municipality_key"] = bundle["master_grid"]["municipality_key"]
    finally:
        prog_bar.empty()


def _get_municipality_boundary_cached_in_session(query: str) -> dict[str, Any] | None:
    """Fetch & cache Slovenian municipality boundary polygon in session_state + st.cache_data."""
    q_clean = str(query or "").strip()
    if not q_clean:
        return None
    cache = st.session_state.setdefault("_muni_poly_cache", {})
    key = slugify_municipality_name(q_clean) or q_clean.lower()
    if key in cache and cache[key] is not None:
        return cache[key]
    res = fetch_slovenian_municipality_boundary(q_clean)
    if res is not None:
        cache[key] = res
    return res


load_full_muni_clicked = False
full_muni_query_to_load = ""

with st.sidebar:
    st.markdown("### 🏘️ GeoNaselje 3D")
    st.caption("Celotna Slovenija · D96/TM (EPSG:3794)")
    st.divider()

    # ONE clean, unambiguous 2-mode selector: Municipality Polygon vs. Place Radius
    b_mode = st.pills(
        "Način izbire območja",
        options=["municipality", "radius"],
        default="municipality" if st.session_state.get("aoi_boundary_mode", "municipality") == "municipality" else "radius",
        format_func=lambda k: "🏛️ Občina (celotna)" if k == "municipality" else "📍 Kraj (radij)",
        key="sidebar_boundary_mode",
    ) or st.session_state.get("aoi_boundary_mode", "municipality")
    st.session_state["aoi_boundary_mode"] = b_mode

    def _render_local_layer_caption(region_lbl: str, slug_key: str) -> None:
        lf = detect_local_official_files(slug_key)
        n_loc = sum(1 for v in lf.values() if v is not None)
        if n_loc > 0:
            st.caption(f"📍 {region_lbl} · ✅ **{n_loc}/4 uradnih slojev** zaznanih v `data/{slug_key}/`")
        else:
            st.caption(
                f"📍 {region_lbl} · 0/4 lokalnih uradnih slojev (odprti viri: Copernicus DEM, "
                f"Sentinel-2, WorldCover, OSM; OPN preko PIS / nalaganja)."
            )

    if b_mode == "municipality":
        # MODE 1: Full Slovenian Municipality (True Administrative Polygon, admin_level=8)
        local_registry = scan_local_municipality_data_registry()
        extra_local_map: dict[str, dict[str, Any]] = {}
        muni_choices = [
            "🏆 Šempeter–Vrtojba",
            "🏆 Ravne na Koroškem",
        ]
        for entry in local_registry:
            if entry["is_primary"]:
                continue
            badge_txt = f"✅ {entry['n_official']}/4" if entry["n_official"] > 0 else "📂 data/"
            lbl = f"📁 {entry['display_name']} ({badge_txt})"
            muni_choices.append(lbl)
            extra_local_map[lbl] = entry

        cur_sel = st.session_state.get("selected_area_mode", muni_choices[0])
        if cur_sel.startswith("🏆 Šempeter"):
            cur_sel = "🏆 Šempeter–Vrtojba"
        elif cur_sel.startswith("🏆 Ravne"):
            cur_sel = "🏆 Ravne na Koroškem"

        chosen_muni_radio = st.radio(
            "Hitri izbor občine (visoka podrobnost)",
            options=muni_choices,
            index=muni_choices.index(cur_sel) if cur_sel in muni_choices else 0,
            key="sidebar_muni_quick_radio",
        )
        st.session_state["selected_area_mode"] = chosen_muni_radio

        if chosen_muni_radio == "🏆 Šempeter–Vrtojba":
            prof = MUNICIPALITY_PROFILES["sempeter_vrtojba"]
            st.session_state["aoi_lat"] = prof["lat"]
            st.session_state["aoi_lon"] = prof["lon"]
            st.session_state["aoi_label"] = prof["name"]
            st.session_state["aoi_municipality_key"] = "sempeter_vrtojba"
            _render_local_layer_caption("Goriška", "sempeter_vrtojba")
        elif chosen_muni_radio == "🏆 Ravne na Koroškem":
            prof = MUNICIPALITY_PROFILES["ravne_na_koroskem"]
            st.session_state["aoi_lat"] = prof["lat"]
            st.session_state["aoi_lon"] = prof["lon"]
            st.session_state["aoi_label"] = prof["name"]
            st.session_state["aoi_municipality_key"] = "ravne_na_koroskem"
            _render_local_layer_caption("Koroška", "ravne_na_koroskem")
        elif chosen_muni_radio in extra_local_map:
            ent = extra_local_map[chosen_muni_radio]
            if ent.get("lat") is not None and ent.get("lon") is not None:
                st.session_state["aoi_lat"] = float(ent["lat"])
                st.session_state["aoi_lon"] = float(ent["lon"])
            st.session_state["aoi_label"] = ent["display_name"]
            st.session_state["aoi_municipality_key"] = ent["slug"]
            _render_local_layer_caption(ent.get("region", "Slovenija"), ent["slug"])

        muni_search_q = ""
        if _HAS_SEARCHBOX and st_searchbox is not None:
            def _sb_search_municipalities(term: str) -> list[tuple[str, str]]:
                sugs = suggest_slovenia_locations(term, mode="municipality", limit=6)
                return [(s["label"], s["name"]) for s in sugs]

            sb_muni_val = st_searchbox(
                _sb_search_municipalities,
                label="🔍 Poišči katerokoli slovensko občino",
                placeholder="npr. Nova Gorica, Ljubljana, Ajdovščina, Bled...",
                key="sidebar_muni_searchbox",
                clear_on_submit=False,
            )
            if sb_muni_val:
                muni_search_q = str(sb_muni_val)
                if sb_muni_val != st.session_state.get("_last_sb_muni_val"):
                    st.session_state["_last_sb_muni_val"] = sb_muni_val
                    load_full_muni_clicked = True
                    full_muni_query_to_load = str(sb_muni_val)
        else:
            muni_search_q = st.text_input(
                "🔍 Poišči katerokoli slovensko občino",
                placeholder="npr. Nova Gorica, Ljubljana, Ajdovščina, Bled...",
                key="sidebar_muni_search_input",
            )
            if len(muni_search_q.strip()) >= 2:
                _muni_sugs = suggest_slovenia_locations(muni_search_q.strip(), mode="municipality", limit=6)
                if _muni_sugs:
                    st.caption("Predlogi občin (klikni za takojšnje nalaganje):")
                    for _idx, _sug in enumerate(_muni_sugs):
                        if st.button(
                            f"🏛️ {_sug['label']}",
                            use_container_width=True,
                            key=f"sb_muni_sug_{_idx}_{slugify_municipality_name(_sug['name'])}",
                        ):
                            load_full_muni_clicked = True
                            full_muni_query_to_load = str(_sug["name"])

        if st.button("🏛️ Naloži celotno občino", use_container_width=True, key="sidebar_load_full_muni_btn"):
            target_q = muni_search_q.strip() or str(st.session_state["aoi_label"])
            load_full_muni_clicked = True
            full_muni_query_to_load = target_q

        cur_mb = st.session_state.get("aoi_municipality_boundary")
        if cur_mb is not None and isinstance(cur_mb, dict):
            st.caption(
                f"🏛️ Aktivna meja: **{cur_mb.get('name', '')}** · "
                f"{cur_mb.get('area_km2', 0.0):.1f} km² ({cur_mb.get('area_ha', 0.0):.0f} ha) · "
                f"Avto mreža **{cur_mb.get('recommended_res_m', 20)} m**"
            )
        else:
            st.caption("📐 Meja analize = uradna meja občine (`admin_level=8`), avto ločljivost `10–40 m`.")

    else:
        # MODE 2: Place + Custom Radius Window (No Polygon Masking)
        preset_names = [v["name"] for v in SLOVENIA_PRESETS.values()]
        chosen_preset = st.selectbox(
            "Hitri izbor kraja",
            options=preset_names,
            index=preset_names.index(st.session_state["selected_slovenia_preset"])
            if st.session_state["selected_slovenia_preset"] in preset_names
            else 0,
            key="sidebar_place_preset_sel",
        )
        if chosen_preset != st.session_state["selected_slovenia_preset"]:
            st.session_state["selected_slovenia_preset"] = chosen_preset
            for v in SLOVENIA_PRESETS.values():
                if v["name"] == chosen_preset:
                    st.session_state["aoi_lat"] = v["lat"]
                    st.session_state["aoi_lon"] = v["lon"]
                    st.session_state["aoi_label"] = v["name"]
                    st.session_state["aoi_municipality_key"] = None
                    break

        _place_sug_clicked = False
        search_q = ""
        if _HAS_SEARCHBOX and st_searchbox is not None:
            def _sb_search_places(term: str) -> list[tuple[str, dict[str, Any]]]:
                sugs = suggest_slovenia_locations(term, mode="radius", limit=6)
                return [(s["label"], s) for s in sugs]

            sb_place_val = st_searchbox(
                _sb_search_places,
                label="🔍 Poišči kraj v Sloveniji",
                placeholder="npr. Nova Gorica, Ajdovščina, Ptuj, Bled...",
                key="sidebar_place_searchbox",
                clear_on_submit=False,
            )
            if isinstance(sb_place_val, dict):
                _p_sig = f"{sb_place_val.get('name')}:{sb_place_val.get('lat')}:{sb_place_val.get('lon')}"
                if _p_sig != st.session_state.get("_last_sb_place_sig"):
                    st.session_state["_last_sb_place_sig"] = _p_sig
                    _lat_s, _lon_s = sb_place_val.get("lat"), sb_place_val.get("lon")
                    _mkey_s = sb_place_val.get("municipality_key")
                    if _lat_s is None or _lon_s is None:
                        _geo = geocode_slovenia_place(str(sb_place_val.get("name") or ""))
                        if _geo:
                            _lat_s, _lon_s = _geo["lat"], _geo["lon"]
                            _mkey_s = _geo["municipality_key"]
                    if _lat_s is not None and _lon_s is not None:
                        st.session_state["aoi_lat"] = float(_lat_s)
                        st.session_state["aoi_lon"] = float(_lon_s)
                        st.session_state["aoi_label"] = str(sb_place_val.get("name") or "")
                        st.session_state["aoi_municipality_key"] = _mkey_s
                        st.session_state["aoi_municipality_boundary"] = None
                        _place_sug_clicked = True
        else:
            search_q = st.text_input(
                "🔍 Poišči kraj v Sloveniji",
                placeholder="npr. Nova Gorica, Ajdovščina, Ptuj, Bled...",
                key="sidebar_place_search_input",
            )
            if len(search_q.strip()) >= 2:
                _place_sugs = suggest_slovenia_locations(search_q.strip(), mode="radius", limit=6)
                if _place_sugs:
                    st.caption("Predlogi krajev (klikni za takojšnje nalaganje):")
                    for _idx, _sug in enumerate(_place_sugs):
                        if st.button(
                            f"📍 {_sug['label']}",
                            use_container_width=True,
                            key=f"sb_place_sug_{_idx}_{slugify_municipality_name(_sug['name'])}",
                        ):
                            _lat_s, _lon_s = _sug.get("lat"), _sug.get("lon")
                            _mkey_s = _sug.get("municipality_key")
                            if _lat_s is None or _lon_s is None:
                                _geo = geocode_slovenia_place(_sug["name"])
                                if _geo:
                                    _lat_s, _lon_s = _geo["lat"], _geo["lon"]
                                    _mkey_s = _geo["municipality_key"]
                            if _lat_s is not None and _lon_s is not None:
                                st.session_state["aoi_lat"] = float(_lat_s)
                                st.session_state["aoi_lon"] = float(_lon_s)
                                st.session_state["aoi_label"] = str(_sug["name"])
                                st.session_state["aoi_municipality_key"] = _mkey_s
                                st.session_state["aoi_municipality_boundary"] = None
                                _place_sug_clicked = True

            if st.button("🔎 Poišči kraj", use_container_width=True, key="sidebar_place_search_btn") and search_q.strip():
                found = geocode_slovenia_place(search_q.strip())
                if found:
                    st.session_state["aoi_lat"] = found["lat"]
                    st.session_state["aoi_lon"] = found["lon"]
                    st.session_state["aoi_label"] = found["name"]
                    st.session_state["aoi_municipality_key"] = found["municipality_key"]
                    st.success(f"Najdeno: {found['name']} ({found['lat']:.4f}, {found['lon']:.4f})")
                else:
                    st.warning("Kraja ni bilo mogoče najti. Poskusite drugo ime ali kliknite na zemljevid.")

        radius_m = st.slider(
            "Polmer območja [m]",
            min_value=1000,
            max_value=5000,
            value=int(st.session_state["aoi_radius_m"]),
            step=200,
            key="sidebar_radius_slider",
        )
        st.session_state["aoi_radius_m"] = radius_m
        res_choice = st.pills(
            "Ločljivost mreže (D96/TM)",
            options=["10 m", "20 m"],
            default="10 m" if int(st.session_state["aoi_resolution_m"]) <= 10 else "20 m",
            key="sidebar_res_pills",
        ) or "10 m"
        resolution_m = 20 if res_choice == "20 m" else 10
        st.session_state["aoi_resolution_m"] = resolution_m

    with st.expander("📂 Uradni sloji (Opcijsko: LiDAR, DRSV, GeoZS, OPN)", expanded=False):
        st.caption("Naložite uradne datoteke ali jih shranite v `data/<obcina>/`.")
        up_lidar = st.file_uploader("ARSO LiDAR DMR (.tif)", type=["tif", "tiff"], key="up_lidar")
        up_flood = st.file_uploader("DRSV Poplave (.geojson/.gpkg/.zip/.tif)", type=["geojson", "gpkg", "zip", "tif"], key="up_flood")
        up_landslide = st.file_uploader("GeoZS Plazljivost (.geojson/.gpkg/.zip/.tif)", type=["geojson", "gpkg", "zip", "tif"], key="up_landslide")
        up_opn = st.file_uploader("OPN Namenska raba (.geojson/.gpkg/.zip)", type=["geojson", "gpkg", "zip"], key="up_opn")
        _render_opn_download_guide()

    uploaded_files = _collect_uploaded_files(up_lidar, up_flood, up_landslide, up_opn)

    load_clicked = st.button("🚀 Naloži prostorske podatke (D96/TM)", type="primary", use_container_width=True)
    if b_mode == "radius" and locals().get("_place_sug_clicked"):
        load_clicked = True

    if st.session_state.get("spatial_bundle") is not None:
        st.divider()
        st.markdown("##### 📄 Izvoz elaborata")
        _sb_pdf_b, _sb_slug = _build_session_elaborat_pdf(st.session_state["spatial_bundle"])
        st.download_button(
            "📄 Prenesi celoten elaborat (.pdf)",
            data=_sb_pdf_b,
            file_name=f"geonaselje_3d_elaborat_{_sb_slug}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="sidebar_dl_elaborat_pdf",
        )

    st.divider()
    st.session_state["gemini_model_choice"] = DEFAULT_GEMINI_MODEL
    st.caption("🤖 AI Pomočnik: **Gemini 4 Helium** (samodejni failover)")

if load_full_muni_clicked and full_muni_query_to_load:
    with st.spinner(f"Pridobivam uradno mejo občine '{full_muni_query_to_load}' (admin_level=8)..."):
        muni_b = _get_municipality_boundary_cached_in_session(full_muni_query_to_load)
    if muni_b is not None:
        st.session_state["aoi_municipality_boundary"] = muni_b
        st.session_state["aoi_boundary_mode"] = "municipality"
        st.session_state["aoi_lat"] = muni_b["centroid_wgs84"][0]
        st.session_state["aoi_lon"] = muni_b["centroid_wgs84"][1]
        st.session_state["aoi_label"] = muni_b["name"]
        st.session_state["aoi_municipality_key"] = muni_b.get("municipality_key")
        _trigger_load_spatial_bundle(
            lat=float(muni_b["centroid_wgs84"][0]),
            lon=float(muni_b["centroid_wgs84"][1]),
            radius_m=int(st.session_state["aoi_radius_m"]),
            resolution_m=int(muni_b["recommended_res_m"]),
            municipality_key=muni_b.get("municipality_key"),
            place_label=str(muni_b["name"]),
            uploaded_files=uploaded_files,
            aoi_polygon_d96=muni_b["polygon_d96"],
            aoi_polygon_wgs84=muni_b["polygon_wgs84"],
        )
    else:
        st.error(f"Meje občine '{full_muni_query_to_load}' ni bilo mogoče pridobiti. Preverite ime ali uporabite način '📍 Kraj (radij)'.")

if load_clicked:
    aoi_poly_d96 = None
    aoi_poly_wgs = None
    eff_res: int | None = int(st.session_state["aoi_resolution_m"])
    eff_label = str(st.session_state["aoi_label"])
    eff_lat = float(st.session_state["aoi_lat"])
    eff_lon = float(st.session_state["aoi_lon"])
    eff_muni_key = st.session_state["aoi_municipality_key"]

    if st.session_state.get("aoi_boundary_mode") == "municipality":
        # If user typed a municipality in the search box, honor it even if they clicked the primary button
        typed_muni = str(st.session_state.get("sidebar_muni_search_input") or "").strip()
        target_muni_q = typed_muni or eff_label
        with st.spinner(f"Pridobivam uradno mejo občine '{target_muni_q}' (admin_level=8)..."):
            muni_b = _get_municipality_boundary_cached_in_session(target_muni_q)
        if muni_b is not None:
            st.session_state["aoi_municipality_boundary"] = muni_b
            aoi_poly_d96 = muni_b["polygon_d96"]
            aoi_poly_wgs = muni_b["polygon_wgs84"]
            eff_res = int(muni_b["recommended_res_m"])
            eff_label = str(muni_b["name"])
            eff_lat = float(muni_b["centroid_wgs84"][0])
            eff_lon = float(muni_b["centroid_wgs84"][1])
            eff_muni_key = muni_b.get("municipality_key") or eff_muni_key
        else:
            st.warning(f"Meje občine '{target_muni_q}' ni bilo mogoče pridobiti — uporabljam radij {st.session_state['aoi_radius_m']} m.")
    else:
        st.session_state["aoi_municipality_boundary"] = None

    _trigger_load_spatial_bundle(
        lat=eff_lat,
        lon=eff_lon,
        radius_m=int(st.session_state["aoi_radius_m"]),
        resolution_m=eff_res,
        municipality_key=eff_muni_key,
        place_label=eff_label,
        uploaded_files=uploaded_files,
        aoi_polygon_d96=aoi_poly_d96,
        aoi_polygon_wgs84=aoi_poly_wgs,
    )

# ---------------------------------------------------------------------------
# Compact Header & 5 Top Workspaces (st.pills)
# ---------------------------------------------------------------------------
active_bundle = st.session_state["spatial_bundle"]
if active_bundle:
    _mg_hdr = active_bundle["master_grid"]
    if _mg_hdr.get("is_full_municipality"):
        active_place_badge = (
            f"🏛️ Celotna {_mg_hdr['municipality_label']} · {_mg_hdr.get('area_km2', 0.0):.1f} km² "
            f"({_mg_hdr['area_ha']:.0f} ha) · Mreža {_mg_hdr['resolution_m']:.0f} m"
        )
    else:
        active_place_badge = f"📍 {_mg_hdr['municipality_label']} · {_mg_hdr['resolution_m']:.0f} m"
else:
    active_place_badge = f"📍 {st.session_state['aoi_label']} (pripravljeno)"

_hdr_mode_key = st.session_state.get("app_mode", "compliant")
_hdr_mode_spec = APP_MODE_SPECS.get(_hdr_mode_key, APP_MODE_SPECS["compliant"])

st.markdown(
    f"""
    <div class="gn-header">
      <div>
        <div class="gn-header-title">GeoNaselje 3D</div>
        <div class="gn-header-sub">Interaktivni 3D pregledovalnik primernosti prostora za načrtovanje stanovanjskih naselij</div>
      </div>
      <div style="display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center;">
        <span style="display:inline-flex;align-items:center;padding:4px 11px;border-radius:999px;background:{_hdr_mode_spec['badge_bg']};color:{_hdr_mode_spec['badge_fg']};border:1px solid {_hdr_mode_spec['badge_border']};font-size:12px;font-weight:700;">{_hdr_mode_spec['label_sl']}</span>
        <span class="gn-crs-pill">🇸🇮 D96/TM · EPSG:3794</span>
        <span class="gn-badge">{active_place_badge}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Prominent Global Operating Mode Selector (mirrored in sidebar)
_mode_col1, _mode_col2 = st.columns([1.45, 1.55], vertical_alignment="center")
with _mode_col1:
    top_mode_sel = st.pills(
        "Način delovanja",
        options=["compliant", "evaluate_opn"],
        format_func=lambda k: APP_MODE_SPECS[k]["label_sl"],
        key="top_app_mode_pills",
        label_visibility="collapsed",
    )
    if top_mode_sel is not None and top_mode_sel != st.session_state.get("app_mode"):
        _switch_app_mode(top_mode_sel)
with _mode_col2:
    _cur_ms = APP_MODE_SPECS[st.session_state.get("app_mode", "compliant")]
    st.markdown(
        f"<div style='padding:6px 12px;border-radius:10px;background:{_cur_ms['badge_bg']};"
        f"border:1px solid {_cur_ms['badge_border']};color:{_cur_ms['badge_fg']};"
        f"font-size:12.5px;line-height:1.4;'><strong>{_cur_ms['short_sl']}:</strong> {_cur_ms['desc_sl']}</div>",
        unsafe_allow_html=True,
    )

chosen_ws = st.pills(
    "Delovni prostor",
    options=WORKSPACES,
    key="active_ws_pills",
    label_visibility="collapsed",
)
if chosen_ws:
    st.session_state["active_workspace"] = chosen_ws

active_ws = st.session_state["active_workspace"]
active_model_id = resolve_gemini_model_id(
    st.session_state["gemini_model_choice"],
    st.session_state["gemini_custom_model"],
)

# ---------------------------------------------------------------------------
# WORKSPACE 1: 🤖 1. AI Pomočnik (Default Active Workspace)
# ---------------------------------------------------------------------------
if active_ws == WORKSPACES[0]:
    # Crisp AI Assistant header bar with cache indicator + "Nov klepet" button
    _ai_has_msgs = bool(st.session_state["chat_messages"])
    _ai_cur_bundle = st.session_state.get("spatial_bundle")
    if _ai_has_msgs or _ai_cur_bundle is not None:
        _hdr_c1, _hdr_c2, _hdr_c3 = st.columns([2.7, 0.95, 1.05], vertical_alignment="center")
        with _hdr_c1:
            if _ai_cur_bundle is not None:
                _mg_ai = _ai_cur_bundle.get("master_grid") or {}
                _muni_ai = _mg_ai.get("municipality_label") or st.session_state.get("aoi_label", "")
                _cached_parts = ["D96/TM"]
                if st.session_state.get("mcda_result") is not None:
                    _cached_parts.append("MCDA")
                if st.session_state.get("opn_result") is not None:
                    _cached_parts.append("OPN")
                if st.session_state.get("model_3d_result") is not None:
                    _cached_parts.append("3D")
                st.caption(
                    f"⚡ Predpomnilnik aktiven za **{_muni_ai}** ({', '.join(_cached_parts)}) — "
                    "nadaljnja vprašanja za to občino uporabijo shranjene sloje brez ponovnega prenosa."
                )
            else:
                st.caption("🤖 AI Pomočnik GeoNaselje 3D — pripravljen za prostorsko analizo v D96/TM.")
        with _hdr_c2:
            if st.button(
                "🗑️ Nov klepet",
                key="btn_ai_new_chat",
                help="Počisti zgodovino pogovora (ohrani naložene prostorske sloje v predpomnilniku).",
                use_container_width=True,
            ):
                st.session_state["chat_messages"] = []
                st.session_state["ai_intro_shown_muni"] = ""
                st.session_state["ai_last_submitted_prompt"] = ""
                st.session_state["ai_last_submitted_ts"] = 0.0
                st.session_state.pop("pending_prompt", None)
                st.rerun()
        with _hdr_c3:
            if st.button(
                "🧹 Počisti tudi podatke",
                key="btn_ai_clear_all",
                help="Počisti pogovor in vse naložene prostorske sloje / analize iz seje.",
                use_container_width=True,
            ):
                st.session_state["chat_messages"] = []
                st.session_state["spatial_bundle"] = None
                st.session_state["bundle_id"] = None
                st.session_state["aoi_municipality_boundary"] = None
                _clear_mode_dependent_caches()
                st.session_state.pop("pending_prompt", None)
                st.rerun()

    if not st.session_state["chat_messages"]:
        st.markdown(
            """
            <div class="gn-card">
              <h3>🤖 Dobrodošli v AI Pomočniku GeoNaselje 3D</h3>
              <p style="color:#475569;margin-bottom:0.2rem;font-size:0.93rem;">
                Zastavite vprašanje v naravni slovenščini za <strong>Šempeter–Vrtojbo</strong>,
                <strong>Ravne na Koroškem</strong> ali katerokoli občino v Sloveniji.
                Pomočnik samodejno pripravi enotno metrično mrežo <strong>D96/TM (EPSG:3794)</strong>,
                izračuna naklone, osončenost, dostopnost do cest in javnih storitev ter oceni naravne omejitve.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sc1, sc2 = st.columns(2)
        for idx, sprompt in enumerate(STARTER_PROMPTS):
            target_col = sc1 if idx % 2 == 0 else sc2
            with target_col:
                if st.button(sprompt, key=f"starter_{idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = sprompt
                    st.rerun()

    def _trigger_ai_mode_rerun(target_mode: str, msg: dict[str, Any]) -> None:
        """Switch between Mode 1 (with OPN) and Mode 2 (without OPN) and re-run using cached spatial_bundle."""
        eff = "evaluate_opn" if target_mode == "evaluate_opn" else "compliant"
        st.session_state["app_mode"] = eff
        st.session_state["_sync_app_mode_widgets"] = eff
        _clear_mode_dependent_caches()  # preserves spatial_bundle & bundle_id (zero re-downloading!)
        cur_b_now = st.session_state.get("spatial_bundle") or {}
        place_lbl = (
            msg.get("place_name")
            or (cur_b_now.get("master_grid") or {}).get("municipality_label")
            or st.session_state.get("aoi_label")
            or "izbrano območje"
        )
        req_t = msg.get("requested_typology") or st.session_state.get("building_typology")
        req_u = msg.get("requested_units")
        typo_part = f" za Tip {req_t}" if req_t in ("A", "B", "C") else ""
        units_part = f" ({int(req_u)} enot)" if req_u else ""
        if eff == "evaluate_opn":
            st.session_state["pending_prompt"] = (
                f"Ponovi analizo primernosti (MCDA) za {place_lbl}{typo_part}{units_part} brez upoštevanja OPN (Način 2)"
            )
        else:
            st.session_state["pending_prompt"] = (
                f"Ponovi analizo primernosti (MCDA) za {place_lbl}{typo_part}{units_part} z upoštevanjem uradnega OPN (Način 1)"
            )
        st.rerun()

    def _render_ai_assistant_body(msg: dict[str, Any], m_idx: int) -> None:
        """Render assistant narrative, model/cache badge, and inline interactive result card (no nested expanders)."""
        _msg_mode = str(msg.get("app_mode") or st.session_state.get("app_mode", "compliant"))
        if _msg_mode == "evaluate_opn" and msg.get("action") != "ask_clarification":
            st.markdown(
                "<div style='margin:0 0 0.45rem 0;'>"
                "<span style='display:inline-flex;align-items:center;gap:5px;padding:3px 11px;border-radius:999px;"
                "background:#FFFBEB;color:#92400E;border:1px solid #FDE68A;font-size:12px;font-weight:700;'>"
                "ℹ️ Analiza brez OPN (Način 2 — raziskovalni scenarij)</span></div>",
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])
        badge = format_model_tier_badge(msg.get("used_model"), msg.get("api_tier"))
        note = f" · {msg['failover_note']}" if msg.get("failover_note") else ""
        cache_tag = ""
        if msg.get("cache_hits"):
            cache_tag = f" · ⚡ Predpomnilnik ({', '.join(msg['cache_hits'])})"
        st.caption(f"{badge}{note}{cache_tag}")

        if msg.get("action") == "ask_clarification":
            cl1, cl2, cl3 = st.columns(3)
            with cl1:
                if st.button("🏆 Šempeter–Vrtojba (MCDA)", key=f"clar_sv_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Poišči najboljše lokacije za novo stanovanjsko naselje v Šempetru–Vrtojbi"
                    st.rerun()
            with cl2:
                if st.button("🏆 Ravne na Koroškem (MCDA)", key=f"clar_rk_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Poišči najboljše lokacije za novo stanovanjsko naselje v Ravnah na Koroškem"
                    st.rerun()
            with cl3:
                if st.button("🏛️ Celotna občina Ajdovščina", key=f"clar_aj_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Analiziraj celotno občino Ajdovščina in poišči najboljše lokacije za stanovanjsko naselje"
                    st.rerun()
        elif msg.get("map_export") is not None:
            mexp = msg["map_export"]
            st.image(mexp["png_bytes"], use_container_width=True)
            me1, me2 = st.columns(2)
            with me1:
                st.download_button(
                    "🖨️ Prenesi 300 DPI karto (.png)",
                    data=mexp["png_bytes"],
                    file_name=f"geonaselje_{mexp['map_type']}_{mexp['slug']}_300dpi.png",
                    mime="image/png",
                    key=f"chat_mexp_png_{m_idx}",
                    use_container_width=True,
                )
            with me2:
                st.download_button(
                    "📄 Prenesi 300 DPI karto (.pdf)",
                    data=mexp["pdf_bytes"],
                    file_name=f"geonaselje_{mexp['map_type']}_{mexp['slug']}_300dpi.pdf",
                    mime="application/pdf",
                    key=f"chat_mexp_pdf_{m_idx}",
                    use_container_width=True,
                )
        elif msg.get("cityjson_export") is not None:
            cjexp = msg["cityjson_export"]
            cjv = cjexp.get("validation") or {}
            cjc1, cjc2 = st.columns(2)
            with cjc1:
                st.download_button(
                    f"🧊 Prenesi CityJSON v2.0 ({cjexp.get('lod_level', 'LoD 2')}, .city.json)",
                    data=cjexp["cityjson_bytes"],
                    file_name=cjexp.get("filename", "geonaselje.city.json"),
                    mime="application/json",
                    type="primary",
                    key=f"chat_cj_dl_{m_idx}",
                    use_container_width=True,
                )
            with cjc2:
                st.link_button(
                    "🌐 Odpri v ninja.cityjson.org",
                    url="https://ninja.cityjson.org/",
                    use_container_width=True,
                )
            if cjv.get("is_valid"):
                st.success(
                    f"✅ Veljaven CityJSON v2.0 · EPSG:3794 · {cjv.get('n_city_objects', 0)} objektov · "
                    f"{cjv.get('n_vertices', 0)} oglišč · {cjv.get('n_semantic_surfaces', 0)} semantičnih ploskev."
                )
        elif msg.get("benchmark_result") is not None:
            br = msg["benchmark_result"]
            st.dataframe(br["comparison_df"], use_container_width=True, hide_index=True)
            st.plotly_chart(build_benchmark_rank_chart(br), use_container_width=True)
            if st.button("🏙️ Odpri v 5. 3D Studio", key=f"chat_bench_ws5_{m_idx}", type="primary"):
                st.session_state["_jump_to_ws"] = WORKSPACES[4]
                st.rerun()
        elif msg.get("sensitivity_result") is not None:
            sr = msg["sensitivity_result"]
            stab_rows = sr.get("candidate_stability") or []
            if stab_rows:
                st.dataframe(pd.DataFrame(stab_rows), use_container_width=True, hide_index=True)
            if st.button("⚖️ Odpri v 3. MCDA", key=f"chat_sens_ws3_{m_idx}", type="primary"):
                st.session_state["_jump_to_ws"] = WORKSPACES[2]
                st.rerun()
        elif isinstance(msg.get("cadastral_result"), dict) and not msg["cadastral_result"].get("fetch_failed") and (
            msg["cadastral_result"].get("analysis") is not None or msg["cadastral_result"].get("manual_comparison") is not None
        ):
            cr_msg = msg["cadastral_result"]
            final_rep_ai = cr_msg.get("final_report") or {}
            top5_3d_ai = cr_msg.get("top5_3d") or {}
            df_rerank_ai = top5_3d_ai.get("summary_2d_vs_3d_df")
            top_df_ai = final_rep_ai.get("table_df")

            if cr_msg.get("is_rerank_3d"):
                if df_rerank_ai is not None and not getattr(df_rerank_ai, "empty", True):
                    st.markdown("##### 🏗️ 3D prerazvrstitev parcel (Rang 2D vs. Rang 3D)")
                    _pref_cols = [
                        c for c in (
                            "Parcela", "Rang 2D", "Rang 3D", "Δ rang",
                            "Ocena 2D", "Ocena 3D",
                            "Izkop / nasip [m³]", "Sonce 21.12. / 21.6. [h]",
                            "Uporabni vrt [m²]", "Razlaga spremembe",
                        )
                        if c in df_rerank_ai.columns
                    ]
                    _show_df_3d = (df_rerank_ai[_pref_cols].copy() if _pref_cols else df_rerank_ai.copy()).rename(columns={"Δ rang": "Sprememba"})
                    if "Rang 2D" in _show_df_3d.columns:
                        _seen_r2_ui: set[str] = set()
                        _new_r2_ui: list[str] = []
                        _seq_r2_ui = 0
                        for _rv in _show_df_3d["Rang 2D"].tolist():
                            _rs = str(_rv).strip()
                            if _rs.startswith("#"):
                                if _rs in _seen_r2_ui:
                                    _seq_r2_ui += 1
                                    while f"#{_seq_r2_ui}" in _seen_r2_ui:
                                        _seq_r2_ui += 1
                                    _rs = f"#{_seq_r2_ui}"
                                _seen_r2_ui.add(_rs)
                                _new_r2_ui.append(_rs)
                            elif _rs in ("", "None", "nan", "Izključeno"):
                                _new_r2_ui.append("—")
                            else:
                                _new_r2_ui.append(_rs)
                        _show_df_3d["Rang 2D"] = _new_r2_ui
                    for _oc_c in ("Ocena 2D", "Ocena 3D"):
                        if _oc_c in _show_df_3d.columns:
                            _show_df_3d[_oc_c] = _show_df_3d[_oc_c].apply(
                                lambda v: "—" if (v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "None", "nan")) else v
                            )
                    st.dataframe(_show_df_3d, use_container_width=True, hide_index=True)
                elif cr_msg.get("from_manual_parcels") and cr_msg.get("manual_comparison"):
                    _m_rows = []
                    for _mr in cr_msg["manual_comparison"].get("parcels_ordered_3d") or []:
                        _p3 = _mr.get("placement_3d") or {}
                        _sol = _p3.get("solstice") or {}
                        _drk = _mr.get("rank_delta")
                        _m_rows.append(
                            {
                                "Parcela": _mr.get("name", "—"),
                                "Rang 2D": f"#{_mr['rank_2d']}" if _mr.get("rank_2d") is not None else "—",
                                "Rang 3D": f"#{_mr['rank_3d']}" if _mr.get("rank_3d") is not None else "Ni mogoče umestiti",
                                "Sprememba": (f"+{_drk}" if _drk > 0 else str(_drk)) if _drk is not None else "—",
                                "Ocena 2D": f"{float(_mr['score_2d']):.1f}" if _mr.get("score_2d") is not None else "—",
                                "Ocena 3D": f"{float(_mr['score_3d']):.1f}" if (_mr.get("eligible_3d") and _mr.get("score_3d") is not None) else "—",
                                "Izkop / nasip [m³]": f"{_p3.get('cut_m3', 0):.0f} / {_p3.get('fill_m3', 0):.0f}" if _p3.get("fits") else "—",
                                "Sonce 21.12. / 21.6. [h]": (
                                    f"{_sol['winter_sun_hours']:.1f} / {_sol['summer_sun_hours']:.1f}"
                                    if (_p3.get("fits") and _sol.get("winter_sun_hours") is not None)
                                    else "—"
                                ),
                                "Uporabni vrt [m²]": round(float(_p3.get("usable_garden_m2", 0.0)), 0) if _p3.get("fits") else 0.0,
                            }
                        )
                    if _m_rows:
                        st.markdown("##### 🏗️ 3D prerazvrstitev parcel (Rang 2D vs. Rang 3D)")
                        st.dataframe(pd.DataFrame(_m_rows), use_container_width=True, hide_index=True)
            elif top_df_ai is not None and not top_df_ai.empty:
                st.markdown("##### 🏆 Top 5 katastrskih parcel (2D → 3D)")
                st.dataframe(top_df_ai, use_container_width=True, hide_index=True)
            elif cr_msg.get("analysis") is not None:
                _z_recs = [
                    r for r in (cr_msg["analysis"].get("records") or [])
                    if r.get("legal_class") == "ZELENA"
                ]
                if _z_recs:
                    _z_rows = []
                    for _zr in _z_recs[:15]:
                        _bld_z = _zr.get("buildability") or {}
                        _rsns_z = [str(x) for x in (_zr.get("requirement_failures_sl") or []) if x]
                        if _bld_z.get("non_fit_reason_sl") and _bld_z["non_fit_reason_sl"] not in _rsns_z:
                            _rsns_z.append(str(_bld_z["non_fit_reason_sl"]))
                        _ko_z = str(_zr.get("ko_display") or "").strip()
                        if not _ko_z:
                            _kn_z = str(_zr.get("ko_name") or "").strip()
                            _kc_z = str(_zr.get("ko_code") or "").strip()
                            _ko_z = _kn_z if (_kn_z and _kn_z != "Ni podatka") else (f"K.O. {_kc_z}" if (_kc_z and _kc_z != "Ni podatka") else "Ni podatka")
                        _ko_z_lbl = _ko_z if _ko_z.startswith("K.O.") else f"K.O. {_ko_z}"
                        _z_rows.append(
                            {
                                "Parcelna št. / K.O.": f"{_zr.get('parcel_number', '—')} · {_ko_z_lbl}",
                                "Površina [m²]": round(float(_zr.get("total_area_m2") or 0.0), 0),
                                "Uporabna [m²]": round(float(_zr.get("usable_area_m2") or 0.0), 0),
                                "OPN status": str(_zr.get("legal_status_sl") or "🟢 ZELENA"),
                                "Naklon [°]": round(float(_zr["mean_slope_deg"]), 1) if _zr.get("mean_slope_deg") is not None else None,
                                "Osončenost": round(float(_zr["mean_solar_index"]), 0) if _zr.get("mean_solar_index") is not None else None,
                                "Razlog neizpolnjevanja zahtev": "; ".join(_rsns_z) if _rsns_z else "Izločena po strogem filtru",
                            }
                        )
                    st.markdown(f"##### 🟢 Pravno ZELENE parcele po OPN ({len(_z_recs)}) — razlogi izločitve iz strogega filtra")
                    st.dataframe(pd.DataFrame(_z_rows), use_container_width=True, hide_index=True)

            cur_b_kp = st.session_state.get("spatial_bundle")
            kp_gdf_ai = st.session_state.get("kp_loaded_gdf")
            if cur_b_kp is not None and kp_gdf_ai is not None and not kp_gdf_ai.empty and cr_msg.get("analysis") is not None:
                try:
                    kp_map_ai = build_interactive_cadastral_parcel_map(
                        kp_gdf_ai,
                        cur_b_kp,
                        analysis_res=cr_msg["analysis"],
                        top5_3d_res=cr_msg.get("top5_3d"),
                        mcda_result=st.session_state.get("mcda_result"),
                        opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                        height=440,
                    )
                    components.html(kp_map_ai.get_root().render(), height=455, scrolling=False)
                except Exception:
                    pass
            if st.button("🏡 Odpri parcele v 5. 3D Studio", key=f"chat_kp_ws5_{m_idx}", type="primary"):
                st.session_state["ws5_submode"] = "parcel_compare"
                st.session_state["ws5_submode_pills"] = "parcel_compare"
                st.session_state["_jump_to_ws"] = WORKSPACES[4]
                st.rerun()
        elif msg.get("show_3d") and st.session_state["spatial_bundle"] is not None and st.session_state["model_3d_result"] is not None:
            cur_b = st.session_state["spatial_bundle"]
            cur_mcda = st.session_state["mcda_result"]
            cur_m3d = st.session_state["model_3d_result"]
            cur_3id = st.session_state["model_3d_run_id"] or f"chat_3d_{m_idx}"
            _ai_3d_view = st.pills(
                "Prikaz 3D rezultata",
                options=["3d", "2d"],
                default="3d",
                format_func=lambda v: "🏙️ 3D model" if v == "3d" else "🗺️ 2D karta in sloji",
                key=f"chat_3d_viewmode_{m_idx}",
                label_visibility="collapsed",
            ) or "3d"
            if _ai_3d_view == "2d":
                _act_ck = cur_m3d.get("active_concept", "A")
                _loc_map_ai = build_3d_location_context_map(
                    cur_m3d.get("site_info"),
                    cur_m3d["gen"]["concepts"][_act_ck],
                    cur_b,
                    terrain_radius_m=700,
                    gen_bundle=cur_m3d["gen"],
                )
                components.html(_loc_map_ai.get_root().render(), height=420, scrolling=False)
            else:
                _render_3d_viewer_fragment(
                    cur_b,
                    cur_mcda,
                    cur_m3d["gen"],
                    cur_m3d["eval"],
                    cur_3id,
                    default_concept=cur_m3d.get("active_concept", "A"),
                    widget_prefix=f"chat_3d_{m_idx}",
                    compact=True,
                )
            st.markdown("##### 📊 Primerjava zasnov (A, B, C)")
            st.dataframe(cur_m3d["eval"]["comparison_df"], use_container_width=True, hide_index=True)
            a3_1, a3_2, a3_3, a3_4, a3_5 = st.columns(5)
            with a3_1:
                if st.button("🏆 Top 5 v 3D", key=f"chat_3d_bench_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Primerjaj vseh 5 lokacij v 3D in preveri, ali je lokacija #1 še vedno najboljša"
                    st.rerun()
            with a3_2:
                if st.button("🔍 Topološka kontrola", key=f"chat_3d_topo_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Zaženi topološko kontrolo 3D naselja"
                    st.rerun()
            with a3_3:
                if st.button("🧊 Izvozi CityJSON v2.0", key=f"chat_3d_cj_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Izvozi 3D model v CityJSON v2.0"
                    st.rerun()
            with a3_4:
                gj_b = export_concept_geojson(cur_m3d["gen"], concept_key=cur_m3d.get("active_concept", "A"))
                st.download_button(
                    "💾 GeoJSON",
                    data=gj_b,
                    file_name=f"geonaselje_3d_{get_elaborat_municipality_slug(cur_b)}.geojson",
                    mime="application/geo+json",
                    key=f"dl_3d_gj_{m_idx}",
                    use_container_width=True,
                )
            with a3_5:
                if st.button("🏙️ 5. 3D Studio", key=f"jump_3d_{m_idx}", type="primary", use_container_width=True):
                    st.session_state["_jump_to_ws"] = WORKSPACES[4]
                    st.rerun()
        elif msg.get("show_opn") and st.session_state["spatial_bundle"] is not None and st.session_state["opn_result"] is not None:
            cur_b = st.session_state["spatial_bundle"]
            cur_mcda = st.session_state["mcda_result"]
            cur_opn = st.session_state["opn_result"]
            cur_orid = st.session_state["opn_run_id"] or f"chat_opn_{m_idx}"
            _render_opn_kpi_strip(cur_opn)
            _render_opn_map_fragment(
                cur_b,
                cur_mcda,
                cur_opn,
                cur_orid,
                widget_prefix=f"chat_opn_{m_idx}",
                default_opacity=0.60,
            )
            conc_tbl = pd.DataFrame(
                [
                    {
                        "Razred skladnosti": r["short_sl"],
                        "Površina [ha]": r["area_ha"],
                        "Delež [%]": r["pct_aoi"],
                    }
                    for r in cur_opn["class_rows"]
                ]
            )
            st.dataframe(conc_tbl, use_container_width=True, hide_index=True)
            qb1, qb2, qb3 = st.columns(3)
            with qb1:
                if st.button("🏙️ 3D zasnova", key=f"opn_to_3d_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Izdelaj 3D zasnovo naselja za kandidatno območje #1"
                    st.rerun()
            with qb2:
                png_bytes = render_geonaselje_print_map(
                    cur_b,
                    mcda_result=cur_mcda,
                    opn_result=cur_opn,
                    map_type="opn",
                    fmt="png",
                )
                st.download_button(
                    "🖨️ 300 DPI karta OPN (.png)",
                    data=png_bytes,
                    file_name=f"geonaselje_opn_{get_elaborat_municipality_slug(cur_b)}_300dpi.png",
                    mime="image/png",
                    key=f"dl_opn_png_{m_idx}",
                    use_container_width=True,
                )
            with qb3:
                if st.button("🏛️ Odpri v 4. OPN", key=f"jump_opn_{m_idx}", type="primary", use_container_width=True):
                    st.session_state["_jump_to_ws"] = WORKSPACES[3]
                    st.rerun()
        elif msg.get("show_mcda") and st.session_state["spatial_bundle"] is not None and st.session_state["mcda_result"] is not None:
            cur_b = st.session_state["spatial_bundle"]
            cur_mcda = st.session_state["mcda_result"]
            cur_rid = st.session_state["mcda_run_id"] or f"chat_{m_idx}"
            _render_mcda_kpi_strip(cur_mcda)
            _render_mcda_map_fragment(
                cur_b,
                cur_mcda,
                cur_rid,
                widget_prefix=f"chat_mcda_{m_idx}",
            )
            if cur_mcda.get("candidate_sites"):
                st.markdown("##### 🎯 Najboljša kandidatna območja")
                st.dataframe(
                    _build_candidates_dataframe(cur_mcda["candidate_sites"]),
                    use_container_width=True,
                    hide_index=True,
                )
            mc1, mc2, mc3, mc4, mc5, mc6, mc7 = st.columns([1.0, 1.0, 1.1, 1.25, 1.3, 1.0, 0.95])
            with mc1:
                if st.button("🌲 Brez gozdov", key=f"mcda_noforest_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Ponovi z izključitvijo gozdov"
                    st.rerun()
            with mc2:
                if st.button("📈 Občutljivost", key=f"mcda_sens_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Preveri občutljivost MCDA uteži"
                    st.rerun()
            with mc3:
                if st.button("🏛️ Primerjaj OPN", key=f"mcda_opn_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = "Zdaj primerjaj te rezultate z OPN"
                    st.rerun()
            with mc4:
                _req_u = msg.get("requested_units")
                _req_t = msg.get("requested_typology")
                if _req_u and _req_t:
                    _btn_3d_lbl = f"🏙️ 3D: {_req_u} enot (Tip {_req_t}) na #1"
                    _btn_3d_prompt = f"Izdelaj 3D zasnovo za {_req_u} enot (Zasnova {_req_t}) na kandidatnem območju #1"
                elif _req_u:
                    _btn_3d_lbl = f"🏙️ 3D: {_req_u} enot na #1"
                    _btn_3d_prompt = f"Izdelaj 3D zasnovo za {_req_u} enot na kandidatnem območju #1"
                elif _req_t:
                    _btn_3d_lbl = f"🏙️ 3D (Tip {_req_t}) na #1"
                    _btn_3d_prompt = f"Izdelaj 3D zasnovo (Zasnova {_req_t}) na kandidatnem območju #1"
                else:
                    _btn_3d_lbl = "🏙️ 3D za #1"
                    _btn_3d_prompt = "Izdelaj 3D zasnovo naselja za kandidatno območje #1"
                if st.button(_btn_3d_lbl, key=f"mcda_3d_{m_idx}", use_container_width=True):
                    st.session_state["pending_prompt"] = _btn_3d_prompt
                    st.rerun()
            with mc5:
                if _msg_mode == "compliant":
                    if st.button(
                        "🔍 Prikaži še brez OPN",
                        key=f"mcda_toggle_mode_{m_idx}",
                        help="Ponovi analizo v Načinu 2 (brez omejitev OPN) z uporabo predpomnilnika.",
                        use_container_width=True,
                    ):
                        _trigger_ai_mode_rerun("evaluate_opn", msg)
                else:
                    if st.button(
                        "🏗️ Analiziraj z OPN (Način 1)",
                        key=f"mcda_toggle_mode_{m_idx}",
                        help="Ponovi analizo v Načinu 1 z upoštevanjem uradnega OPN (z uporabo predpomnilnika).",
                        use_container_width=True,
                    ):
                        _trigger_ai_mode_rerun("compliant", msg)
            with mc6:
                mcda_png = render_geonaselje_print_map(
                    cur_b,
                    mcda_result=cur_mcda,
                    map_type="mcda",
                    fmt="png",
                )
                st.download_button(
                    "🖨️ 300 DPI (.png)",
                    data=mcda_png,
                    file_name=f"geonaselje_mcda_{get_elaborat_municipality_slug(cur_b)}_300dpi.png",
                    mime="image/png",
                    key=f"dl_mcda_png_{m_idx}",
                    use_container_width=True,
                )
            with mc7:
                if st.button("⚖️ 3. MCDA", key=f"jump_mcda_{m_idx}", type="primary", use_container_width=True):
                    st.session_state["_jump_to_ws"] = WORKSPACES[2]
                    st.rerun()
        elif msg.get("show_bundle") and st.session_state["spatial_bundle"] is not None:
            cur_b = st.session_state["spatial_bundle"]
            cur_bid = st.session_state["bundle_id"]
            _render_kpi_strip(cur_b)
            _render_interactive_factor_map(
                cur_b,
                cur_bid,
                default_layer=msg.get("focus_layer", "solar_index"),
                widget_prefix=f"chat_map_{m_idx}",
                enable_click_aoi=False,
            )
            _mb1, _mb2 = st.columns([1.4, 2.0])
            with _mb1:
                if _msg_mode == "compliant":
                    if st.button(
                        "🔍 Prikaži še brez OPN",
                        key=f"bundle_toggle_mode_{m_idx}",
                        help="Izvedi analizo primernosti brez omejitev OPN (Način 2) na predpomnjenih slojih.",
                        use_container_width=True,
                    ):
                        _trigger_ai_mode_rerun("evaluate_opn", msg)
                else:
                    if st.button(
                        "🏗️ Analiziraj z OPN (Način 1)",
                        key=f"bundle_toggle_mode_{m_idx}",
                        help="Izvedi analizo primernosti z uradnim OPN (Način 1) na predpomnjenih slojih.",
                        use_container_width=True,
                    ):
                        _trigger_ai_mode_rerun("compliant", msg)

    # Clean up any orphaned trailing user message left by an interrupted Streamlit rerun
    while st.session_state["chat_messages"] and st.session_state["chat_messages"][-1].get("role") == "user":
        st.session_state["chat_messages"].pop()

    # Group conversation history into logical turns: collapse older turns, keep the latest turn fully expanded
    _chat_msgs = st.session_state["chat_messages"]
    _turns: list[tuple[dict[str, Any] | None, dict[str, Any] | None, int]] = []
    _ti = 0
    while _ti < len(_chat_msgs):
        if _chat_msgs[_ti].get("role") == "user":
            _u_m = _chat_msgs[_ti]
            if _ti + 1 < len(_chat_msgs) and _chat_msgs[_ti + 1].get("role") == "assistant":
                _turns.append((_u_m, _chat_msgs[_ti + 1], _ti + 1))
                _ti += 2
            else:
                _turns.append((_u_m, None, _ti))
                _ti += 1
        else:
            _turns.append((None, _chat_msgs[_ti], _ti))
            _ti += 1

    for _t_idx, (_u_msg, _a_msg, _a_idx) in enumerate(_turns):
        _is_latest = (_t_idx == len(_turns) - 1)
        if not _is_latest:
            _q_raw = str((_u_msg or {}).get("content") or "Prejšnje vprašanje").strip().replace("\n", " ")
            _short_q = _q_raw if len(_q_raw) <= 72 else f"{_q_raw[:69]}..."
            with st.expander(f"📜 Starejši odgovor: {_short_q}", expanded=False):
                if _u_msg is not None:
                    st.markdown(f"**Vprašanje:** {_u_msg['content']}")
                    st.divider()
                if _a_msg is not None:
                    _render_ai_assistant_body(_a_msg, _a_idx)
        else:
            if _u_msg is not None:
                with st.chat_message("user"):
                    st.markdown(_u_msg["content"])
            if _a_msg is not None:
                with st.chat_message("assistant"):
                    _render_ai_assistant_body(_a_msg, _a_idx)

    _active_muni_ph = (
        ((st.session_state.get("spatial_bundle") or {}).get("master_grid") or {}).get("municipality_label")
        or "izbrani občini"
    )
    user_input = st.chat_input(
        f"Vprašajte npr.: »Primerjaj katastrske parcele ali izdelaj 3D zasnovo za {_active_muni_ph}« ..."
    )
    prompt_to_run = st.session_state.pop("pending_prompt", None) or user_input

    if prompt_to_run:
        _now_ts = time.monotonic()
        if is_duplicate_consecutive_prompt(
            prompt_to_run,
            messages=st.session_state["chat_messages"],
            last_prompt=str(st.session_state.get("ai_last_submitted_prompt") or ""),
            last_ts=float(st.session_state.get("ai_last_submitted_ts") or 0.0),
            now_ts=_now_ts,
            window_s=3.0,
        ):
            st.toast("Enako vprašanje je bilo ravnokar uspešno obdelano (dvojni klik prezrt).", icon="⚡")
            prompt_to_run = None

    if prompt_to_run:
        # Render user prompt live WITHOUT mutating chat_messages yet so an interrupted rerun
        # (e.g., changing a map layer mid-run) never leaves an orphaned turn or blocks re-running.
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            status_box = st.status("AI Pomočnik analizira zahtevo in preverja predpomnilnik...", expanded=True)
            route: dict[str, Any] = {"action": "chat_qa", "place_name": st.session_state.get("aoi_label", "Slovenija")}
            try:
                route = route_geonaselje_message(
                    prompt_to_run,
                    history=st.session_state["chat_messages"],
                    active_bundle=st.session_state["spatial_bundle"],
                    free_api_key=st.session_state["gemini_api_key_free"] or None,
                    paid_api_key=st.session_state["gemini_api_key_paid"] or None,
                    model=active_model_id,
                )
                if route.get("building_typology") in ("A", "B", "C"):
                    st.session_state["building_typology"] = str(route["building_typology"])
                if route.get("target_units") is not None:
                    st.session_state["ws5_target_units"] = int(route["target_units"])
                if route.get("lod_level") in ("LoD 0", "LoD 1", "LoD 2"):
                    st.session_state["ws5_lod_level"] = str(route["lod_level"])
                _route_typo_note = f" · Tip {route['building_typology']}" if route.get("building_typology") else ""
                _route_units_note = f" · {route['target_units']} enot" if route.get("target_units") else ""
                status_box.write(f"🧭 Usmeritev: **{route['place_name']}** (`{route['action']}`{_route_typo_note}{_route_units_note})")

                exec_res = execute_geonaselje_plan(
                    route,
                    active_bundle=st.session_state["spatial_bundle"],
                    active_mcda=st.session_state["mcda_result"],
                    active_opn=st.session_state["opn_result"],
                    active_model_3d=st.session_state["model_3d_result"],
                    active_sensitivity=st.session_state.get("mcda_sensitivity_result"),
                    active_design_params=SettlementDesignParams(
                        target_units=int(st.session_state.get("ws5_target_units", 40)),
                        max_site_area_ha=float(st.session_state.get("ws5_core_area_ha", 2.5)),
                        floors_override=str(st.session_state.get("ws5_floors_override", "auto")),
                        min_building_spacing_m=float(st.session_state.get("ws5_min_spacing_m", 8.0)),
                        min_boundary_setback_m=float(st.session_state.get("ws5_min_setback_m", 4.0)),
                        parking_per_unit=float(st.session_state.get("ws5_parking_per_unit", 1.5)),
                        underground_parking_for_blocks=bool(st.session_state.get("ws5_underground_parking_c", True)),
                        min_green_pct=float(st.session_state.get("ws5_min_green_pct", 35)),
                        pad_strategy=str(st.session_state.get("ws5_pad_strategy", "balanced")),
                    ),
                    active_lod_level=str(st.session_state.get("ws5_lod_level", "LoD 2")),
                    active_parcels=st.session_state.get("pa_parcels_list"),
                    active_parcel_result=st.session_state.get("pa_last_result"),
                    active_unit_assumptions=st.session_state.get("pa_unit_assumptions"),
                    active_kp_gdf=st.session_state.get("kp_loaded_gdf"),
                    active_kp_source_label=str(st.session_state.get("kp_source_label") or ""),
                    active_kp_analysis=st.session_state.get("kp_analysis_res"),
                    opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                    uploaded_files=uploaded_files,
                    default_radius_m=float(st.session_state["aoi_radius_m"]),
                    default_resolution_m=float(st.session_state["aoi_resolution_m"]),
                    app_mode=str(st.session_state.get("app_mode", "compliant")),
                    building_typology=str(st.session_state.get("building_typology", "A")),
                    progress_cb=lambda _pct, txt: status_box.write(f"⚙️ {txt}"),
                )

                # Explicit cache vs fresh fetch status feedback
                if exec_res.get("loaded_new"):
                    status_box.write("🌐 Sveže naloženi prostorski sloji (D96/TM) sinhronizirani z vsemi zavihki.")
                elif exec_res.get("reused_cache"):
                    _ch_lbl = ", ".join(exec_res.get("cache_hits") or ["prostorski podatki"])
                    status_box.write(f"⚡ Uporabljen predpomnilnik ({_ch_lbl}) — brez ponovnega prenosa slojev.")

                # FULL STATE SYNC: immediately propagate AI results to shared session state for Workspaces 1-5
                if exec_res.get("bundle") is not None and exec_res.get("loaded_new"):
                    st.session_state["spatial_bundle"] = exec_res["bundle"]
                    st.session_state["bundle_id"] = uuid.uuid4().hex[:10]
                    st.session_state["overlay_cache"] = {}
                    st.session_state["_model_3d_cache"] = {}
                    st.session_state["_elaborat_pdf_cache"] = {}
                    mg_new = exec_res["bundle"]["master_grid"]
                    st.session_state["aoi_lat"] = mg_new["center_lat"]
                    st.session_state["aoi_lon"] = mg_new["center_lon"]
                    st.session_state["aoi_label"] = mg_new["municipality_label"]
                    st.session_state["aoi_municipality_key"] = mg_new["municipality_key"]
                    st.session_state["aoi_boundary_mode"] = (
                        "municipality" if mg_new.get("is_full_municipality") else "radius"
                    )
                    if exec_res.get("municipality_boundary") is not None:
                        st.session_state["aoi_municipality_boundary"] = exec_res["municipality_boundary"]
                    elif not mg_new.get("is_full_municipality"):
                        st.session_state["aoi_municipality_boundary"] = None
                    # Sync sidebar area radio & boundary mode on next rerun so sidebar matches active AI analysis
                    mkey_new = mg_new.get("municipality_key")
                    if mkey_new == "sempeter_vrtojba":
                        st.session_state["_sync_sidebar_area_mode"] = "🏆 Šempeter–Vrtojba (Visoka podrobnost)"
                    elif mkey_new == "ravne_na_koroskem":
                        st.session_state["_sync_sidebar_area_mode"] = "🏆 Ravne na Koroškem (Visoka podrobnost)"
                    else:
                        st.session_state["_sync_sidebar_area_mode"] = "🇸🇮 Druga občina / kraj v Sloveniji"
                    st.session_state["_sync_sidebar_boundary_mode"] = (
                        "municipality" if mg_new.get("is_full_municipality") else "radius"
                    )
                    # Clear stale downstream results from previous municipality before writing new ones
                    st.session_state["mcda_result"] = None
                    st.session_state["opn_result"] = None
                    st.session_state["model_3d_result"] = None
                    st.session_state["permissibility_result"] = None
                    st.session_state["mcda_sensitivity_result"] = None
                    st.session_state["active_topology_report"] = None

                if exec_res.get("building_typology") in ("A", "B", "C"):
                    st.session_state["building_typology"] = str(exec_res["building_typology"])
                if exec_res.get("target_units") is not None:
                    st.session_state["ws5_target_units"] = int(exec_res["target_units"])

                if exec_res.get("mcda_result") is not None and (
                    exec_res.get("ran_mcda") or st.session_state.get("mcda_result") is None or exec_res.get("loaded_new")
                ):
                    _sync_mcda_state_from_result(exec_res["mcda_result"])
                    _perm_new = exec_res.get("permissibility_result") or exec_res["mcda_result"].get("permissibility_result")
                    if _perm_new is not None:
                        st.session_state["permissibility_result"] = _perm_new

                if exec_res.get("ran_sensitivity") and exec_res.get("sensitivity_result") is not None:
                    st.session_state["mcda_sensitivity_result"] = exec_res["sensitivity_result"]

                if exec_res.get("opn_result") is not None and (
                    exec_res.get("ran_opn") or st.session_state.get("opn_result") is None
                ):
                    st.session_state["opn_result"] = exec_res["opn_result"]
                    st.session_state["opn_run_id"] = uuid.uuid4().hex[:10]

                if exec_res.get("model_3d_result") is not None and (
                    exec_res.get("ran_model_3d") or exec_res.get("ran_topology") or st.session_state.get("model_3d_result") is None
                ):
                    st.session_state["model_3d_result"] = exec_res["model_3d_result"]
                    if exec_res.get("ran_model_3d") or not st.session_state.get("model_3d_run_id"):
                        st.session_state["model_3d_run_id"] = uuid.uuid4().hex[:10]
                    if exec_res["model_3d_result"].get("site_info"):
                        st.session_state["selected_candidate_site"] = exec_res["model_3d_result"]["site_info"]
                    if exec_res["model_3d_result"].get("lod_level"):
                        st.session_state["ws5_lod_level"] = str(exec_res["model_3d_result"]["lod_level"])
                    if exec_res["model_3d_result"].get("topology_report"):
                        st.session_state["active_topology_report"] = exec_res["model_3d_result"]["topology_report"]

                if exec_res.get("topology_result") is not None:
                    st.session_state["active_topology_report"] = exec_res["topology_result"]

                if exec_res.get("ran_benchmark") and exec_res.get("benchmark_result") is not None:
                    st.session_state.setdefault("_benchmark_top5_cache", {})["ai_latest"] = exec_res["benchmark_result"]

                if exec_res.get("ran_parcel_compare") and isinstance(exec_res.get("parcel_result"), dict) and exec_res["parcel_result"].get("comparison"):
                    st.session_state["pa_last_result"] = exec_res["parcel_result"]["comparison"]

                if exec_res.get("ran_cadastral"):
                    if exec_res.get("kp_loaded_gdf") is not None and not getattr(exec_res["kp_loaded_gdf"], "empty", True):
                        st.session_state["kp_loaded_gdf"] = exec_res["kp_loaded_gdf"]
                        st.session_state["kp_source_label"] = str(exec_res.get("kp_source_label") or "GURS KN")
                        st.session_state["kp_bundle_id"] = st.session_state.get("bundle_id")
                    if exec_res.get("kp_analysis_res") is not None:
                        st.session_state["kp_analysis_res"] = exec_res["kp_analysis_res"]
                    if exec_res.get("kp_top5_3d_res") is not None:
                        st.session_state["kp_top5_3d_res"] = exec_res["kp_top5_3d_res"]

                # Concise follow-up detection: omit repeated geographic context & long boilerplate on follow-ups
                _active_b_now = exec_res.get("bundle") or st.session_state.get("spatial_bundle")
                _cur_muni_slug = (
                    slugify_municipality_name((_active_b_now.get("master_grid") or {}).get("municipality_label", ""))
                    if isinstance(_active_b_now, dict)
                    else ""
                )
                _is_followup_turn = bool(
                    (not exec_res.get("loaded_new"))
                    and _cur_muni_slug
                    and st.session_state.get("ai_intro_shown_muni") == _cur_muni_slug
                    and len(st.session_state["chat_messages"]) >= 2
                )

                reply = generate_geonaselje_reply(
                    prompt_to_run,
                    route,
                    bundle=exec_res["bundle"],
                    mcda_result=exec_res.get("mcda_result"),
                    opn_result=exec_res.get("opn_result"),
                    model_3d_result=exec_res.get("model_3d_result"),
                    sensitivity_result=exec_res.get("sensitivity_result"),
                    benchmark_result=exec_res.get("benchmark_result"),
                    topology_result=exec_res.get("topology_result"),
                    parcel_result=exec_res.get("parcel_result"),
                    cadastral_result=exec_res.get("cadastral_result"),
                    cityjson_export=exec_res.get("cityjson_export"),
                    module_note=exec_res.get("module_note", ""),
                    app_mode=str(st.session_state.get("app_mode", "compliant")),
                    blocked_by_mode1=bool(exec_res.get("blocked_by_mode1")),
                    is_followup=_is_followup_turn,
                    history=st.session_state["chat_messages"],
                    free_api_key=st.session_state["gemini_api_key_free"] or None,
                    paid_api_key=st.session_state["gemini_api_key_paid"] or None,
                    model=active_model_id,
                )
                if _cur_muni_slug:
                    st.session_state["ai_intro_shown_muni"] = _cur_muni_slug
                _done_lbl = (
                    "Analiza zaključena (⚡ uporabljen predpomnilnik)."
                    if exec_res.get("reused_cache") and not exec_res.get("loaded_new")
                    else "Analiza zaključena (🌐 sveži sloji sinhronizirani z zavihki 1–5)."
                )
                status_box.update(label=_done_lbl, state="complete", expanded=False)
            except Exception as exc:
                status_box.update(label="Napaka med obdelavo", state="error", expanded=True)
                err_detail = f"{type(exc).__name__}: {exc}"
                st.error(f"Prišlo je do napake pri izvedbi analize ({err_detail})")
                reply = {
                    "reply_md": (
                        f"Analize ni bilo mogoče zaključiti (**tehnični razlog:** `{err_detail}`). "
                        "Preverite povezavo ali poskusite znova."
                    ),
                    "used_model": "Lokalni analizator",
                    "api_tier": None,
                    "failover_note": "",
                    "focus_layer": "solar_index",
                }
                exec_res = {"bundle": st.session_state["spatial_bundle"], "ran_mcda": False, "ran_opn": False, "ran_model_3d": False, "ran_sensitivity": False, "ran_benchmark": False, "ran_topology": False, "ran_cadastral": False, "cadastral_result": None, "cityjson_export": None, "map_export": None, "cache_hits": [], "reused_cache": False, "action": "chat_qa"}

            _reply_md_clean = str((reply or {}).get("reply_md") or "").strip()
            if not _reply_md_clean:
                _reply_md_clean = (
                    f"Analiza za **{route.get('place_name', 'izbrano območje')}** (`{exec_res.get('action', 'chat_qa')}`) "
                    "je zaključena; podrobni kartografski in tabelarični rezultati so prikazani spodaj."
                )

            show_bundle = exec_res.get("bundle") is not None and exec_res.get("action") != "ask_clarification"
            show_mcda = bool(exec_res.get("ran_mcda") and exec_res.get("mcda_result") is not None)
            show_opn = bool(exec_res.get("ran_opn") and exec_res.get("opn_result") is not None)
            show_3d = bool(exec_res.get("ran_model_3d") and exec_res.get("model_3d_result") is not None)
            # Atomic commit of BOTH user prompt and completed assistant reply so latest turn ALWAYS renders expanded
            st.session_state["chat_messages"].append({"role": "user", "content": prompt_to_run})
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": _reply_md_clean,
                    "action": exec_res.get("action", "chat_qa"),
                    "used_model": reply.get("used_model"),
                    "api_tier": reply.get("api_tier"),
                    "failover_note": reply.get("failover_note", ""),
                    "cache_hits": list(exec_res.get("cache_hits") or []),
                    "focus_layer": reply.get("focus_layer", "solar_index"),
                    "map_export": exec_res.get("map_export"),
                    "cityjson_export": exec_res.get("cityjson_export"),
                    "sensitivity_result": exec_res.get("sensitivity_result") if exec_res.get("ran_sensitivity") else None,
                    "benchmark_result": exec_res.get("benchmark_result") if exec_res.get("ran_benchmark") else None,
                    "cadastral_result": exec_res.get("cadastral_result") if exec_res.get("ran_cadastral") else None,
                    "requested_typology": exec_res.get("building_typology") or route.get("building_typology"),
                    "requested_units": exec_res.get("target_units") or route.get("target_units"),
                    "app_mode": str(exec_res.get("app_mode") or st.session_state.get("app_mode", "compliant")),
                    "place_name": str(route.get("place_name") or st.session_state.get("aoi_label") or ""),
                    "blocked_by_mode1": bool(exec_res.get("blocked_by_mode1")),
                    "show_bundle": show_bundle,
                    "show_mcda": show_mcda,
                    "show_opn": show_opn,
                    "show_3d": show_3d,
                }
            )
            st.session_state["ai_last_submitted_prompt"] = prompt_to_run
            st.session_state["ai_last_submitted_ts"] = time.monotonic()
            st.rerun()

# ---------------------------------------------------------------------------
# WORKSPACE 2: 🗺️ 2. Podatki in Dejavniki
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[1]:
    _render_active_mode_badge("Pregled prostorskih dejavnikov, pravnih režimov in izvora podatkov v D96/TM.")
    _render_methodology_popover("ws2_relief")
    bundle = st.session_state["spatial_bundle"]
    bundle_id = st.session_state["bundle_id"]

    if bundle is None:
        st.markdown(
            """
            <div class="gn-card">
              <h3>🗺️ Izbira lokacije v Sloveniji in nalaganje prostorskih dejavnikov</h3>
              <p style="color:#475569;font-size:0.92rem;margin-bottom:0;">
                Kliknite kjerkoli na spodnjem zemljevidu Slovenije za določitev središča analize
                ali uporabite gumb <strong>🚀 Naloži prostorske podatke (D96/TM)</strong> v levem meniju.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pick_map = folium.Map(
            location=[float(st.session_state["aoi_lat"]), float(st.session_state["aoi_lon"])],
            zoom_start=9,
            tiles="OpenStreetMap",
            control_scale=True,
            scroll_wheel_zoom=True,
            height="470px",
        )
        folium.Marker(
            [float(st.session_state["aoi_lat"]), float(st.session_state["aoi_lon"])],
            tooltip=f"Izbrano središče: {st.session_state['aoi_label']}",
            icon=folium.Icon(color="cadetblue", icon="home"),
        ).add_to(pick_map)
        for prof in MUNICIPALITY_PROFILES.values():
            folium.CircleMarker(
                [prof["lat"], prof["lon"]],
                radius=7,
                color="#0F766E",
                fill=True,
                fill_color="#14B8A6",
                fill_opacity=0.85,
                tooltip=f"🏆 {prof['name']} (Visoka podrobnost)",
            ).add_to(pick_map)

        clicked = st_folium(
            pick_map,
            height=470,
            use_container_width=True,
            returned_objects=["last_clicked"],
            key="slovenia_aoi_picker",
        )
        if clicked and clicked.get("last_clicked"):
            clat = float(clicked["last_clicked"]["lat"])
            clon = float(clicked["last_clicked"]["lng"])
            mkey = detect_municipality_by_coords(clat, clon)
            clabel = MUNICIPALITY_PROFILES[mkey]["name"] if mkey else f"Izbrana točka ({clat:.4f}° N, {clon:.4f}° E)"
            st.info(f"Izbrana točka na zemljevidu: **{clabel}** (`{clat:.4f}° N, {clon:.4f}° E`)")
            if st.button("🚀 Naloži prostorske podatke za kliknjeno točko", type="primary"):
                _trigger_load_spatial_bundle(
                    lat=clat,
                    lon=clon,
                    radius_m=int(st.session_state["aoi_radius_m"]),
                    resolution_m=int(st.session_state["aoi_resolution_m"]),
                    municipality_key=mkey,
                    place_label=clabel,
                    uploaded_files=uploaded_files,
                )
                st.rerun()
    else:
        _render_data_provenance_strip(bundle)
        _render_kpi_strip(bundle)
        st.caption(
            "Kliknite na zemljevid, če želite premakniti središče analize na drugo lokacijo v Sloveniji, "
            "ali preklapljajte med vsemi izračunanimi prostorskimi dejavniki v D96/TM."
        )
        map_ret = _render_interactive_factor_map(
            bundle,
            bundle_id,
            default_layer=st.session_state["explorer_layer"],
            widget_prefix="explorer",
            enable_click_aoi=True,
        )
        if map_ret and map_ret.get("last_clicked"):
            clat = float(map_ret["last_clicked"]["lat"])
            clon = float(map_ret["last_clicked"]["lng"])
            mkey = detect_municipality_by_coords(clat, clon)
            clabel = MUNICIPALITY_PROFILES[mkey]["name"] if mkey else f"Točka ({clat:.4f}° N, {clon:.4f}° E)"
            col_a, col_b = st.columns([3, 1.3])
            with col_a:
                st.caption(f"Kliknjena lokacija: **{clabel}** (`{clat:.4f}° N, {clon:.4f}° E`)")
            with col_b:
                if st.button("📍 Premakni in naloži sem", use_container_width=True):
                    _trigger_load_spatial_bundle(
                        lat=clat,
                        lon=clon,
                        radius_m=int(st.session_state["aoi_radius_m"]),
                        resolution_m=int(st.session_state["aoi_resolution_m"]),
                        municipality_key=mkey,
                        place_label=clabel,
                        uploaded_files=uploaded_files,
                    )
                    st.rerun()

        st.markdown("#### Izvor in kakovost podatkov (Data Provenance)")
        prov_df = pd.DataFrame(bundle["provenance"])
        st.dataframe(prov_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# WORKSPACE 3: ⚖️ 3. Večkriterijska analiza (MCDA) — Live Interactive Studio
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[2]:
    if active_bundle is None:
        st.markdown(
            f"""
            <div class="gn-card">
              <h3>⚖️ Večkriterijska analiza primernosti prostora (MCDA)</h3>
              <p style="color:#475569;font-size:0.93rem;margin-bottom:0.2rem;">
                Za izračun primernosti prostora v <strong>D96/TM (EPSG:3794)</strong> in iskanje najboljših
                kandidatnih lokacij najprej naložite prostorske podatke za izbrano občino
                (<strong>{st.session_state['aoi_label']}</strong>).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Naloži podatke za trenutno občino in zaženi MCDA", type="primary"):
            _p_d96 = None
            _p_wgs = None
            _res_m = int(st.session_state["aoi_resolution_m"])
            _lbl = str(st.session_state["aoi_label"])
            _lat = float(st.session_state["aoi_lat"])
            _lon = float(st.session_state["aoi_lon"])
            _mkey = st.session_state["aoi_municipality_key"]
            if st.session_state.get("aoi_boundary_mode") == "municipality":
                _mb = _get_municipality_boundary_cached_in_session(_lbl)
                if _mb is not None:
                    st.session_state["aoi_municipality_boundary"] = _mb
                    _p_d96 = _mb["polygon_d96"]
                    _p_wgs = _mb["polygon_wgs84"]
                    _res_m = int(_mb["recommended_res_m"])
                    _lbl = str(_mb["name"])
                    _lat = float(_mb["centroid_wgs84"][0])
                    _lon = float(_mb["centroid_wgs84"][1])
                    _mkey = _mb.get("municipality_key") or _mkey
            _trigger_load_spatial_bundle(
                lat=_lat,
                lon=_lon,
                radius_m=int(st.session_state["aoi_radius_m"]),
                resolution_m=_res_m,
                municipality_key=_mkey,
                place_label=_lbl,
                uploaded_files=uploaded_files,
                aoi_polygon_d96=_p_d96,
                aoi_polygon_wgs84=_p_wgs,
            )
            st.rerun()
    else:
        _render_mcda_workspace_studio(active_bundle)

# ---------------------------------------------------------------------------
# WORKSPACE 4: 🏛️ 4. Primerjava z OPN — Live Interactive Studio
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[3]:
    if active_bundle is None or st.session_state["mcda_result"] is None:
        st.markdown(
            f"""
            <div class="gn-card">
              <h3>🏛️ Primerjava primernosti prostora z občinskim prostorskim načrtom (OPN)</h3>
              <p style="color:#475569;font-size:0.93rem;margin-bottom:0.2rem;">
                Za izračun 4-razredne matrike skladnosti, neizkoriščenih potencialov, konfliktov in izvoz
                300 DPI kart v <strong>D96/TM (EPSG:3794)</strong> zaženite prostorsko analizo in MCDA za
                <strong>{st.session_state['aoi_label']}</strong>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Zaženi prostorsko analizo + MCDA + primerjavo z OPN", type="primary"):
            if active_bundle is None:
                _trigger_load_spatial_bundle(
                    lat=float(st.session_state["aoi_lat"]),
                    lon=float(st.session_state["aoi_lon"]),
                    radius_m=int(st.session_state["aoi_radius_m"]),
                    resolution_m=int(st.session_state["aoi_resolution_m"]),
                    municipality_key=st.session_state["aoi_municipality_key"],
                    place_label=str(st.session_state["aoi_label"]),
                    uploaded_files=uploaded_files,
                )
            cur_b = st.session_state["spatial_bundle"]
            if cur_b is not None:
                mcda_auto = run_mcda_analysis(
                    cur_b,
                    mode=str(st.session_state.get("app_mode", "compliant")),
                    building_typology=str(st.session_state.get("building_typology", "A")),
                    opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                )
                _sync_mcda_state_from_result(mcda_auto)
                if mcda_auto.get("permissibility_result") is not None:
                    st.session_state["permissibility_result"] = mcda_auto["permissibility_result"]
            st.rerun()
    else:
        _render_opn_workspace_studio(active_bundle, st.session_state["mcda_result"])

# ---------------------------------------------------------------------------
# WORKSPACE 5: 🏙️ 5. 3D Zasnova naselja — Live Interactive 3D Studio
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[4]:
    if active_bundle is None:
        st.markdown(
            f"""
            <div class="gn-card">
              <h3>🏙️ Interaktivna 3D zasnova stanovanjskega naselja in primerjava parcel</h3>
              <p style="color:#475569;font-size:0.93rem;margin-bottom:0.2rem;">
                Za generiranje 3D zasnov naselja (hiše, vrstne hiše, vila bloki) ali 2D-vs-3D primerjavo
                konkretnih parcel v <strong>D96/TM (EPSG:3794)</strong> zaženite prostorsko analizo in MCDA
                za <strong>{st.session_state['aoi_label']}</strong>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Zaženi prostorsko analizo + MCDA in odpri 3D zasnovo", type="primary"):
            _trigger_load_spatial_bundle(
                lat=float(st.session_state["aoi_lat"]),
                lon=float(st.session_state["aoi_lon"]),
                radius_m=int(st.session_state["aoi_radius_m"]),
                resolution_m=int(st.session_state["aoi_resolution_m"]),
                municipality_key=st.session_state["aoi_municipality_key"],
                place_label=str(st.session_state["aoi_label"]),
                uploaded_files=uploaded_files,
            )
            cur_b = st.session_state["spatial_bundle"]
            if cur_b is not None:
                mcda_auto = run_mcda_analysis(
                    cur_b,
                    mode=str(st.session_state.get("app_mode", "compliant")),
                    building_typology=str(st.session_state.get("building_typology", "A")),
                    opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                )
                _sync_mcda_state_from_result(mcda_auto)
                if mcda_auto.get("permissibility_result") is not None:
                    st.session_state["permissibility_result"] = mcda_auto["permissibility_result"]
            st.rerun()
    else:
        sub_opts = ["settlement", "parcel_compare"]
        cur_sub = str(st.session_state.get("ws5_submode", "settlement"))
        if cur_sub not in sub_opts:
            cur_sub = "settlement"
        sel_sub = st.pills(
            "Način 3D delovnega okolja",
            options=sub_opts,
            default=cur_sub,
            format_func=lambda s: (
                "🏘️ 3D zasnova naselja (A / B / C)"
                if s == "settlement"
                else "🏡 Primerjava parcel (8 kriterijev · stroški · 2D vs. 3D)"
            ),
            key="ws5_submode_pills",
        ) or cur_sub
        st.session_state["ws5_submode"] = sel_sub

        if sel_sub == "parcel_compare":
            _render_parcel_comparison_studio(
                active_bundle,
                st.session_state.get("mcda_result"),
            )
        elif st.session_state["mcda_result"] is None:
            st.markdown(
                f"""
                <div class="gn-card">
                  <h3>🏙️ Interaktivna 3D zasnova stanovanjskega naselja</h3>
                  <p style="color:#475569;font-size:0.93rem;margin-bottom:0.2rem;">
                    Za generiranje 3D zasnov naselja najprej zaženite MCDA analizo za <strong>{st.session_state['aoi_label']}</strong>
                    (ali pa zgoraj izberite <strong>Primerjava parcel</strong> za neposredno primerjavo narisanih/uvoženih parcel).
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("🚀 Zaženi MCDA in odpri 3D zasnovo", type="primary", key="ws5_btn_run_mcda_only"):
                mcda_auto = run_mcda_analysis(
                    active_bundle,
                    mode=str(st.session_state.get("app_mode", "compliant")),
                    building_typology=str(st.session_state.get("building_typology", "A")),
                    opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                )
                _sync_mcda_state_from_result(mcda_auto)
                if mcda_auto.get("permissibility_result") is not None:
                    st.session_state["permissibility_result"] = mcda_auto["permissibility_result"]
                st.rerun()
        else:
            _render_workspace_5_studio(
                active_bundle,
                st.session_state["mcda_result"],
                st.session_state.get("opn_result"),
            )
