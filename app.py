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

import uuid
from typing import Any

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

from ai_pomocnik import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_OPTIONS,
    execute_geonaselje_plan,
    format_model_tier_badge,
    generate_geonaselje_reply,
    get_gemini_api_keys,
    resolve_gemini_model_id,
    route_geonaselje_message,
)
from geodezija_crs import export_to_geotiff_bytes
from map_overlay import (
    build_horizontal_colorbar_html,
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
    SUITABILITY_CLASS_RGBA_MAP,
    SUITABILITY_CLASSES,
    normalize_weights,
    run_mcda_analysis,
)
from model_3d import (
    CONCEPT_SPECS,
    SEASON_SPECS,
    build_full_technical_report_md,
    build_plotly_3d_terrain_scene,
    build_pydeck_3d_scene,
    evaluate_settlement_concepts,
    export_concept_geojson,
    generate_settlement_concepts,
)
from opn_primerjava import (
    CONCORDANCE_CLASSES,
    CONCORDANCE_RGBA_MAP,
    render_geonaselje_print_map,
    run_opn_comparison,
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
    geocode_slovenia_place,
    load_all_spatial_factors,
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
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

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
        "opn_threshold": 65.0,
        "opn_include_cu": True,
        "opn_opacity": 0.60,
        # Part 4: 3D Settlement Modeling state
        "model_3d_result": None,
        "model_3d_run_id": None,
    }
    for k in CRITERIA_KEYS:
        defaults[f"mcda_w_{k}"] = int(round(DEFAULT_WEIGHTS[k]))
    for ck, cv in DEFAULT_CONSTRAINTS.items():
        defaults[f"mcda_c_{ck}"] = cv

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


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


_init_session_state()

if "_jump_to_ws" in st.session_state:
    _target_ws = st.session_state.pop("_jump_to_ws")
    if _target_ws in WORKSPACES:
        st.session_state["active_ws_pills"] = _target_ws
        st.session_state["active_workspace"] = _target_ws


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
        uri, bounds = raster_to_map_overlay_png(
            da,
            src_epsg="EPSG:3794",
            is_rgb=False,
            cmap_name=str(spec["cmap"]),
            vmin=vmin,
            vmax=vmax,
            max_width=1400,
            transparent_below=transp_thr,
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
        <div class="gn-kpi-value">{stats['osm_buildings']} / {stats['osm_services']}</div>
        <div class="gn-kpi-sub">Ceste: {stats['osm_roads']} odsekov</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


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

    c1, c2, c3 = st.columns([2.2, 1.3, 1.0])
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
    with c3:
        basemap = st.selectbox(
            "Podlaga",
            options=["satellite", "topo", "osm"],
            format_func=lambda x: {"satellite": "Satelit", "topo": "Topografska", "osm": "OpenStreetMap"}[x],
            key=f"{widget_prefix}_bm_{bundle_id}",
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
        basemap_mode=basemap,
        overlay_layers=overlays,
        aoi_bbox_4326=mg["bbox_4326"],
        aoi_bbox_3794=mg["bbox_3794"],
        aoi_metric_crs="EPSG:3794",
        aoi_outline_label=f"Območje analize ({mg['municipality_label']}, D96/TM)",
        height=470,
        lang="sl",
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

    if enable_click_aoi:
        map_ret = st_folium(
            fmap,
            height=480,
            width=None,
            use_container_width=True,
            returned_objects=["last_clicked"],
            key=f"{widget_prefix}_folium_{bundle_id}_{selected_layer}_{basemap}",
        )
    else:
        components.html(fmap.get_root().render(), height=480, scrolling=False)
        map_ret = None

    spec = SPATIAL_LAYER_SPECS[selected_layer]
    if spec.get("discrete"):
        _render_worldcover_legend()
    elif not spec.get("is_rgb"):
        cbar_html = build_horizontal_colorbar_html(
            cmap_name=str(spec["cmap"]),
            vmin=vmin,
            vmax=vmax,
            label=spec["label"],
            units=spec["unit"],
        )
        st.markdown(cbar_html, unsafe_allow_html=True)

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
                "Površina [ha]": c["area_ha"],
                "Ocena (0–100)": c["mean_score"],
                "Naklon [°]": c["mean_slope_deg"] if c["mean_slope_deg"] is not None else "-",
                "Osončenost": c["mean_solar_index"] if c["mean_solar_index"] is not None else "-",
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


@st.fragment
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

    m1, m2, m3 = st.columns([2.2, 1.3, 1.0])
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
    with m3:
        basemap = st.selectbox(
            "Podlaga",
            options=["satellite", "topo", "osm"],
            format_func=lambda x: {"satellite": "Satelit", "topo": "Topografska", "osm": "OpenStreetMap"}[x],
            key=f"{widget_prefix}_bm_{run_id}",
        )

    cache: dict[str, Any] = st.session_state["overlay_cache"]
    ckey = f"mcda:{run_id}:{sel_layer}"
    if ckey in cache:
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
            uri, bounds = raster_to_map_overlay_png(
                mcda_res["criteria"][crit_k],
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
        basemap_mode=basemap,
        overlay_layers=overlays,
        aoi_bbox_4326=mg["bbox_4326"],
        aoi_bbox_3794=mg["bbox_3794"],
        aoi_metric_crs="EPSG:3794",
        aoi_outline_label=f"Območje MCDA ({mg['municipality_label']}, D96/TM)",
        height=470,
        lang="sl",
    )

    # Top-5 Candidate Sites outlines + crisp numbered pins
    candidates = mcda_res.get("candidate_sites") or []
    if candidates:
        fg_cands = folium.FeatureGroup(name="🎯 Top kandidatna območja (#1–#5)", show=True)
        for c in candidates:
            clat, clon = c["centroid_wgs84"]
            tip = (
                f"<b>{c['label']}</b><br>"
                f"Površina: {c['area_ha']:.2f} ha<br>"
                f"Ocena: {c['mean_score']:.1f} / 100<br>"
                f"Naklon: {c['mean_slope_deg']}° · Osonč.: {c['mean_solar_index']}/100"
            )
            if c.get("polygon_wgs84"):
                folium.GeoJson(
                    {"type": "Feature", "geometry": c["polygon_wgs84"], "properties": {"label": c["label"]}},
                    style_function=lambda _feat: {
                        "color": "#0F766E",
                        "weight": 2.6,
                        "fillColor": "#14B8A6",
                        "fillOpacity": 0.16,
                    },
                    tooltip=tip,
                ).add_to(fg_cands)

            pin_html = (
                f"<div style='background:#0F766E;color:#FFFFFF;border:2px solid #FFFFFF;"
                f"border-radius:999px;width:28px;height:28px;line-height:24px;text-align:center;"
                f"font-weight:700;font-size:12px;box-shadow:0 2px 6px rgba(15,23,42,0.35);'>#{c['rank']}</div>"
            )
            folium.Marker(
                location=[clat, clon],
                icon=folium.DivIcon(html=pin_html, icon_size=(28, 28), icon_anchor=(14, 14)),
                tooltip=tip,
            ).add_to(fg_cands)
        fg_cands.add_to(fmap)

    components.html(fmap.get_root().render(), height=480, scrolling=False)

    if sel_layer == "suitability_class":
        _render_mcda_class_legend()
    elif sel_layer == "exclusion_mask":
        st.markdown(
            "<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:7px 12px;margin-top:4px;font-size:12px;color:#334155;'>"
            "<span style='display:inline-block;width:12px;height:12px;background:#E11D48;border-radius:3px;margin-right:6px;vertical-align:middle;'></span>"
            "Izključeno območje (trda omejitev — gradnja ni dopustna)</div>",
            unsafe_allow_html=True,
        )
    else:
        cmap = "YlGnBu" if sel_layer == "suitability_score" else "RdYlGn"
        st.markdown(
            build_horizontal_colorbar_html(
                cmap_name=cmap,
                vmin=0.0,
                vmax=100.0,
                title=choice_labels[sel_layer],
                unit="točk",
            ),
            unsafe_allow_html=True,
        )


@st.fragment
def _render_mcda_workspace_studio(bundle: dict[str, Any]) -> None:
    """Instant, @st.fragment-powered MCDA Studio in Workspace 3 (recomputes < 0.2 s)."""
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
        # First read current values to display live normalized %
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
            c_b = st.checkbox("Obstoječe stavbe in pozidava", key="mcda_c_exclude_existing_buildings")
            c_w = st.checkbox("Vodotoki (+15 m priobalni pas)", key="mcda_c_exclude_water")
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
            min_value=0.5,
            max_value=5.0,
            step=0.5,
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

    mcda_res = run_mcda_analysis(
        bundle,
        weights=raw_weights,
        constraints=constraints,
        min_area_ha=float(min_area_ha),
        min_score=70.0,
        top_n=5,
        preset_key=st.session_state["mcda_preset_key"],
    )
    run_sig = f"{st.session_state['bundle_id']}_{hash((tuple(round(v, 1) for v in raw_weights.values()), tuple(constraints.items()), round(float(min_area_ha), 2))) & 0xFFFFFF:x}"
    st.session_state["mcda_result"] = mcda_res
    st.session_state["mcda_run_id"] = run_sig

    with col_vis:
        _render_mcda_kpi_strip(mcda_res)
        _render_mcda_map_fragment(bundle, mcda_res, run_sig, widget_prefix="ws3_mcda")

        st.markdown("#### 🎯 Najboljša kandidatna območja (Top 5)")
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
            st.warning("Nobeno povezano območje ne dosega minimalne površine. Znižajte prag površine ali prilagodite omejitve.")

        _render_mcda_charts(mcda_res)

        exp1, exp2 = st.columns(2)
        with exp1:
            try:
                tif_bytes = export_to_geotiff_bytes(mcda_res["suitability_score"])
                st.download_button(
                    "💾 Prenesi karto primernosti kot GeoTIFF (D96/TM)",
                    data=tif_bytes,
                    file_name=f"geonaselje_mcda_{bundle['master_grid']['municipality_key'] or 'slovenija'}_d96tm.tif",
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
                file_name=f"geonaselje_kandidati_{bundle['master_grid']['municipality_key'] or 'slovenija'}.csv",
                mime="text/csv",
                disabled=not bool(candidates),
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Part 3: OPN Concordance Visuals & Interactive Workspace 4 Studio
# ---------------------------------------------------------------------------
def _render_opn_kpi_strip(opn_res: dict[str, Any]) -> None:
    m = opn_res["metrics"]
    html = f"""
    <div class="gn-kpi-grid">
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Skladnost OPN</div>
        <div class="gn-kpi-value" style="color:#0F766E;">{m['opn_validated_pct']:.1f} %</div>
        <div class="gn-kpi-sub">Model potrjuje OPN ({m['opn_residential_ha']:.1f} ha)</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Skladno (OPN + Model)</div>
        <div class="gn-kpi-value">{m['concordant_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">Pokritost modela: {m['model_covered_by_opn_pct']:.1f} %</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Neizkoriščen potencial</div>
        <div class="gn-kpi-value" style="color:#2563EB;">{m['potential_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">Ni v OPN + Model primerno</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Konflikt / Odstopanje</div>
        <div class="gn-kpi-value" style="color:#E11D48;">{m['conflict_ha']:.1f} ha</div>
        <div class="gn-kpi-sub">OPN + Model neprimerno</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Indeks prekrivanja (IoU)</div>
        <div class="gn-kpi-value">{m['jaccard_iou_pct']:.1f} %</div>
        <div class="gn-kpi-sub">Prag primernosti ≥ {opn_res['suitability_threshold']:.0f}</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _render_opn_legend() -> None:
    items = []
    for cid in (1, 2, 3, 4):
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


@st.fragment
def _render_opn_map_fragment(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any] | None,
    opn_res: dict[str, Any],
    run_id: str,
    *,
    widget_prefix: str = "opn",
    default_opacity: float = 0.60,
) -> None:
    """Interactive Leaflet 4-class OPN Concordance Map (height=470, Fullscreen + overlay toggles)."""
    mg = bundle["master_grid"]

    c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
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
        basemap = st.selectbox(
            "Podlaga",
            options=["satellite", "osm", "topo"],
            format_func=lambda x: {"satellite": "Satelit (Esri)", "osm": "OpenStreetMap", "topo": "Topografska"}[x],
            key=f"{widget_prefix}_bm_{run_id}",
        )
    with c3:
        show_pins = st.checkbox("Prikaži točke potenciala in kandidatov", value=True, key=f"{widget_prefix}_pins_{run_id}")

    cache: dict[str, Any] = st.session_state["overlay_cache"]
    ckey = f"opn:{run_id}:conc"
    if ckey in cache:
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
            "name": "🏛️ Skladnost z OPN (4 razredi)",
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
        basemap_mode=basemap,
        overlay_layers=overlays,
        aoi_bbox_4326=mg["bbox_4326"],
        aoi_bbox_3794=mg["bbox_3794"],
        aoi_metric_crs="EPSG:3794",
        aoi_outline_label=f"Območje OPN primerjave ({mg['municipality_label']}, D96/TM)",
        height=470,
        lang="sl",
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
            fg_mcda = folium.FeatureGroup(name="🎯 Top-5 MCDA kandidatov", show=False)
            for c in cands:
                clat, clon = c["centroid_wgs84"]
                pin_html = (
                    f"<div style='background:#0F766E;color:#FFFFFF;border:2px solid #FFFFFF;"
                    f"border-radius:999px;width:26px;height:26px;line-height:22px;text-align:center;"
                    f"font-weight:700;font-size:11px;'>#{c['rank']}</div>"
                )
                folium.Marker(
                    location=[clat, clon],
                    icon=folium.DivIcon(html=pin_html, icon_size=(26, 26), icon_anchor=(13, 13)),
                    tooltip=f"<b>{c['label']}</b><br>Površina: {c['area_ha']:.2f} ha<br>Ocena: {c['mean_score']:.1f}/100",
                ).add_to(fg_mcda)
            fg_mcda.add_to(fmap)

    components.html(fmap.get_root().render(), height=480, scrolling=False)
    _render_opn_legend()


@st.fragment
def _render_opn_workspace_studio(bundle: dict[str, Any], mcda_res: dict[str, Any]) -> None:
    """Interactive Workspace 4 Studio: OPN Concordance Matrix, Conflict Causes, and 300 DPI Report Exports."""
    # Inline OPN uploader synced with session state
    up_col, ctrl1, ctrl2 = st.columns([1.8, 1.2, 1.0])
    with up_col:
        inline_opn = st.file_uploader(
            "📂 Naloži uradni OPN (.geojson / .gpkg / .zip)",
            type=["geojson", "gpkg", "zip"],
            key="ws4_inline_opn_upload",
        )
        if inline_opn is not None and inline_opn.name != st.session_state["opn_uploaded_name"]:
            parsed_gdf = _load_vector_from_source(inline_opn.getvalue(), inline_opn.name)
            if parsed_gdf is not None:
                st.session_state["opn_uploaded_gdf"] = parsed_gdf
                st.session_state["opn_uploaded_name"] = inline_opn.name
            else:
                st.error("Datoteke OPN ni bilo mogoče prebrati. Preverite format (.geojson, .gpkg ali .zip Shapefile).")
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
    if eff_opn_gdf is None:
        eff_opn_gdf = (bundle.get("vectors") or {}).get("opn_gdf")

    opn_res = run_opn_comparison(
        bundle,
        mcda_res,
        opn_gdf=eff_opn_gdf,
        suitability_threshold=float(thresh),
        include_mixed_cu=bool(include_cu),
    )
    run_sig = f"{st.session_state['bundle_id']}_{st.session_state.get('mcda_run_id', 'm')}_{int(thresh)}_{int(include_cu)}_{opn_res['opn_source_mode']}_{st.session_state['opn_uploaded_name']}"
    st.session_state["opn_result"] = opn_res
    st.session_state["opn_run_id"] = run_sig

    # Clear Provenance Banner
    if opn_res["opn_source_mode"] == "official":
        st.success(f"✅ **Uradni sloj OPN (NRP) aktiven** — stolpec oznak: `{opn_res['nrp_column']}`.")
    else:
        st.info(
            "ℹ️ Trenutno je aktiven **informativni proxy OPN** (iz obstoječe pozidave + 50 m pas). "
            "Za končno analizo seminarske naloge naložite uradni občinski OPN (GeoJSON / GPKG / Shapefile ZIP)."
        )

    _render_opn_kpi_strip(opn_res)
    _render_opn_map_fragment(bundle, mcda_res, opn_res, run_sig, widget_prefix="ws4_opn", default_opacity=0.60)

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

    # Publication Export Bar (300 DPI PNG / PDF + GeoTIFF + CSV)
    st.markdown("#### 🖨️ Izvoz kart (300 DPI, D96/TM) in podatkov za poročilo")
    slug = bundle["master_grid"]["municipality_key"] or "slovenija"
    e1, e2, e3, e4, e5 = st.columns(5)
    with e1:
        png_opn = render_geonaselje_print_map(bundle, mcda_result=mcda_res, opn_result=opn_res, map_type="opn", fmt="png")
        st.download_button(
            "🖨️ Karta OPN (.png)",
            data=png_opn,
            file_name=f"geonaselje_opn_{slug}_300dpi.png",
            mime="image/png",
            use_container_width=True,
        )
    with e2:
        pdf_opn = render_geonaselje_print_map(bundle, mcda_result=mcda_res, opn_result=opn_res, map_type="opn", fmt="pdf")
        st.download_button(
            "📄 Karta OPN (.pdf)",
            data=pdf_opn,
            file_name=f"geonaselje_opn_{slug}_300dpi.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with e3:
        png_mcda = render_geonaselje_print_map(bundle, mcda_result=mcda_res, opn_result=opn_res, map_type="mcda", fmt="png")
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
    html = f"""
    <div class="gn-kpi-grid">
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Št. stanovanj</div>
        <div class="gn-kpi-value">{ev['n_units']}</div>
        <div class="gn-kpi-sub">{ev['n_buildings']} stavb · {ev['density_units_per_ha']:.1f} stan./ha</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">FZ / FI</div>
        <div class="gn-kpi-value">{ev['fz']:.3f} / {ev['fi']:.2f}</div>
        <div class="gn-kpi-sub">BTP: {ev['total_btp_m2']:.0f} m²</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Zelene površine (FZP)</div>
        <div class="gn-kpi-value" style="color:#0F766E;">{ev['fzp_pct']:.1f} %</div>
        <div class="gn-kpi-sub">Ceste: {ev['road_length_m']:.0f} m ({ev['road_area_pct']:.1f} %)</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Nezasenčenost</div>
        <div class="gn-kpi-value">{ev['unshaded_pct']:.1f} %</div>
        <div class="gn-kpi-sub">Sonca: ~{ev['direct_sun_hours']:.1f} h/dan</div>
      </div>
      <div class="gn-kpi-card">
        <div class="gn-kpi-label">Izkop / Nasip</div>
        <div class="gn-kpi-value">{ev['total_cut_fill_m3']:.0f} m³</div>
        <div class="gn-kpi-sub">{ev['cut_fill_per_unit_m3']:.1f} m³/stan. · naklon {ev['mean_building_slope_deg']:.1f}°</div>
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
    """Interactive 3D Viewer Fragment: Concept A/B/C pills + PyDeck/Plotly 3D toggle + Sun/Shadow controls."""
    c_keys = ["A", "B", "C"]
    c_labels = {k: CONCEPT_SPECS[k]["short_sl"] for k in c_keys}

    r1_c1, r1_c2 = st.columns([1.6, 1.4])
    with r1_c1:
        concept_key = st.pills(
            "Urbanistična zasnova",
            options=c_keys,
            default=default_concept if default_concept in c_keys else "A",
            format_func=lambda k: c_labels[k],
            key=f"{widget_prefix}_concept_{run_id}",
        ) or default_concept
    with r1_c2:
        view_mode = st.pills(
            "3D Pogled",
            options=["pydeck", "plotly"],
            default="pydeck",
            format_func=lambda x: "🌍 3D Satelitski pogled (PyDeck)" if x == "pydeck" else "⛰️ 3D Model terena (Plotly)",
            key=f"{widget_prefix}_view_{run_id}",
        ) or "pydeck"

    cur_eval = eval_b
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
            cur_eval = evaluate_settlement_concepts(gen_b, bundle, season=season, hour=hour)
    else:
        bm_3d = "satellite"
        z_exag = 1.6

    ev_item = cur_eval["evaluations"][concept_key]
    _render_3d_kpi_strip(ev_item)

    if view_mode == "pydeck":
        st.caption(
            f"☀️ Sončni kot ({SEASON_SPECS[cur_eval['season']]['label_sl']}, {cur_eval['hour']:.0f}:00): "
            f"višina **{cur_eval['sun_alt_deg']:.1f}°**, azimut **{cur_eval['sun_az_deg']:.0f}°** · "
            f"Držite desni klik ali Ctrl+povlek za nagib in vrtenje v 3D."
        )
        deck = build_pydeck_3d_scene(gen_b, cur_eval, concept_key=concept_key, basemap_mode=bm_3d)
        st.pydeck_chart(deck, use_container_width=True, height=520)
    else:
        surf_col_mode = st.radio(
            "Barvanje 3D reliefa",
            options=["elevation", "suitability"],
            format_func=lambda x: "Nadmorska višina (DMR)" if x == "elevation" else "MCDA primernost (0–100)",
            horizontal=True,
            key=f"{widget_prefix}_surfcol_{run_id}",
        )
        fig3d = build_plotly_3d_terrain_scene(
            gen_b,
            bundle,
            concept_key=concept_key,
            mcda_result=mcda_res,
            color_by=surf_col_mode,
            z_exag=float(z_exag),
        )
        st.plotly_chart(fig3d, use_container_width=True)

    return concept_key, cur_eval


@st.fragment
def _render_workspace_5_studio(
    bundle: dict[str, Any],
    mcda_res: dict[str, Any],
    opn_res: dict[str, Any] | None,
) -> None:
    """Full Interactive Workspace 5: 3D Terrain & Settlement Studio + 3-Concept Comparison + Full Report Export."""
    cands = mcda_res.get("candidate_sites") or []
    sel_site = st.session_state.get("selected_candidate_site")

    if cands:
        cand_labels = [
            f"#{c['rank']} — {c['area_ha']:.2f} ha · ocena {c['mean_score']:.1f}/100 · D96/TM ({c['centroid_d96'][0]:.0f}, {c['centroid_d96'][1]:.0f})"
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
    else:
        site_info = None
        st.info("Uporabljeno je središčno območje analize (2,25 ha), saj MCDA ni našel večjih povezanih območij.")

    gen_b = generate_settlement_concepts(site_info, bundle)
    eval_b = evaluate_settlement_concepts(gen_b, bundle, season="winter", hour=12.0)
    run_sig = f"{st.session_state['bundle_id']}_{site_info['rank'] if site_info else 0}"

    active_concept, final_eval = _render_3d_viewer_fragment(
        bundle,
        mcda_res,
        gen_b,
        eval_b,
        run_sig,
        default_concept=eval_b["recommended_key"],
        widget_prefix="ws5_3d",
        compact=False,
    )

    st.session_state["model_3d_result"] = {
        "gen": gen_b,
        "eval": final_eval,
        "active_concept": active_concept,
        "site_info": site_info,
    }
    st.session_state["model_3d_run_id"] = run_sig

    st.success(f"🏆 **Priporočilo modela:** {final_eval['recommended_reason_sl']}")

    st.markdown("#### 📊 Primerjava urbanističnih zasnov (A vs. B vs. C)")
    st.dataframe(final_eval["comparison_df"], use_container_width=True, hide_index=True)
    _render_3d_comparison_chart(final_eval)

    # Complete Seminar / Thesis Export Bar
    st.markdown("#### 💾 Izvoz 3D zasnove in celovitega tehničnega poročila (Deli 1–4)")
    slug = bundle["master_grid"]["municipality_key"] or "slovenija"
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
        rep_md = build_full_technical_report_md(
            bundle,
            mcda_result=mcda_res,
            opn_result=opn_res,
            model_3d_gen=gen_b,
            model_3d_eval=final_eval,
        ).encode("utf-8")
        st.download_button(
            "📄 Celovito tehnično poročilo (.md)",
            data=rep_md,
            file_name=f"geonaselje_3d_porocilo_{slug}.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Sidebar — Decluttered AOI Selector, Official Uploaders & Gemini Config
# ---------------------------------------------------------------------------
def _collect_uploaded_files(
    up_lidar: Any,
    up_flood: Any,
    up_landslide: Any,
    up_opn: Any,
) -> dict[str, tuple[str, bytes]]:
    out: dict[str, tuple[str, bytes]] = {}
    for key, fobj in (
        ("lidar_dmr", up_lidar),
        ("poplave_drsv", up_flood),
        ("plazljivost_geozs", up_landslide),
        ("opn_nrp", up_opn),
    ):
        if fobj is not None:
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
        )
        st.session_state["spatial_bundle"] = bundle
        st.session_state["bundle_id"] = uuid.uuid4().hex[:10]
        st.session_state["overlay_cache"] = {}
        st.session_state["mcda_result"] = None
        st.session_state["mcda_run_id"] = None
        st.session_state["opn_result"] = None
        st.session_state["opn_run_id"] = None
        st.session_state["model_3d_result"] = None
        st.session_state["model_3d_run_id"] = None
        st.session_state["selected_candidate_site"] = None
        st.session_state["aoi_lat"] = bundle["master_grid"]["center_lat"]
        st.session_state["aoi_lon"] = bundle["master_grid"]["center_lon"]
        st.session_state["aoi_label"] = bundle["master_grid"]["municipality_label"]
        st.session_state["aoi_municipality_key"] = bundle["master_grid"]["municipality_key"]
    finally:
        prog_bar.empty()


with st.sidebar:
    st.markdown("### 🏘️ GeoNaselje 3D")
    st.caption("Izbira območja · Celotna Slovenija (D96/TM)")

    area_choices = [
        "🏆 Šempeter–Vrtojba (Visoka podrobnost)",
        "🏆 Ravne na Koroškem (Visoka podrobnost)",
        "🇸🇮 Druga občina / kraj v Sloveniji",
    ]
    area_mode = st.radio(
        "Način območja",
        options=area_choices,
        index=area_choices.index(st.session_state["selected_area_mode"])
        if st.session_state["selected_area_mode"] in area_choices
        else 0,
        key="sidebar_area_mode",
        label_visibility="collapsed",
    )
    st.session_state["selected_area_mode"] = area_mode

    if area_mode.startswith("🏆 Šempeter"):
        prof = MUNICIPALITY_PROFILES["sempeter_vrtojba"]
        st.session_state["aoi_lat"] = prof["lat"]
        st.session_state["aoi_lon"] = prof["lon"]
        st.session_state["aoi_label"] = prof["name"]
        st.session_state["aoi_municipality_key"] = "sempeter_vrtojba"
        local_files = detect_local_official_files("sempeter_vrtojba")
        n_local = sum(1 for v in local_files.values() if v is not None)
        st.caption(f"📍 Goriška · {n_local}/4 lokalnih uradnih slojev zaznanih")
    elif area_mode.startswith("🏆 Ravne"):
        prof = MUNICIPALITY_PROFILES["ravne_na_koroskem"]
        st.session_state["aoi_lat"] = prof["lat"]
        st.session_state["aoi_lon"] = prof["lon"]
        st.session_state["aoi_label"] = prof["name"]
        st.session_state["aoi_municipality_key"] = "ravne_na_koroskem"
        local_files = detect_local_official_files("ravne_na_koroskem")
        n_local = sum(1 for v in local_files.values() if v is not None)
        st.caption(f"📍 Koroška · {n_local}/4 lokalnih uradnih slojev zaznanih")
    else:
        preset_names = [v["name"] for v in SLOVENIA_PRESETS.values()]
        chosen_preset = st.selectbox(
            "Hitri izbor kraja",
            options=preset_names,
            index=preset_names.index(st.session_state["selected_slovenia_preset"])
            if st.session_state["selected_slovenia_preset"] in preset_names
            else 0,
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

        search_q = st.text_input("Ali poišči poljuben kraj v Sloveniji", placeholder="npr. Ajdovščina, Ptuj, Kamnik...")
        if st.button("🔎 Poišči kraj", use_container_width=True) and search_q.strip():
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
    )
    st.session_state["aoi_radius_m"] = radius_m

    res_choice = st.pills(
        "Ločljivost mreže (D96/TM)",
        options=["10 m", "20 m"],
        default="10 m" if int(st.session_state["aoi_resolution_m"]) <= 10 else "20 m",
    )
    resolution_m = 20 if res_choice == "20 m" else 10
    st.session_state["aoi_resolution_m"] = resolution_m

    with st.expander("📂 Uradni sloji (Opcijsko: LiDAR, DRSV, GeoZS, OPN)", expanded=False):
        st.caption("Naložite uradne datoteke ali jih shranite v `data/<obcina>/`.")
        up_lidar = st.file_uploader("ARSO LiDAR DMR (.tif)", type=["tif", "tiff"], key="up_lidar")
        up_flood = st.file_uploader("DRSV Poplave (.geojson/.gpkg/.zip/.tif)", type=["geojson", "gpkg", "zip", "tif"], key="up_flood")
        up_landslide = st.file_uploader("GeoZS Plazljivost (.geojson/.gpkg/.zip/.tif)", type=["geojson", "gpkg", "zip", "tif"], key="up_landslide")
        up_opn = st.file_uploader("OPN Namenska raba (.geojson/.gpkg/.zip)", type=["geojson", "gpkg", "zip"], key="up_opn")

    uploaded_files = _collect_uploaded_files(up_lidar, up_flood, up_landslide, up_opn)

    load_clicked = st.button("🚀 Naloži prostorske podatke (D96/TM)", type="primary", use_container_width=True)

    st.divider()

    with st.expander("⚙️ Gemini API in model", expanded=False):
        model_ids = [m["id"] for m in GEMINI_MODEL_OPTIONS]
        model_labels = {m["id"]: m["label_sl"] for m in GEMINI_MODEL_OPTIONS}
        selected_m = st.selectbox(
            "Model Gemini",
            options=model_ids,
            index=model_ids.index(st.session_state["gemini_model_choice"])
            if st.session_state["gemini_model_choice"] in model_ids
            else 0,
            format_func=lambda x: model_labels[x],
        )
        st.session_state["gemini_model_choice"] = selected_m
        if selected_m == "custom":
            st.session_state["gemini_custom_model"] = st.text_input(
                "ID modela po meri",
                value=st.session_state["gemini_custom_model"],
                placeholder="npr. gemini-4-hydrogen",
            )

        keys_info = get_gemini_api_keys()
        free_status = f"🆓 Free API: aktiven ({keys_info['free_source']})" if keys_info["has_free"] else "🆓 Free API: ni nastavljen"
        paid_status = f"💳 Paid API: pripravljen ({keys_info['paid_source']})" if keys_info["has_paid"] else "💳 Paid API: ni nastavljen"
        st.caption(f"{free_status}\n\n{paid_status}")

        inp_free = st.text_input(
            "Free API ključ (opcijsko za sejo)",
            value=st.session_state["gemini_api_key_free"],
            type="password",
            placeholder="AIza...",
        )
        inp_paid = st.text_input(
            "Paid API ključ (samodejni failover)",
            value=st.session_state["gemini_api_key_paid"],
            type="password",
            placeholder="AIza...",
        )
        st.session_state["gemini_api_key_free"] = inp_free.strip()
        st.session_state["gemini_api_key_paid"] = inp_paid.strip()

if load_clicked:
    _trigger_load_spatial_bundle(
        lat=float(st.session_state["aoi_lat"]),
        lon=float(st.session_state["aoi_lon"]),
        radius_m=int(st.session_state["aoi_radius_m"]),
        resolution_m=int(st.session_state["aoi_resolution_m"]),
        municipality_key=st.session_state["aoi_municipality_key"],
        place_label=str(st.session_state["aoi_label"]),
        uploaded_files=uploaded_files,
    )

# ---------------------------------------------------------------------------
# Compact Header & 5 Top Workspaces (st.pills)
# ---------------------------------------------------------------------------
active_bundle = st.session_state["spatial_bundle"]
active_place_badge = (
    f"📍 {active_bundle['master_grid']['municipality_label']} · {active_bundle['master_grid']['resolution_m']:.0f} m"
    if active_bundle
    else f"📍 {st.session_state['aoi_label']} (pripravljeno)"
)

st.markdown(
    f"""
    <div class="gn-header">
      <div>
        <div class="gn-header-title">GeoNaselje 3D</div>
        <div class="gn-header-sub">Interaktivni 3D pregledovalnik primernosti prostora za načrtovanje stanovanjskih naselij</div>
      </div>
      <div style="display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center;">
        <span class="gn-crs-pill">🇸🇮 D96/TM · EPSG:3794</span>
        <span class="gn-badge">{active_place_badge}</span>
      </div>
    </div>
    """,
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

    # Render conversation history
    for m_idx, msg in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                badge = format_model_tier_badge(msg.get("used_model"), msg.get("api_tier"))
                note = f" · {msg['failover_note']}" if msg.get("failover_note") else ""
                st.caption(f"{badge}{note}")

                if msg.get("show_3d") and st.session_state["spatial_bundle"] is not None and st.session_state["model_3d_result"] is not None:
                    cur_b = st.session_state["spatial_bundle"]
                    cur_mcda = st.session_state["mcda_result"]
                    cur_m3d = st.session_state["model_3d_result"]
                    cur_3id = st.session_state["model_3d_run_id"] or f"chat_3d_{m_idx}"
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
                    if st.button("🏙️ Odpri celoten 3D studio (Zavihek 5)", key=f"jump_3d_{m_idx}", type="primary"):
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
                    qb1, qb2 = st.columns(2)
                    with qb1:
                        if st.button("🏛️ Odpri podrobno v 4. Primerjava z OPN", key=f"jump_opn_{m_idx}", type="primary", use_container_width=True):
                            st.session_state["_jump_to_ws"] = WORKSPACES[3]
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
                            "🖨️ Prenesi 300 DPI karto (.png)",
                            data=png_bytes,
                            file_name=f"geonaselje_opn_{cur_b['master_grid']['municipality_key'] or 'slovenija'}_300dpi.png",
                            mime="image/png",
                            key=f"dl_opn_png_{m_idx}",
                            use_container_width=True,
                        )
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
                    if st.button("⚖️ Prilagodi uteži v 3. MCDA", key=f"jump_mcda_{m_idx}", type="primary"):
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

    user_input = st.chat_input("Vprašajte npr.: »Izdelaj 3D zasnovo naselja v Šempetru–Vrtojbi in primerjaj 3 zasnove« ...")
    prompt_to_run = st.session_state.pop("pending_prompt", None) or user_input

    if prompt_to_run:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            status_box = st.status("AI Pomočnik analizira zahtevo in pripravlja prostorske sloje...", expanded=True)
            try:
                route = route_geonaselje_message(
                    prompt_to_run,
                    history=st.session_state["chat_messages"][:-1],
                    active_bundle=st.session_state["spatial_bundle"],
                    free_api_key=st.session_state["gemini_api_key_free"] or None,
                    paid_api_key=st.session_state["gemini_api_key_paid"] or None,
                    model=active_model_id,
                )
                status_box.write(f"🧭 Usmeritev: **{route['place_name']}** (`{route['action']}`)")

                exec_res = execute_geonaselje_plan(
                    route,
                    active_bundle=st.session_state["spatial_bundle"],
                    active_mcda=st.session_state["mcda_result"],
                    active_opn=st.session_state["opn_result"],
                    active_model_3d=st.session_state["model_3d_result"],
                    opn_gdf=st.session_state.get("opn_uploaded_gdf"),
                    uploaded_files=uploaded_files,
                    default_radius_m=float(st.session_state["aoi_radius_m"]),
                    default_resolution_m=float(st.session_state["aoi_resolution_m"]),
                    progress_cb=lambda _pct, txt: status_box.write(f"⚙️ {txt}"),
                )

                if exec_res["bundle"] is not None and exec_res["loaded_new"]:
                    st.session_state["spatial_bundle"] = exec_res["bundle"]
                    st.session_state["bundle_id"] = uuid.uuid4().hex[:10]
                    st.session_state["overlay_cache"] = {}
                    mg_new = exec_res["bundle"]["master_grid"]
                    st.session_state["aoi_lat"] = mg_new["center_lat"]
                    st.session_state["aoi_lon"] = mg_new["center_lon"]
                    st.session_state["aoi_label"] = mg_new["municipality_label"]
                    st.session_state["aoi_municipality_key"] = mg_new["municipality_key"]

                if exec_res.get("ran_mcda") and exec_res.get("mcda_result") is not None:
                    _sync_mcda_state_from_result(exec_res["mcda_result"])

                if exec_res.get("ran_opn") and exec_res.get("opn_result") is not None:
                    st.session_state["opn_result"] = exec_res["opn_result"]
                    st.session_state["opn_run_id"] = uuid.uuid4().hex[:10]

                if exec_res.get("ran_model_3d") and exec_res.get("model_3d_result") is not None:
                    st.session_state["model_3d_result"] = exec_res["model_3d_result"]
                    st.session_state["model_3d_run_id"] = uuid.uuid4().hex[:10]
                    if exec_res["model_3d_result"].get("site_info"):
                        st.session_state["selected_candidate_site"] = exec_res["model_3d_result"]["site_info"]

                reply = generate_geonaselje_reply(
                    prompt_to_run,
                    route,
                    bundle=exec_res["bundle"],
                    mcda_result=exec_res.get("mcda_result"),
                    opn_result=exec_res.get("opn_result"),
                    model_3d_result=exec_res.get("model_3d_result"),
                    module_note=exec_res.get("module_note", ""),
                    history=st.session_state["chat_messages"][:-1],
                    free_api_key=st.session_state["gemini_api_key_free"] or None,
                    paid_api_key=st.session_state["gemini_api_key_paid"] or None,
                    model=active_model_id,
                )
                status_box.update(label="Analiza zaključena.", state="complete", expanded=False)
            except Exception as exc:
                status_box.update(label="Napaka med obdelavo", state="error", expanded=True)
                st.error(f"Prišlo je do napake pri izvedbi analize: {exc}")
                reply = {
                    "reply_md": "Analize ni bilo mogoče zaključiti. Preverite povezavo ali poskusite znova.",
                    "used_model": "Lokalni analizator",
                    "api_tier": None,
                    "failover_note": "",
                    "focus_layer": "solar_index",
                }
                exec_res = {"bundle": st.session_state["spatial_bundle"], "ran_mcda": False, "ran_opn": False, "ran_model_3d": False}

            show_bundle = exec_res.get("bundle") is not None
            show_mcda = bool(exec_res.get("ran_mcda") and exec_res.get("mcda_result") is not None)
            show_opn = bool(exec_res.get("ran_opn") and exec_res.get("opn_result") is not None)
            show_3d = bool(exec_res.get("ran_model_3d") and exec_res.get("model_3d_result") is not None)
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": reply["reply_md"],
                    "used_model": reply.get("used_model"),
                    "api_tier": reply.get("api_tier"),
                    "failover_note": reply.get("failover_note", ""),
                    "focus_layer": reply.get("focus_layer", "solar_index"),
                    "show_bundle": show_bundle,
                    "show_mcda": show_mcda,
                    "show_opn": show_opn,
                    "show_3d": show_3d,
                }
            )
            st.rerun()

# ---------------------------------------------------------------------------
# WORKSPACE 2: 🗺️ 2. Podatki in Dejavniki
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[1]:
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
            _trigger_load_spatial_bundle(
                lat=float(st.session_state["aoi_lat"]),
                lon=float(st.session_state["aoi_lon"]),
                radius_m=int(st.session_state["aoi_radius_m"]),
                resolution_m=int(st.session_state["aoi_resolution_m"]),
                municipality_key=st.session_state["aoi_municipality_key"],
                place_label=str(st.session_state["aoi_label"]),
                uploaded_files=uploaded_files,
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
                mcda_auto = run_mcda_analysis(cur_b)
                _sync_mcda_state_from_result(mcda_auto)
            st.rerun()
    else:
        _render_opn_workspace_studio(active_bundle, st.session_state["mcda_result"])

# ---------------------------------------------------------------------------
# WORKSPACE 5: 🏙️ 5. 3D Zasnova naselja — Live Interactive 3D Studio
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[4]:
    if active_bundle is None or st.session_state["mcda_result"] is None:
        st.markdown(
            f"""
            <div class="gn-card">
              <h3>🏙️ Interaktivna 3D zasnova stanovanjskega naselja</h3>
              <p style="color:#475569;font-size:0.93rem;margin-bottom:0.2rem;">
                Za generiranje in 3D primerjavo 3 urbanističnih zasnov (hiše, vrstne hiše, vila bloki)
                na resničnem reliefu v <strong>D96/TM (EPSG:3794)</strong> zaženite prostorsko analizo in MCDA
                za <strong>{st.session_state['aoi_label']}</strong>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Zaženi prostorsko analizo + MCDA in odpri 3D zasnovo", type="primary"):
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
                mcda_auto = run_mcda_analysis(cur_b)
                _sync_mcda_state_from_result(mcda_auto)
            st.rerun()
    else:
        _render_workspace_5_studio(
            active_bundle,
            st.session_state["mcda_result"],
            st.session_state.get("opn_result"),
        )
