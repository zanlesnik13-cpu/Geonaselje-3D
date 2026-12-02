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
import streamlit as st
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
from map_overlay import (
    build_horizontal_colorbar_html,
    build_satellite_slippy_map,
    raster_to_map_overlay_png,
)
from prostorski_podatki import (
    MUNICIPALITY_PROFILES,
    SLOVENIA_PRESETS,
    SPATIAL_LAYER_SPECS,
    WORLDCOVER_CLASSES,
    WORLDCOVER_RGBA_MAP,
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
    "🏘️ Analiziraj teren, osončenost in infrastrukturo v občini Šempeter–Vrtojba",
    "⛰️ Preglej prostorske dejavnike in omejitve za Ravne na Koroškem",
    "☀️ Kje so najbolj osončena in ravna zemljišča v Šempetru–Vrtojbi?",
    "🏫 Oceni dostopnost cest in javnih storitev za novo naselje v Novi Gorici",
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
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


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
        uri, bounds = raster_to_map_overlay_png(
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

    map_ret = st_folium(
        fmap,
        height=470,
        width=None,
        use_container_width=True,
        returned_objects=["last_clicked"] if enable_click_aoi else [],
        key=f"{widget_prefix}_folium_{bundle_id}_{selected_layer}_{basemap}",
    )

    spec = SPATIAL_LAYER_SPECS[selected_layer]
    if spec.get("discrete"):
        _render_worldcover_legend()
    elif not spec.get("is_rgb"):
        cbar_html = build_horizontal_colorbar_html(
            cmap_name=str(spec["cmap"]),
            vmin=vmin,
            vmax=vmax,
            title=spec["label"],
            unit=spec["unit"],
        )
        st.markdown(cbar_html, unsafe_allow_html=True)

    return map_ret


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
    default=st.session_state["active_workspace"],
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

                if msg.get("show_bundle") and st.session_state["spatial_bundle"] is not None:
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

    user_input = st.chat_input("Vprašajte npr.: »Analiziraj teren, osončenost in omejitve v občini Šempeter–Vrtojba« ...")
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

                reply = generate_geonaselje_reply(
                    prompt_to_run,
                    route,
                    bundle=exec_res["bundle"],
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
                exec_res = {"bundle": st.session_state["spatial_bundle"]}

            show_bundle = exec_res.get("bundle") is not None
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": reply["reply_md"],
                    "used_model": reply.get("used_model"),
                    "api_tier": reply.get("api_tier"),
                    "failover_note": reply.get("failover_note", ""),
                    "focus_layer": reply.get("focus_layer", "solar_index"),
                    "show_bundle": show_bundle,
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
# WORKSPACE 3: ⚖️ 3. Večkriterijska analiza (MCDA) — Part 2 Preview
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[2]:
    st.markdown(
        """
        <div class="gn-card">
          <span class="gn-badge gn-badge-teal">Pripravljeno za 2. del</span>
          <h3 style="margin-top:0.55rem;">⚖️ Večkriterijska analiza primernosti prostora (MCDA)</h3>
          <p style="color:#475569;font-size:0.93rem;">
            Ta delovni prostor bo združil vse naložene dejavnike na enotni mreži <strong>D96/TM (EPSG:3794)</strong>
            v interaktivni model primernosti za gradnjo stanovanjskih naselij (0–100):
          </p>
          <ul style="color:#334155;font-size:0.9rem;line-height:1.6;">
            <li><strong>Trde omejitve (maske izključitve):</strong> poplavna območja, visoka plazljivost, vodne površine, obstoječe stavbe, ekstremni nakloni.</li>
            <li><strong>Interaktivne uteži kriterijev:</strong> naklon terena, osončenost, bližina cest, bližina javnih storitev, pokrovnost tal (gozd / kmetijska zemljišča).</li>
            <li><strong>Samodejno izločanje optimalnih kandidatnih območij</strong> z izračunom površine [ha] in oceno števila parcel.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if active_bundle is not None:
        st.success(
            f"Prostorski dejavniki za **{active_bundle['master_grid']['municipality_label']}** "
            f"so že naloženi v D96/TM ({active_bundle['master_grid']['resolution_m']:.0f} m) in pripravljeni za MCDA."
        )

# ---------------------------------------------------------------------------
# WORKSPACE 4: 🏛️ 4. Primerjava z OPN — Part 3 Preview
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[3]:
    st.markdown(
        """
        <div class="gn-card">
          <span class="gn-badge gn-badge-teal">Pripravljeno za 3. del</span>
          <h3 style="margin-top:0.55rem;">🏛️ Primerjava z občinskim prostorskim načrtom (OPN)</h3>
          <p style="color:#475569;font-size:0.93rem;">
            Preverjanje skladnosti predlaganih optimalnih lokacij z uradno namensko rabo prostora (OPN):
          </p>
          <ul style="color:#334155;font-size:0.9rem;line-height:1.6;">
            <li>Prekrivanje MCDA primernosti s stavbnimi (SS, SK), kmetijskimi (K1, K2) in gozdnimi (G) površinami.</li>
            <li>Izračun deleža skladnih površin in identifikacija konfliktov rabe prostora.</li>
            <li>Podpora za neposredno nalaganje OPN slojev (<code>.geojson</code>, <code>.gpkg</code>, <code>.zip</code>) za Šempeter–Vrtojbo, Ravne na Koroškem ali katerokoli slovensko občino.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# WORKSPACE 5: 🏙️ 5. 3D Zasnova naselja — Part 4 Preview
# ---------------------------------------------------------------------------
elif active_ws == WORKSPACES[4]:
    st.markdown(
        """
        <div class="gn-card">
          <span class="gn-badge gn-badge-teal">Pripravljeno za 4. del</span>
          <h3 style="margin-top:0.55rem;">🏙️ Interaktivna 3D zasnova stanovanjskega naselja</h3>
          <p style="color:#475569;font-size:0.93rem;">
            Parametrična 3D generacija novega stanovanjskega naselja neposredno na izbranem območju:
          </p>
          <ul style="color:#334155;font-size:0.9rem;line-height:1.6;">
            <li>Prikaz obstoječih stavb (OSM) skupaj s predlaganimi novimi stanovanjskimi objekti (enodružinske hiše, vrstne hiše, večstanovanjski objekti) v <strong>pydeck 3D</strong>.</li>
            <li>Upoštevanje orientacije proti jugu (indeks osončenosti), naklona terena in urbanističnih kazalnikov (FZ, FI, število stanovanj, zelene površine).</li>
            <li>Izvoz 3D zasnove in končnega poročila za strokovno presojo.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
