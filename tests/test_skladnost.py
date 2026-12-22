"""
tests/test_skladnost.py — Automated Verification Suite for All 12 Required Legal/Spatial Scenarios (GeoNaselje 3D).

Run with:
    python3 tests/test_skladnost.py
or:
    pytest -v tests/test_skladnost.py
"""

from __future__ import annotations

import glob
import math
import os
import py_compile
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import xarray as xr
from pyproj import Transformer
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ai_pomocnik as ai  # noqa: E402
import mcda_primernost as mc  # noqa: E402
import model_3d as m3  # noqa: E402
import opn_primerjava as op  # noqa: E402
import prostorski_podatki as pp  # noqa: E402


# ---------------------------------------------------------------------------
# Shared Synthetic EPSG:3794 Test Fixture
# ---------------------------------------------------------------------------
def _build_synthetic_bundle(
    *,
    flood_high_box: bool = False,
    vvo_regime_box: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Build a deterministic 40x40 (800m x 800m = 64 ha) D96/TM spatial bundle."""
    mg = pp.build_master_grid(
        lat=45.9275,
        lon=13.6408,
        radius_m=400.0,
        resolution_m=20.0,
        municipality_key="sempeter_vrtojba",
        place_label="Šempeter–Vrtojba",
    )
    h, w = int(mg["height"]), int(mg["width"])
    res = float(mg["resolution_m"])
    x0 = float(np.min(mg["x_coords"])) - 0.5 * res
    x1 = float(np.max(mg["x_coords"])) + 0.5 * res
    y0 = float(np.min(mg["y_coords"])) - 0.5 * res
    y1 = float(np.max(mg["y_coords"])) + 0.5 * res
    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)

    def _da(arr: np.ndarray, name: str) -> xr.DataArray:
        da = xr.DataArray(arr, coords={"y": mg["y_coords"], "x": mg["x_coords"]}, dims=("y", "x"), name=name)
        da = da.rio.write_crs("EPSG:3794", inplace=False)
        da = da.rio.write_transform(mg["transform"], inplace=False)
        return da

    zeros_f = np.zeros((h, w), dtype=np.float32)
    flood_arr = np.zeros((h, w), dtype=np.float32)
    if flood_high_box:
        # High official flood hazard across top-left quadrant
        flood_arr[0 : h // 2, 0 : w // 2] = 90.0

    vvo_ent: dict[str, Any] | None = None
    if vvo_regime_box:
        vvo_mask = np.zeros((h, w), dtype=bool)
        vvo_mask[0 : h // 2, 0 : w // 2] = True
        vvo_ent = {"available": True, "mask": vvo_mask, "source": "Uradni VVO (DRSV)"}

    to_wgs = Transformer.from_crs("EPSG:3794", "EPSG:4326", always_xy=True).transform
    b_d96 = box(xm + 20, ym - 20, xm + 40, ym + 10)
    b_ring_wgs = [[float(to_wgs(px, py)[0]), float(to_wgs(px, py)[1])] for px, py in b_d96.exterior.coords]

    bundle = {
        "master_grid": mg,
        "aoi_mask": np.ones((h, w), dtype=bool),
        "rasters": {
            "elevation_m": _da(np.full((h, w), 120.0, dtype=np.float32), "elevation_m"),
            "slope_deg": _da(np.full((h, w), 2.0, dtype=np.float32), "slope_deg"),
            "aspect_deg": _da(np.full((h, w), 180.0, dtype=np.float32), "aspect_deg"),
            "solar_index": _da(np.full((h, w), 92.0, dtype=np.float32), "solar_index"),
            "dist_roads_m": _da(np.full((h, w), 60.0, dtype=np.float32), "dist_roads_m"),
            "dist_services_m": _da(np.full((h, w), 200.0, dtype=np.float32), "dist_services_m"),
            "dist_builtup_m": _da(np.full((h, w), 80.0, dtype=np.float32), "dist_builtup_m"),
            "dist_water_m": _da(np.full((h, w), 300.0, dtype=np.float32), "dist_water_m"),
            "worldcover": _da(np.full((h, w), 30, dtype=np.uint8), "worldcover"),
            "forest_mask": _da(zeros_f.copy(), "forest_mask"),
            "builtup_mask": _da(zeros_f.copy(), "builtup_mask"),
            "existing_buildings_mask": _da(zeros_f.copy(), "existing_buildings_mask"),
            "water_mask": _da(zeros_f.copy(), "water_mask"),
            "farmland_mask": _da(zeros_f.copy(), "farmland_mask"),
            "flood_hazard_score": _da(flood_arr, "flood_hazard_score"),
            "landslide_hazard_score": _da(zeros_f.copy(), "landslide_hazard_score"),
            "roads_carriageway_mask": _da(zeros_f.copy(), "roads_carriageway_mask"),
            "transport_corridor_mask": _da(zeros_f.copy(), "transport_corridor_mask"),
        },
        "vectors": {
            "buildings": [{"polygon_wgs84": b_ring_wgs, "height_m": 8.0, "building_type": "house"}],
            "roads": [],
        },
        "flood_is_official": True,
        "landslide_is_official": True,
        "legal_regimes": {
            "vvo": vvo_ent,
            "natura2000": None,
            "nature_protected": None,
            "cultural_heritage": None,
            "utility_corridors": None,
            "dpn": None,
            "other_regimes": None,
        },
        "opn_gdf": None,
        "opn_source_mode": "proxy",
        "opn_source_meta": {},
        "stats": {"area_ha": 64.0, "slope_mean_deg": 2.0, "solar_mean": 92.0},
        "dem_source": "Uradni ARSO LiDAR DMR",
        "flood_provenance": "Uradni DRSV",
        "landslide_provenance": "Uradni GeoZS",
        "data_provenance": {
            "dmr": {"status": "official", "source_label": "Uradni ARSO LiDAR DMR"},
            "flood": {"status": "official", "source_label": "Uradni DRSV"},
            "landslide": {"status": "official", "source_label": "Uradni GeoZS"},
            "opn": {"status": "proxy", "source_label": "Približek"},
            "infrastructure": {"status": "proxy", "source_label": "OSM"},
        },
    }
    ext = {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "xm": xm, "ym": ym, "h": h, "w": w}
    return bundle, ext


# ---------------------------------------------------------------------------
# All 12 Required Legal & Spatial Test Scenarios
# ---------------------------------------------------------------------------
def test_01_drawn_polygon_prohibited_blocked_mode1() -> None:
    """1. Drawn polygon on prohibited land (K1) -> blocked in Mode 1."""
    bundle, e = _build_synthetic_bundle()
    opn_gdf = gpd.GeoDataFrame(
        [{"PNRP": "K1", "EUP": "SV-K1", "geometry": box(e["x0"], e["y0"], e["x1"], e["y1"])}],
        crs="EPSG:3794",
    )
    drawn = box(e["xm"] - 60, e["ym"] - 50, e["xm"] + 60, e["ym"] + 50)
    isect = op.intersect_polygon_with_permissibility(drawn, bundle, building_typology="A", opn_gdf=opn_gdf)
    assert isect["can_generate_mode1"] is False
    assert math.isclose(isect["rdeca_pct"], 100.0, abs_tol=0.1)
    assert isect["zelena_area_m2"] == 0.0
    assert len(isect["block_reason_sl"]) > 15


def test_02_drawn_polygon_residential_allowed_mode1() -> None:
    """2. Drawn polygon on residential land (SS) without obstacles -> allowed in Mode 1."""
    bundle, e = _build_synthetic_bundle()
    opn_gdf = gpd.GeoDataFrame(
        [{"PNRP": "SS", "EUP": "SV-SS", "geometry": box(e["x0"], e["y0"], e["xm"], e["y1"])}],
        crs="EPSG:3794",
    )
    drawn = box(e["x0"] + 60, e["ym"] - 60, e["x0"] + 180, e["ym"] + 60)
    isect = op.intersect_polygon_with_permissibility(drawn, bundle, building_typology="A", opn_gdf=opn_gdf)
    assert isect["can_generate_mode1"] is True
    assert math.isclose(isect["zelena_pct"], 100.0, abs_tol=0.1)
    site = m3.build_site_info_from_polygon(isect["buildable_zelena_poly_d96"], is_d96=True)
    gen = m3.generate_settlement_concepts(
        site,
        bundle,
        params=m3.SettlementDesignParams(target_units=10, is_custom_polygon=True, app_mode="compliant", pip_rule=isect["active_pip_rule"]),
        app_mode="compliant",
        pip_rule=isect["active_pip_rule"],
    )
    assert len(gen["concepts"]["A"]["proposed_buildings"]) >= 1


def test_03_drawn_polygon_split_residential_agricultural() -> None:
    """3. Drawn polygon partly residential (SS), partly agricultural (K1) -> split accurately (no double counting), buildings ONLY inside SS."""
    bundle, e = _build_synthetic_bundle()
    ss_poly = box(e["x0"], e["y0"], e["xm"], e["y1"])
    k1_poly = box(e["xm"], e["y0"], e["x1"], e["y1"])
    opn_gdf = gpd.GeoDataFrame(
        [
            {"PNRP": "SS", "EUP": "SV-01", "geometry": ss_poly},
            {"PNRP": "K1", "EUP": "SV-02", "geometry": k1_poly},
        ],
        crs="EPSG:3794",
    )
    drawn = box(e["xm"] - 100, e["ym"] - 50, e["xm"] + 100, e["ym"] + 50)
    isect = op.intersect_polygon_with_permissibility(drawn, bundle, building_typology="A", opn_gdf=opn_gdf)
    pct_sum = sum(r["Delež [%]"] for r in isect["breakdown_rows"])
    assert math.isclose(pct_sum, 100.0, abs_tol=0.05)
    assert math.isclose(isect["zelena_pct"], 50.0, abs_tol=0.2)
    assert math.isclose(isect["rdeca_pct"], 50.0, abs_tol=0.2)
    site = m3.build_site_info_from_polygon(isect["buildable_zelena_poly_d96"], is_d96=True)
    gen = m3.generate_settlement_concepts(
        site,
        bundle,
        params=m3.SettlementDesignParams(target_units=12, is_custom_polygon=True, app_mode="compliant", pip_rule=isect["active_pip_rule"]),
        app_mode="compliant",
        pip_rule=isect["active_pip_rule"],
    )
    bldgs = gen["concepts"]["A"]["proposed_buildings"]
    assert len(bldgs) >= 1
    for b in bldgs:
        assert ss_poly.buffer(0.05).contains(b["poly_d96"])
        assert b["poly_d96"].intersection(k1_poly).area < 1e-6


def test_04_flood_prohibition_cannot_be_overridden_mode1() -> None:
    """4. Area under official flood prohibition -> RDEČA, cannot be overridden by MCDA weights or disabled flood constraint in Mode 1."""
    bundle, e = _build_synthetic_bundle(flood_high_box=True)
    opn_gdf = gpd.GeoDataFrame(
        [{"PNRP": "SS", "EUP": "SV-01", "geometry": box(e["x0"], e["y0"], e["x1"], e["y1"])}],
        crs="EPSG:3794",
    )
    # Try to cheat in Mode 1 by disabling exclude_flood_zones and maximizing solar/slope weights
    mcda_res = mc.run_mcda_analysis(
        bundle,
        weights={"slope": 50, "solar": 50, "roads": 0, "services": 0, "utilities": 0, "landcover": 0, "hazards": 0},
        constraints={"exclude_flood_zones": False},
        mode="compliant",
        building_typology="A",
        opn_gdf=opn_gdf,
    )
    pgrid = np.asarray(mcda_res["permissibility_result"]["permissibility_class"].values)
    sc = np.asarray(mcda_res["suitability_score"].values, dtype=float)
    mh, mw = e["h"] // 2, e["w"] // 2
    assert np.all(pgrid[0:mh, 0:mw] == 3), "Official high flood zone must be RDEČA (3)!"
    assert np.all(np.isnan(sc[0:mh, 0:mw])), "Flood-prohibited zone MUST remain NaN in Mode 1 MCDA!"


def test_05_consent_required_area_rumena_excluded_mode1() -> None:
    """5. Area requiring additional consent (VVO / CU) -> marked RUMENA, excluded from automatic Mode 1 selection."""
    bundle, e = _build_synthetic_bundle(vvo_regime_box=True)
    opn_gdf = gpd.GeoDataFrame(
        [{"PNRP": "SS", "EUP": "SV-01", "geometry": box(e["x0"], e["y0"], e["x1"], e["y1"])}],
        crs="EPSG:3794",
    )
    mcda_res = mc.run_mcda_analysis(bundle, mode="compliant", building_typology="A", opn_gdf=opn_gdf)
    pgrid = np.asarray(mcda_res["permissibility_result"]["permissibility_class"].values)
    sc = np.asarray(mcda_res["suitability_score"].values, dtype=float)
    mh, mw = e["h"] // 2, e["w"] // 2
    assert np.all(pgrid[0:mh, 0:mw] == 2), "VVO consent-required area must be RUMENA (2)!"
    assert np.all(np.isnan(sc[0:mh, 0:mw])), "RUMENA area MUST be excluded (NaN) from automatic Mode 1 MCDA!"


def test_06_unadopted_future_oppn_excluded_mode1() -> None:
    """6. Area with unadopted future OPPN -> excluded (RDEČA or SIVA) in Mode 1."""
    bundle, e = _build_synthetic_bundle()
    opn_gdf = gpd.GeoDataFrame(
        [{"PNRP": "SS", "EUP": "OPPN-01", "geometry": box(e["x0"], e["y0"], e["x1"], e["y1"])}],
        crs="EPSG:3794",
    )
    mcda_res = mc.run_mcda_analysis(bundle, mode="compliant", building_typology="A", opn_gdf=opn_gdf)
    pgrid = np.asarray(mcda_res["permissibility_result"]["permissibility_class"].values)
    assert not np.any(pgrid == 1), "Unadopted OPPN zone must NEVER be ZELENA (1)!"
    assert mcda_res["candidate_sites"] == []


def test_07_typology_a_allowed_c_disallowed() -> None:
    """7. Individual houses (A) allowed, multi-family (C) disallowed on SSe/SK -> A passes, C excluded/marked Nedopustna."""
    bundle, e = _build_synthetic_bundle()
    opn_gdf = gpd.GeoDataFrame(
        [{"PNRP": "SSe", "EUP": "SV-10", "geometry": box(e["x0"], e["y0"], e["x1"], e["y1"])}],
        crs="EPSG:3794",
    )
    perm_a = op.evaluate_permissibility_map(bundle, building_typology="A", opn_gdf=opn_gdf)
    perm_c = op.evaluate_permissibility_map(bundle, building_typology="C", opn_gdf=opn_gdf)
    assert np.all(np.asarray(perm_a["permissibility_class"].values) == 1)
    assert np.all(np.asarray(perm_c["permissibility_class"].values) == 3)

    sse_rule = op.resolve_pip_rule("SSe")
    sse_rule["has_official_opn"] = True
    site = m3.build_site_info_from_polygon(box(e["x0"] + 50, e["y0"] + 50, e["x0"] + 200, e["y0"] + 200), is_d96=True)
    gen = m3.generate_settlement_concepts(site, bundle, app_mode="compliant", pip_rule=sse_rule)
    assert gen["concepts"]["A"]["is_permissible"] is True and len(gen["concepts"]["A"]["proposed_buildings"]) >= 1
    assert gen["concepts"]["C"]["is_permissible"] is False and gen["concepts"]["C"]["status_sl"] == "Nedopustna"
    assert gen["concepts"]["C"]["proposed_buildings"] == []


def test_08_requested_floors_exceed_pip_limit_mode1() -> None:
    """8. Requested floors (4 / P+3) exceed PIP limit (max 2) -> warning + clamping triggered in Mode 1."""
    bundle, e = _build_synthetic_bundle()
    sse_rule = op.resolve_pip_rule("SSe")
    sse_rule["has_official_opn"] = True
    req = m3.SettlementDesignParams(floors_override="P+3", target_units=10, is_custom_polygon=True, app_mode="compliant", pip_rule=sse_rule)
    chk = m3.check_pip_parameter_conflicts(req, sse_rule, app_mode="compliant")
    assert chk["has_conflicts"] is True
    assert any(c["field"] == "floors_override" for c in chk["conflicts"])
    assert chk["adapted_params"].floors_override == "P+1"

    site = m3.build_site_info_from_polygon(box(e["x0"] + 50, e["y0"] + 50, e["x0"] + 200, e["y0"] + 200), is_d96=True)
    gen = m3.generate_settlement_concepts(site, bundle, params=req, app_mode="compliant", pip_rule=sse_rule)
    assert all(b["floors"] <= 2 for b in gen["concepts"]["A"]["proposed_buildings"])


def test_09_official_opn_unavailable_mode1_and_mode2() -> None:
    """9. Official OPN unavailable -> Mode 1 marks SIVA (no proxy legal proof); Mode 2 runs standalone MCDA without labeling as OPN eval."""
    bundle, _e = _build_synthetic_bundle()
    orig_fetch = op.fetch_github_release_opn_path
    op.fetch_github_release_opn_path = lambda *a, **kw: None
    try:
        m1 = mc.run_mcda_analysis(bundle, mode="compliant", building_typology="A", opn_gdf=None)
        assert m1["candidate_sites"] == []
        assert m1["permissibility_result"]["has_official_opn"] is False
        assert np.all(np.asarray(m1["permissibility_result"]["permissibility_class"].values) == 4)

        m2 = mc.run_mcda_analysis(bundle, mode="evaluate_opn", opn_gdf=None)
        assert len(m2["candidate_sites"]) >= 1
        opn_eval = op.run_opn_comparison(bundle, m2, opn_gdf=None, mode="evaluate_opn")
        assert opn_eval["is_actual_opn_evaluation"] is False
    finally:
        op.fetch_github_release_opn_path = orig_fetch


def test_10_missing_protection_regime_explicitly_marked() -> None:
    """10. Missing data for a specific protection regime (Natura 2000, VVO, cultural heritage) -> explicitly marked missing_data."""
    bundle, e = _build_synthetic_bundle()
    opn_gdf = gpd.GeoDataFrame(
        [{"PNRP": "SS", "EUP": "SV-01", "geometry": box(e["x0"], e["y0"], e["x1"], e["y1"])}],
        crs="EPSG:3794",
    )
    perm = op.evaluate_permissibility_map(bundle, building_typology="A", opn_gdf=opn_gdf)
    by_key = {r["key"]: r for r in perm["regime_summary"]}
    for missing_k in ("vvo", "natura2000", "cultural_heritage", "utility_corridors", "dpn"):
        assert by_key[missing_k]["legal_status"] == "missing_data", f"Expected {missing_k} to be missing_data!"


def test_11_mode_switch_clears_stale_session_results() -> None:
    """11. User switches operating mode -> stale session results cleared cleanly."""
    import streamlit as st
    import app as app_mod

    st.session_state["app_mode"] = "compliant"
    st.session_state["mcda_result"] = {"dummy": 1}
    st.session_state["opn_result"] = {"dummy": 2}
    st.session_state["permissibility_result"] = {"dummy": 3}
    st.session_state["model_3d_result"] = {"dummy": 4}
    st.session_state["_model_3d_cache"] = {"k": "v"}
    st.session_state["_benchmark_top5_cache"] = {"b": "v"}
    st.session_state["active_topology_report"] = {"t": 1}
    st.session_state["mcda_sensitivity_result"] = {"s": 1}
    st.session_state["selected_candidate_site"] = {"rank": 1}
    st.session_state["overlay_cache"] = {"ov": 1}

    app_mod._clear_mode_dependent_caches()
    for k in (
        "mcda_result",
        "opn_result",
        "permissibility_result",
        "model_3d_result",
        "active_topology_report",
        "mcda_sensitivity_result",
        "selected_candidate_site",
    ):
        assert st.session_state[k] is None, f"Stale key {k} was not cleared!"
    assert st.session_state["_model_3d_cache"] == {}
    assert st.session_state["_benchmark_top5_cache"] == {}
    assert st.session_state["overlay_cache"] == {}


def test_12_ai_assistant_blocks_settlement_on_excluded_area_mode1() -> None:
    """12. AI Assistant tries to generate a settlement on an excluded area in Mode 1 -> blocked with clear explanation."""
    bundle, e = _build_synthetic_bundle()
    k1_gdf = gpd.GeoDataFrame(
        [{"PNRP": "K1", "EUP": "SV-K1", "geometry": box(e["x0"], e["y0"], e["x1"], e["y1"])}],
        crs="EPSG:3794",
    )
    route = {
        "action": "model_3d",
        "place": {"name": "Šempeter–Vrtojba", "lat": 45.9275, "lon": 13.6408, "municipality_key": "sempeter_vrtojba"},
        "place_name": "Šempeter–Vrtojba",
    }
    exec_res = ai.execute_geonaselje_plan(
        route,
        active_bundle=bundle,
        opn_gdf=k1_gdf,
        app_mode="compliant",
        building_typology="A",
    )
    assert exec_res["blocked_by_mode1"] is True, "AI executor MUST set blocked_by_mode1=True on K1-only area!"
    assert exec_res["ran_model_3d"] is False
    assert exec_res["model_3d_result"] is None

    reply = ai.generate_geonaselje_reply(
        "Izdelaj 3D zasnovo naselja na tem območju",
        route,
        bundle=exec_res["bundle"],
        mcda_result=exec_res["mcda_result"],
        module_note=exec_res["module_note"],
        app_mode="compliant",
        blocked_by_mode1=exec_res["blocked_by_mode1"],
    )
    assert reply["blocked_by_mode1"] is True
    assert "blokirano" in reply["reply_md"].lower() or "ni bilo mogoče" in reply["reply_md"].lower()


def run_all_tests() -> int:
    # Syntax compile check across all repo Python files
    py_files = sorted(glob.glob(str(REPO_ROOT / "*.py")))
    for pf in py_files:
        py_compile.compile(pf, doraise=True)
    print(f"[PASS] 00. py_compile verified {len(py_files)} Python files with 0 syntax errors.")

    tests = [
        ("01. Narisan poligon na prepovedanem zemljišču (K1) -> blokirano v Načinu 1", test_01_drawn_polygon_prohibited_blocked_mode1),
        ("02. Narisan poligon na stanovanjskem zemljišču (SS) brez ovir -> dovoljeno v Načinu 1", test_02_drawn_polygon_residential_allowed_mode1),
        ("03. Delno stanovanjski (SS) / delno kmetijski (K1) poligon -> brez dvojnega štetja, stavbe le v SS", test_03_drawn_polygon_split_residential_agricultural),
        ("04. Poplavna prepoved (DRSV) -> RDEČA, uteži MCDA je v Načinu 1 ne morejo preglasiti", test_04_flood_prohibition_cannot_be_overridden_mode1),
        ("05. Območje s potrebnim soglasjem (VVO) -> RUMENA, izključeno iz samodejnega izbora v Načinu 1", test_05_consent_required_area_rumena_excluded_mode1),
        ("06. Nesprejeti predvideni OPPN -> izključeno v Načinu 1", test_06_unadopted_future_oppn_excluded_mode1),
        ("07. Individualne hiše (A) dopustne, bloki (C) nedopustni (SSe) -> A uspe, C Nedopustna", test_07_typology_a_allowed_c_disallowed),
        ("08. Zahtevana etažnost (4 et.) presega PIP (max 2) -> opozorilo in omejitev v Načinu 1", test_08_requested_floors_exceed_pip_limit_mode1),
        ("09. Manjkajoči uradni OPN -> Način 1 = SIVA (brez proxy); Način 2 = neodvisna MCDA brez oznake OPN", test_09_official_opn_unavailable_mode1_and_mode2),
        ("10. Manjkajoči podatki za varstveni režim -> izrecno označeno kot missing_data", test_10_missing_protection_regime_explicitly_marked),
        ("11. Preklop načina delovanja -> zastareli rezultati v seji se počistijo", test_11_mode_switch_clears_stale_session_results),
        ("12. AI Pomočnik poskusi generirati naselje na izključenem območju v Načinu 1 -> blokirano z razlago", test_12_ai_assistant_blocks_settlement_on_excluded_area_mode1),
    ]

    passed = 0
    failed = 0
    for label, fn in tests:
        try:
            fn()
            print(f"[PASS] {label}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {label} -> {type(exc).__name__}: {exc}")
            failed += 1

    print(f"\nSUMMARY: {passed}/{len(tests)} scenarios PASSED, {failed} FAILED.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_all_tests())
