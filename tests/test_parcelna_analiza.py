"""
Automated edge-case, AI intent routing, PDF export, and cross-output consistency tests
for GeoNaselje 3D Parcel Comparison (Parts 1-3).

Run:
    python3 tests/test_parcelna_analiza.py
"""

from __future__ import annotations

import ast
import glob
import os
import py_compile
import sys
from collections import Counter

import geopandas as gpd
import numpy as np
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

# Ensure repository root is importable
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import ai_pomocnik as ai
import kartografija as kart
import parcelna_analiza as pa


def _make_synthetic_bundle() -> tuple[dict, gpd.GeoDataFrame, float, float]:
    """Build a compact deterministic D96/TM spatial bundle with a flat west zone and a steep east zone."""
    x0, y0 = 460000.0, 100000.0
    res = 5.0
    nx, ny = 90, 60  # 450 x 300 m
    xs = x0 + (np.arange(nx) + 0.5) * res
    ys = (y0 + ny * res) - (np.arange(ny) + 0.5) * res
    XX, _YY = np.meshgrid(xs, ys)

    # Flat left (x < 460220, ~1 deg) and steep right (x >= 460220, ~21 deg)
    elev = np.where(XX < 460220.0, 300.0 + 0.015 * (XX - x0), 303.3 + 0.38 * (XX - 460220.0)).astype(np.float32)
    slope = np.where(XX < 460220.0, 1.0, 21.0).astype(np.float32)
    solar_idx = np.where(XX < 460220.0, 84.0, 62.0).astype(np.float32)
    zeros = np.zeros_like(elev, dtype=np.float32)
    dist_roads = np.full_like(elev, 25.0, dtype=np.float32)
    dist_svc = np.full_like(elev, 320.0, dtype=np.float32)
    dist_bu = np.full_like(elev, 90.0, dtype=np.float32)

    def _da(arr: np.ndarray) -> xr.DataArray:
        return xr.DataArray(arr, dims=("y", "x"), coords={"y": ys, "x": xs})

    mg = {
        "x_coords": xs,
        "y_coords": ys,
        "bbox_3794": (x0, y0, x0 + nx * res, y0 + ny * res),
        "transform": from_origin(x0, y0 + ny * res, res, res),
        "center_lat": 46.05,
        "center_lon": 14.50,
        "resolution_m": res,
        "municipality_label": "Šempeter–Vrtojba",
        "municipality_key": "sempeter_vrtojba",
        "mode_label_sl": "Sintetični testni DMR (D96/TM)",
    }

    opn_gdf = gpd.GeoDataFrame(
        [
            {"PNRP_OZNAKA": "SS", "EUP_OZNAKA": "EUP-SS-1", "geometry": box(x0, y0, x0 + 360, y0 + 300)},
            {"PNRP_OZNAKA": "K1", "EUP_OZNAKA": "EUP-K1-1", "geometry": box(x0 + 360, y0, x0 + 450, y0 + 300)},
        ],
        crs="EPSG:3794",
    )

    bundle = {
        "master_grid": mg,
        "municipality": "Šempeter–Vrtojba",
        "osm_available": True,
        "dem_source": "Testni DMR 5 m (D96/TM)",
        "flood_provenance": "Informativni model (DEM)",
        "landslide_provenance": "Informativni model (DEM)",
        "stats": {
            "area_ha": round((nx * res * ny * res) / 10000.0, 2),
            "elev_min_m": float(np.min(elev)),
            "elev_max_m": float(np.max(elev)),
            "elev_mean_m": float(np.mean(elev)),
            "slope_mean_deg": float(np.mean(slope)),
            "solar_mean": float(np.mean(solar_idx)),
            "osm_roads": 14,
            "osm_services": 9,
            "osm_buildings": 18,
            "dist_roads_median_m": 25.0,
            "dist_services_median_m": 320.0,
        },
        "rasters": {
            "elevation_m": _da(elev),
            "slope_deg": _da(slope),
            "solar_index": _da(solar_idx),
            "flood_hazard_score": _da(zeros),
            "landslide_hazard_score": _da(zeros),
            "dist_roads_m": _da(dist_roads),
            "dist_services_m": _da(dist_svc),
            "dist_builtup_m": _da(dist_bu),
        },
        "vectors": {"buildings": [], "opn_gdf": opn_gdf},
    }
    return bundle, opn_gdf, x0, y0


def test_01_py_compile_all_repo_files() -> None:
    py_files = sorted(glob.glob(os.path.join(REPO_ROOT, "*.py")))
    assert len(py_files) >= 10, "Expected >= 10 Python files in repo root"
    for fp in py_files:
        py_compile.compile(fp, doraise=True)
    print(f"[PASS] 01. py_compile verified {len(py_files)} root Python files with 0 syntax errors.")


def test_02_weights_presets_and_cost_scenarios() -> None:
    assert len(pa.PARCEL_CRITERIA_KEYS) == 8
    assert abs(sum(pa.DEFAULT_PARCEL_WEIGHTS.values()) - 100.0) < 1e-6
    assert len(pa.PARCEL_PRESET_SCENARIOS) == 6
    for pk, pv in pa.PARCEL_PRESET_SCENARIOS.items():
        assert abs(sum(pv["weights"].values()) - 100.0) < 1e-6, f"Preset {pk} must sum to 100%"

    # Missing OSM/GJI must strictly stay None / "Neznano"
    c = pa.estimate_parcel_costs(
        total_area_m2=800.0,
        usable_area_m2=750.0,
        cut_m3=110.0,
        fill_m3=75.0,
        mean_slope_deg=14.0,
        max_cut_depth_m=1.8,
        road_distance_m=None,
        asking_price_eur=100000.0,
        manual_utilities_eur=None,
    )
    assert c["base"]["driveway_eur"] is None and pa.fmt_eur(c["base"]["driveway_eur"]) == "Neznano"
    assert c["base"]["utilities_eur"] is None and pa.fmt_eur(c["base"]["utilities_eur"]) == "Neznano"
    assert c["retaining_wall_needed"] is True and c["base"]["retaining_wall_eur"] > 0.0
    for fld in ("earthworks_cut_fill_eur", "soil_balance_haulage_eur", "retaining_wall_eur", "prep_cost_eur", "total_cost_eur"):
        assert c["optimistic"][fld] <= c["base"][fld] <= c["pessimistic"][fld]
    print("[PASS] 02. 8-criteria weights, 6 presets (100%), Neznano fallbacks, and 3-scenario cost monotonicity.")


def test_03_edge_cases_small_narrow_irregular_steep() -> None:
    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()
    hs = pa.HouseSpec(width_m=12.0, length_m=10.0, floors=2, height_m=7.5, setback_m=4.0)

    # 1. Small parcel: 14x14m (196 m²) -> inner after 4m setback = 6x6m (36 m²) -> CANNOT FIT
    p_small = box(x0 + 10, y0 + 20, x0 + 24, y0 + 34)
    # 2. Narrow parcel: 14x60m (840 m²) -> inner width = 6m < 10m -> CANNOT FIT
    p_narrow = box(x0 + 40, y0 + 20, x0 + 54, y0 + 80)
    # 3. Irregular non-convex L-shaped parcel (large bottom wing 34x26m + narrow vertical arm 10x24m)
    p_lshape = Polygon([
        (x0 + 80, y0 + 20),
        (x0 + 114, y0 + 20),
        (x0 + 114, y0 + 46),
        (x0 + 90, y0 + 46),
        (x0 + 90, y0 + 70),
        (x0 + 80, y0 + 70),
        (x0 + 80, y0 + 20),
    ])
    # 4. Steep parcel (~21 deg) 30x30m cheaper (72,000 €) vs. flat L-shape (96,000 €)
    p_steep = box(x0 + 240, y0 + 20, x0 + 270, y0 + 50)

    parcels = [
        {"name": "Majhna parcela", "polygon_d96": p_small, "asking_price_eur": 45000.0},
        {"name": "Ozka parcela", "polygon_d96": p_narrow, "asking_price_eur": 68000.0},
        {"name": "Nepravilna L-parcela (ravna)", "polygon_d96": p_lshape, "asking_price_eur": 96000.0},
        {"name": "Strma parcela (pobočje)", "polygon_d96": p_steep, "asking_price_eur": 72000.0},
    ]

    res = pa.compare_parcels_2d_vs_3d(
        parcels,
        bundle,
        weights=pa.PARCEL_PRESET_SCENARIOS["uravnotezena_izbira"]["weights"],
        house_spec=hs,
        app_mode="compliant",
        opn_gdf=opn_gdf,
    )
    by_n = {r["name"]: r for r in res["parcels_ordered_3d"]}

    # Small & narrow MUST be rejected
    assert by_n["Majhna parcela"]["placement_3d"]["fits"] is False
    assert by_n["Majhna parcela"]["placement_3d"]["fit_status_sl"] == "Ni mogoče umestiti"
    assert by_n["Majhna parcela"]["rank_3d"] is None

    assert by_n["Ozka parcela"]["placement_3d"]["fits"] is False
    assert by_n["Ozka parcela"]["placement_3d"]["fit_status_sl"] == "Ni mogoče umestiti"
    assert by_n["Ozka parcela"]["rank_3d"] is None

    # Irregular L-shape MUST fit STRICTLY inside valid interior polygon (never crossing cutout!)
    l_res = by_n["Nepravilna L-parcela (ravna)"]
    assert l_res["placement_3d"]["fits"] is True
    h_poly = l_res["placement_3d"]["house_poly_d96"]
    assert p_lshape.contains(h_poly), "House must lie strictly inside the non-convex L-shaped parcel!"
    assert p_lshape.buffer(-hs.setback_m + 0.1).contains(h_poly), "House must respect 4 m setback inside L-shape!"

    # Steep parcel MUST have significantly higher earthworks + retaining wall needed
    s_res = by_n["Strma parcela (pobočje)"]
    assert s_res["placement_3d"]["fits"] is True
    assert s_res["placement_3d"]["total_earthworks_m3"] > l_res["placement_3d"]["total_earthworks_m3"] * 5.0
    assert s_res["cost_3d"]["retaining_wall_needed"] is True
    assert res["winner"]["name"] == "Nepravilna L-parcela (ravna)"

    print("[PASS] 03. Edge cases verified: small (non-fit), narrow (non-fit), non-convex L-shape (strict interior fit), steep (high earthworks + retaining wall).")


def test_04_no_parcel_fits_case() -> None:
    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()
    hs = pa.HouseSpec(width_m=12.0, length_m=10.0, setback_m=4.0)
    parcels = [
        {"name": "Premajhna A", "polygon_d96": box(x0 + 10, y0 + 10, x0 + 22, y0 + 22), "asking_price_eur": 40000.0},
        {"name": "Prepovedana K1", "polygon_d96": box(x0 + 380, y0 + 10, x0 + 410, y0 + 40), "asking_price_eur": 50000.0},
    ]
    res = pa.compare_parcels_2d_vs_3d(parcels, bundle, house_spec=hs, app_mode="compliant", opn_gdf=opn_gdf)
    assert res["winner"] is None
    assert res["recommendation"]["has_winner"] is False
    assert "Nobena" in res["recommendation"]["headline_sl"]
    assert "Premajhna A" in res["recommendation"]["narrative_md"]
    assert "Prepovedana K1" in res["recommendation"]["narrative_md"]
    print("[PASS] 04. Zero-feasible-parcels case handled with clear Slovenian explanation for every parcel.")


def test_05_cross_output_consistency_and_pdf_export() -> None:
    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()
    hs = pa.HouseSpec(width_m=12.0, length_m=10.0, floors=2, height_m=7.5, setback_m=4.0)
    parcels = [
        {"name": "Parcela Ravnina", "polygon_d96": box(x0 + 20, y0 + 40, x0 + 52, y0 + 72), "asking_price_eur": 105000.0},
        {"name": "Parcela Pobočje", "polygon_d96": box(x0 + 240, y0 + 40, x0 + 272, y0 + 72), "asking_price_eur": 82000.0},
    ]
    res = pa.compare_parcels_2d_vs_3d(parcels, bundle, house_spec=hs, app_mode="compliant", opn_gdf=opn_gdf)

    # Cross-output consistency between comparison_df, parcels_ordered_3d, house GeoJSON, and PDF payload
    df = res["comparison_df"]
    pdf_payload = kart.build_parcel_pdf_report_payload(res)
    assert len(pdf_payload["summary_rows"]) == len(res["parcels_ordered_3d"]) == len(df)
    assert pdf_payload["winner_name"] == res["winner"]["name"]
    assert pdf_payload["winner_score_3d"] == res["winner"]["score_3d"]

    for i, r in enumerate(res["parcels_ordered_3d"]):
        row_df = df.iloc[i]
        row_pdf = pdf_payload["summary_rows"][i]
        assert row_df["Parcela"] == r["name"] == row_pdf[0]
        assert abs(float(row_df["Površina parcele [m²]"]) - r["total_area_m2"]) < 1e-6
        assert abs(float(row_df["Ocena 2D-analize"]) - r["score_2d"]) < 1e-6
        assert abs(float(row_df["Ocena po 3D-modeliranju"]) - r["score_3d"]) < 1e-6
        assert abs(float(row_df["Skupni ocenjeni stroški [€]"]) - r["cost_3d"]["base"]["total_cost_eur"]) < 1e-6
        assert r["placement_3d"]["house_poly_wgs84"] is not None
        assert f"{r['score_2d']:.1f} → {r['score_3d']:.1f}" == row_pdf[7]

    # Generate full ReportLab PDF with parcel comparison section and verify valid %PDF output
    pdf_bytes = kart.build_full_elaborat_pdf(
        bundle,
        parcel_comparison_result=res,
        app_mode="compliant",
    )
    assert isinstance(pdf_bytes, (bytes, bytearray)) and pdf_bytes[:4] == b"%PDF" and len(pdf_bytes) > 15000
    assert kart.get_elaborat_pdf_filename(bundle) == "geonaselje_3d_elaborat_sempeter_vrtojba.pdf"
    print(f"[PASS] 05. Cross-output consistency verified + valid PDF generated ({len(pdf_bytes):,} bytes, dynamic slug).")


def test_06_ai_assistant_5_parcel_prompts() -> None:
    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()
    parcels = [
        {"name": "Parcela A", "polygon_d96": box(x0 + 20, y0 + 40, x0 + 52, y0 + 72), "asking_price_eur": 98000.0},
        {"name": "Parcela B", "polygon_d96": box(x0 + 240, y0 + 40, x0 + 272, y0 + 72), "asking_price_eur": 78000.0},
        {"name": "Parcela C", "polygon_d96": box(x0 + 80, y0 + 40, x0 + 94, y0 + 100), "asking_price_eur": 72000.0},
    ]

    # Prompt 1: Find suitable parcel for family house in Šempeter–Vrtojba
    r1 = ai._route_geonaselje_local("Poišči mi primerno parcelo za gradnjo družinske hiše v občini Šempeter–Vrtojba.")
    assert r1["action"] == "run_mcda", f"Prompt 1 routed to {r1['action']}"
    assert r1["building_typology"] == "A"
    assert "empeter" in r1["place_name"].lower()

    # Prompt 2: Compare these three parcels and find lowest total cost
    p2_txt = "Primerjaj te tri parcele in ugotovi, katera ima najnižje skupne stroške."
    r2 = ai._route_geonaselje_local(p2_txt, active_bundle=bundle)
    assert r2["action"] == "compare_parcels", f"Prompt 2 routed to {r2['action']}"
    assert r2["parcel_preset"] == "najnizji_skupni_stroski"
    ex2 = ai.execute_geonaselje_plan(r2, active_bundle=bundle, active_parcels=parcels, opn_gdf=opn_gdf)
    rep2 = ai.generate_geonaselje_reply(p2_txt, r2, bundle=bundle, parcel_result=ex2["parcel_result"])
    assert "Parcela A" in rep2["reply_md"] and "Parcela B" in rep2["reply_md"] and "€" in rep2["reply_md"]

    # Prompt 3: Can I place a 12 x 10 m house on this parcel?
    p3_txt = "Ali lahko na tej parceli postavim hišo velikosti 12 × 10 metrov?"
    r3 = ai._route_geonaselje_local(p3_txt, active_bundle=bundle)
    assert r3["action"] == "check_house_fit", f"Prompt 3 routed to {r3['action']}"
    assert r3["house_width_m"] == 12.0 and r3["house_length_m"] == 10.0
    ex3 = ai.execute_geonaselje_plan(r3, active_bundle=bundle, active_parcels=[parcels[0]], opn_gdf=opn_gdf)
    rep3 = ai.generate_geonaselje_reply(p3_txt, r3, bundle=bundle, parcel_result=ex3["parcel_result"])
    assert "Da — hišo velikosti **12 × 10 m**" in rep3["reply_md"]
    # Also test narrow parcel rejection via AI!
    ex3_no = ai.execute_geonaselje_plan(r3, active_bundle=bundle, active_parcels=[parcels[2]], opn_gdf=opn_gdf)
    rep3_no = ai.generate_geonaselje_reply(p3_txt, r3, bundle=bundle, parcel_result=ex3_no["parcel_result"])
    assert "Ni mogoče umestiti" in rep3_no["reply_md"]

    # Prompt 4: How should I orient the house for best solar exposure?
    p4_txt = "Kako moram obrniti hišo, da bo najbolje osončena?"
    r4 = ai._route_geonaselje_local(p4_txt, active_bundle=bundle)
    assert r4["action"] == "optimize_house_orientation", f"Prompt 4 routed to {r4['action']}"
    ex4 = ai.execute_geonaselje_plan(r4, active_bundle=bundle, active_parcels=[parcels[0]], opn_gdf=opn_gdf)
    rep4 = ai.generate_geonaselje_reply(p4_txt, r4, bundle=bundle, parcel_result=ex4["parcel_result"])
    assert "h/dan" in rep4["reply_md"] and "orientacija" in rep4["reply_md"].lower()

    # Prompt 5: Cheaper parcel on slope vs. more expensive flat parcel?
    p5_txt = "Ali se mi bolj splača kupiti cenejšo parcelo na pobočju ali dražjo na ravnini?"
    r5 = ai._route_geonaselje_local(p5_txt, active_bundle=bundle)
    assert r5["action"] == "compare_slope_vs_flat", f"Prompt 5 routed to {r5['action']}"
    ex5 = ai.execute_geonaselje_plan(r5, active_bundle=bundle, active_parcels=parcels[:2], opn_gdf=opn_gdf)
    rep5 = ai.generate_geonaselje_reply(p5_txt, r5, bundle=bundle, parcel_result=ex5["parcel_result"])
    assert "Parcela A" in rep5["reply_md"] and "20.000 €" in rep5["reply_md"]

    # Also verify graceful clarification when NO parcels are loaded yet
    ex_empty = ai.execute_geonaselje_plan(r2, active_bundle=None, active_parcels=[])
    assert ex_empty["parcel_result"]["needs_clarification"] is True
    print("[PASS] 06. All 5 natural-language Slovenian AI prompts routed, executed on real data, and answered cleanly.")


def test_07_zero_duplicate_widget_keys_in_app() -> None:
    app_path = os.path.join(REPO_ROOT, "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename="app.py")
    keys = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "key" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    keys.append((kw.value.value, node.lineno))
    cnt = Counter(k for k, _ in keys)
    dups = {k: [ln for kk, ln in keys if kk == k] for k, c in cnt.items() if c > 1}
    assert not dups, f"Duplicate static widget keys found in app.py: {dups}"
    print(f"[PASS] 07. app.py widget key audit passed ({len(keys)} static keys, 0 duplicates).")


def test_08_viewshed_privacy_and_solstice_solar() -> None:
    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()
    cx, cy = x0 + 60.0, y0 + 120.0
    house_poly = box(cx - 6.0, cy - 5.0, cx + 6.0, cy + 5.0)

    # 1. Open-sky solstice test at lat 46.05° N: summer_sun_hours MUST exceed winter_sun_hours
    sol_open = pa.compute_solstice_sun_hours(house_poly, 300.9, bundle, house_height_m=7.5)
    assert sol_open["summer_sun_hours"] > sol_open["winter_sun_hours"] > 3.0, (
        f"Expected summer > winter > 3h at 46.05N, got summer={sol_open['summer_sun_hours']}, winter={sol_open['winter_sun_hours']}"
    )
    assert len(sol_open["hourly_winter"]) == len(sol_open["hourly_summer"]) >= 15

    # 2. Viewshed & privacy test: place a 12 m tall building 18 m directly South (azimuth 180°)
    south_blocker = box(cx - 12.0, cy - 26.0, cx + 12.0, cy - 16.0)
    bundle["vectors"]["buildings"] = [{"poly_d96": south_blocker, "height_m": 12.0}]

    vw = pa.compute_parcel_viewshed_and_privacy((cx, cy), 300.9, bundle, house_poly_d96=house_poly)
    az_180 = next(p for p in vw["azimuth_profile"] if p["azimuth_deg"] == 180)
    assert az_180["blocker_type"] == "building", f"Expected southern azimuth blocked by building, got {az_180}"
    assert az_180["unobstructed_dist_m"] <= 20.0, f"Expected close hit <= 20m, got {az_180['unobstructed_dist_m']}"
    assert vw["juzni_razgled_pct"] < 100.0
    assert vw["close_buildings_40m"] >= 1
    assert vw["zasebnost_ocena"] < 100.0

    # 3. Plotly figures & comparison_df solstice columns
    fig_vw = pa.build_viewshed_polar_figure(vw, parcel_name="Testna parcela")
    fig_sol = pa.build_solstice_comparison_figure(sol_open, parcel_name="Testna parcela")
    assert len(fig_vw.data) >= 1 and len(fig_sol.data) == 2

    res_cmp = pa.compare_parcels_2d_vs_3d(
        [{"name": "Parcela S", "polygon_d96": box(cx - 18, cy - 18, cx + 18, cy + 18), "asking_price_eur": 90000.0}],
        bundle,
        house_spec=pa.HouseSpec(width_m=12.0, length_m=10.0, setback_m=4.0),
        app_mode="compliant",
        opn_gdf=opn_gdf,
    )
    assert "Zimsko sonce (21. 12.) [h]" in res_cmp["comparison_df"].columns
    assert "Poletno sonce (21. 6.) [h]" in res_cmp["comparison_df"].columns
    print(
        f"[PASS] 08. Viewshed & solstice verified: summer={sol_open['summer_sun_hours']}h > winter={sol_open['winter_sun_hours']}h; "
        f"south blocker hit at {az_180['unobstructed_dist_m']}m, privacy={vw['zasebnost_ocena']}/100."
    )


def test_09_driveway_least_cost_and_breakeven() -> None:
    from shapely.geometry import LineString

    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()

    # 1. Build a DEM with a 18 m tall steep wall directly between road (x0+30, y0+150) and house (x0+130, y0+150)
    # Wall sits at x in [x0+70..x0+95], y in [y0+130..y0+170] — flat ground around y < y0+125 or y > y0+175!
    mg = bundle["master_grid"]
    XX, YY = np.meshgrid(mg["x_coords"], mg["y_coords"])
    wall_elev = np.full_like(XX, 300.0, dtype=np.float32)
    in_wall = (XX >= x0 + 70.0) & (XX <= x0 + 95.0) & (YY >= y0 + 130.0) & (YY <= y0 + 170.0)
    wall_elev[in_wall] = 318.0
    b_wall = dict(bundle)
    b_wall["rasters"] = dict(bundle["rasters"])
    b_wall["rasters"]["elevation_m"] = xr.DataArray(wall_elev, dims=("y", "x"), coords={"y": mg["y_coords"], "x": mg["x_coords"]})
    b_wall["vectors"] = dict(bundle["vectors"])
    b_wall["vectors"]["roads"] = [LineString([(x0 + 30.0, y0 + 100.0), (x0 + 30.0, y0 + 200.0)])]

    drv = pa.compute_driveway_route((x0 + 130.0, y0 + 150.0), b_wall)
    assert drv["status"] == "ok", f"Expected status='ok', got {drv['status']}"
    assert drv["route_length_m"] > drv["straight_line_m"] + 3.0, (
        f"Route should detour around steep wall: len={drv['route_length_m']} vs straight={drv['straight_line_m']}"
    )
    assert drv["max_slope_pct"] < 15.0, f"Detoured route should avoid 18m wall, got max_slope_pct={drv['max_slope_pct']}%"
    assert len(drv["route_coords_wgs84"]) >= 4
    fig_drv = pa.build_driveway_profile_figure(drv, parcel_name="Testna parcela")
    assert len(fig_drv.data) == 1

    # 2. OSM unavailable -> honest missing_data
    b_no_osm = dict(b_wall)
    b_no_osm["osm_available"] = False
    drv_miss = pa.compute_driveway_route((x0 + 130.0, y0 + 150.0), b_no_osm)
    assert drv_miss["status"] == "missing_data" and drv_miss["route_length_m"] is None

    # 3. Break-Even calculator: cheaper steep parcel (90,000 €) vs. pricier flat parcel (96,000 €)
    # Steep parcel has ~100 m³ more earthworks -> crossing should occur around ~50-70 €/m³!
    parcels = [
        {"name": "Ravna parcela", "polygon_d96": box(x0 + 20, y0 + 40, x0 + 52, y0 + 72), "asking_price_eur": 96000.0},
        {"name": "Strma parcela", "polygon_d96": box(x0 + 240, y0 + 40, x0 + 272, y0 + 72), "asking_price_eur": 89000.0},
    ]
    cmp_res = pa.compare_parcels_2d_vs_3d(
        parcels,
        bundle,
        house_spec=pa.HouseSpec(width_m=12.0, length_m=10.0, setback_m=4.0),
        app_mode="compliant",
        opn_gdf=opn_gdf,
    )
    be = pa.compute_parcel_breakeven(cmp_res, parameter="excavation")
    assert be["status"] == "ok" and len(be["crossings"]) == 1, f"Expected exact crossing, got {be}"
    bx = be["crossings"][0]["breakeven_x"]
    s0, s1 = be["series"][0], be["series"][1]
    c0_at_bx = s0["fixed_eur"] + s0["coeff"] * bx
    c1_at_bx = s1["fixed_eur"] + s1["coeff"] * bx
    assert abs(c0_at_bx - c1_at_bx) < 5.0, f"Break-even math mismatch: {c0_at_bx} vs {c1_at_bx}"
    fig_be = pa.build_breakeven_figure(be)
    assert len(fig_be.data) >= 3
    print(
        f"[PASS] 09. Driveway & break-even verified: detour len={drv['route_length_m']}m (straight {drv['straight_line_m']}m, "
        f"max slope {drv['max_slope_pct']}%); break-even at {bx:.1f} €/m³."
    )


def test_10_sky_photo_and_field_parcel_card_pdf() -> None:
    import io
    import re
    from PIL import Image
    import sky_photo as sp

    # 1. Synthetic photo: top 55% blue sky (110, 175, 240), bottom 45% dark green trees (30, 75, 28)
    h, w = 240, 320
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    split = int(0.55 * h)
    arr[:split, :, :] = [110, 175, 240]
    arr[split:, :, :] = [30, 75, 28]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")

    sky_res = sp.analyze_sky_photo(buf.getvalue(), sensitivity=0.0, view_azimuth_deg=180.0, photo_mode="horizon")
    assert 45.0 <= sky_res["open_sky_pct"] <= 65.0, f"Expected ~55% open sky, got {sky_res['open_sky_pct']}%"
    assert sky_res["overlay_png_bytes"][:4] == b"\x89PNG"
    assert len(sky_res["azimuth_deg_list"]) == 36
    fig_sky = sp.build_sky_horizon_profile_figure(sky_res)
    assert len(fig_sky.data) == 1

    # 2. Strictly 1-page Field Parcel Card PDF with Slovenian diacritics
    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()
    cmp_res = pa.compare_parcels_2d_vs_3d(
        [{"name": "Parcela Šempeter ČŽŠ", "polygon_d96": box(x0 + 20, y0 + 40, x0 + 52, y0 + 72), "asking_price_eur": 92000.0}],
        bundle,
        house_spec=pa.HouseSpec(width_m=12.0, length_m=10.0, setback_m=4.0),
        app_mode="compliant",
        opn_gdf=opn_gdf,
    )
    rec0 = cmp_res["parcels_ordered_3d"][0]
    card_pdf = kart.render_field_parcel_card_pdf(rec0, bundle)
    assert isinstance(card_pdf, (bytes, bytearray)) and card_pdf[:4] == b"%PDF" and len(card_pdf) > 10000
    # Verify strictly 1 page in ReportLab PDF structure (/Type /Page not followed by 's')
    n_pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", card_pdf))
    assert n_pages == 1, f"Field parcel card MUST be strictly 1 page, got {n_pages} pages!"
    print(
        f"[PASS] 10. Sky photo ({sky_res['open_sky_pct']:.1f}% open sky, PNG overlay ok) & "
        f"1-page Field Parcel Card PDF ({len(card_pdf):,} bytes, {n_pages} page) verified."
    )


def test_11_attribute_error_fixes_and_kataster_parcele() -> None:
    import json
    from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPolygon, Point, mapping
    import kataster_parcele as kp

    bundle, opn_gdf, x0, y0 = _make_synthetic_bundle()
    # Set resolution_m=20.0 on a copy to test coarse raster warning on small parcel
    b_test = dict(bundle)
    b_test["vectors"] = dict(bundle["vectors"])

    # 1. Road geometry AttributeError stress test: LineString + MultiLineString + GeometryCollection + None + dict
    b_test["vectors"]["roads"] = [
        None,
        {"geometry": None},
        LineString([(x0 + 15.0, y0 + 20.0), (x0 + 15.0, y0 + 100.0)]),
        MultiLineString([[(x0 + 10.0, y0 + 10.0), (x0 + 10.0, y0 + 50.0)], [(x0 + 12.0, y0 + 60.0), (x0 + 12.0, y0 + 90.0)]]),
        GeometryCollection([Point(x0 + 5.0, y0 + 5.0), LineString([(x0 + 18.0, y0 + 30.0), (x0 + 18.0, y0 + 80.0)])]),
    ]
    drv = pa.compute_driveway_route((x0 + 45.0, y0 + 55.0), b_test)
    assert drv["status"] == "ok" and drv["route_length_m"] is not None

    # MultiPolygon existing building in compute_solstice_sun_hours (must NOT raise AttributeError on .exterior)
    mp_bldg = MultiPolygon([box(x0 + 30, y0 + 20, x0 + 38, y0 + 28), box(x0 + 40, y0 + 20, x0 + 48, y0 + 28)])
    b_test["vectors"]["buildings"] = [{"poly_d96": mp_bldg, "height_m": 10.0}]
    sol_mp = pa.compute_solstice_sun_hours(box(x0 + 34, y0 + 40, x0 + 46, y0 + 50), 300.5, b_test)
    assert sol_mp["summer_sun_hours"] > sol_mp["winter_sun_hours"]

    # 2. Synthetic GeoJSON of real-style Slovenian parcels (compliant, small, partial SS/K1, prohibited K1)
    feats = [
        {
            "type": "Feature",
            "properties": {"PARC_ST": "101/1", "KO_IME": "Šempeter", "KO_ID": "2310"},
            "geometry": mapping(box(x0 + 20, y0 + 40, x0 + 50, y0 + 70)),  # 900 m², full SS -> ZELENA
        },
        {
            "type": "Feature",
            "properties": {"PARC_ST": "102/2", "KO_IME": "Šempeter", "KO_ID": "2310"},
            "geometry": mapping(box(x0 + 60, y0 + 40, x0 + 68, y0 + 48)),  # 64 m² -> small, triggers raster warning!
        },
        {
            "type": "Feature",
            "properties": {"PARC_ST": "103/3", "KO_IME": "Vrtojba", "KO_ID": "2311"},
            "geometry": mapping(box(x0 + 340, y0 + 40, x0 + 380, y0 + 70)),  # 1200 m² half SS (340..360), half K1 (360..380) -> partial!
        },
        {
            "type": "Feature",
            "properties": {"PARC_ST": "104/4", "KO_IME": "Črniče", "KO_ID": "2312"},
            "geometry": mapping(box(x0 + 385, y0 + 40, x0 + 415, y0 + 70)),  # 900 m² full K1 -> RDEČA
        },
    ]
    gj_bytes = json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False).encode("utf-8")
    loaded = kp.load_uploaded_cadastral_parcels(gj_bytes, "parcele_test.geojson")
    assert loaded["status"] == "ok" and loaded["count"] == 4

    # Mode B lookup helpers
    filt = kp.filter_parcels_by_ko_and_number(loaded["gdf"], ko_query="Šempeter", parcel_number_query="101")
    assert len(filt) == 1 and filt.iloc[0]["parcel_number"] == "101/1"

    # Full zonal + OPN compliance analysis (Mode 1)
    an = kp.analyze_cadastral_parcels(
        loaded["gdf"],
        b_test,
        requirements=kp.ParcelSearchRequirements(min_area_m2=400.0, min_usable_area_m2=300.0),
        app_mode="compliant",
        building_typology="A",
        opn_gdf=opn_gdf,
    )
    by_p = {r["parcel_number"]: r for r in an["records"]}
    assert by_p["101/1"]["legal_class"] == "ZELENA"
    assert by_p["104/4"]["legal_class"] == "RDEČA"
    assert by_p["103/3"]["is_partial_usable"] is True and 40.0 <= by_p["103/3"]["buildable_share_pct"] <= 60.0
    assert by_p["102/2"]["raster_res_warning_sl"] != "", "Small parcel must emit coarse raster resolution warning!"
    assert all(r["legal_class"] == "ZELENA" for r in an["recommended_records"])
    assert "104/4" not in [r["parcel_number"] for r in an["recommended_records"]]

    # Missing OPN -> SIVA in Mode 1 (never treated as absence of restriction!)
    import opn_primerjava as _op_mod
    b_no_opn = dict(b_test)
    b_no_opn["vectors"] = dict(b_test["vectors"])
    b_no_opn["vectors"]["opn_gdf"] = None
    _orig_gh = _op_mod.fetch_github_release_opn_path
    try:
        _op_mod.fetch_github_release_opn_path = lambda *a, **kw: None
        an_siva = kp.analyze_cadastral_parcels(loaded["gdf"].head(1), b_no_opn, app_mode="compliant", opn_gdf=None)
    finally:
        _op_mod.fetch_github_release_opn_path = _orig_gh
    assert an_siva["records"][0]["legal_class"] == "SIVA", f"Expected SIVA, got {an_siva['records'][0]['legal_class']}"
    assert len(an_siva["recommended_records"]) == 0
    print("[PASS] 11. Road/MultiPolygon AttributeError fixes & kataster_parcele (upload, zonal stats, partial, raster warning, ZELENA/RDEČA/SIVA) verified.")


def test_12_buildability_top5_rerank_and_settlement_clustering():
    """Verify Part 2: geometric buildability (spacious, narrow, L-shaped), Top-5 3D re-ranking & unknown price handling, and adjacent parcel clustering."""
    import kataster_parcele as kp

    bundle, _base_opn, x0, y0 = _make_synthetic_bundle()
    opn_gdf = gpd.GeoDataFrame(
        {"PNRP": ["SS", "K1"], "EUP": ["EUP-1", "EUP-2"]},
        geometry=[box(x0, y0, x0 + 380, y0 + 380), box(x0 + 380, y0, x0 + 480, y0 + 380)],
        crs="EPSG:3794",
    )

    # (a) Spacious rectangular parcel: 35 x 30 m = 1050 m² -> fits 12 x 10 m house + 2 PM + garden >= 150 m²
    p_spacious = box(x0 + 20, y0 + 20, x0 + 55, y0 + 50)
    b_sp = kp.check_parcel_buildability(
        p_spacious,
        bundle,
        house_width_m=12.0,
        house_length_m=10.0,
        min_setback_m=4.0,
        min_garden_m2=150.0,
        opn_gdf=opn_gdf,
    )
    assert b_sp["is_buildable"] is True and b_sp["house_fits_geometrically"] is True
    assert b_sp["buildable_envelope_d96"].buffer(0.06).contains(b_sp["house_poly_d96"])
    assert b_sp["remaining_garden_m2"] >= 150.0 and b_sp["parking_feasible"] is True

    # (b) Narrow parcel: 50 x 16 m = 800 m² (plenty of area!) -> with 4 m setback inner width is 8 m < 10 m -> REJECTED!
    p_narrow = box(x0 + 20, y0 + 70, x0 + 70, y0 + 86)
    b_nar = kp.check_parcel_buildability(
        p_narrow,
        bundle,
        house_width_m=12.0,
        house_length_m=10.0,
        min_setback_m=4.0,
        min_garden_m2=150.0,
        opn_gdf=opn_gdf,
    )
    assert b_nar["is_buildable"] is False and b_nar["house_fits_geometrically"] is False
    assert len(b_nar["rejection_reasons_sl"]) >= 1

    # (c1) L-shaped parcel with narrow legs (16 m arms) -> REJECTED despite ~800 m² area!
    p_l_narrow = Polygon([
        (x0 + 80, y0 + 20), (x0 + 120, y0 + 20), (x0 + 120, y0 + 36),
        (x0 + 96, y0 + 36), (x0 + 96, y0 + 60), (x0 + 80, y0 + 60),
    ])
    b_ln = kp.check_parcel_buildability(
        p_l_narrow,
        bundle,
        house_width_m=12.0,
        house_length_m=10.0,
        min_setback_m=4.0,
        min_garden_m2=150.0,
        opn_gdf=opn_gdf,
    )
    assert b_ln["is_buildable"] is False and b_ln["house_fits_geometrically"] is False

    # (c2) L-shaped parcel with one spacious leg (26 x 24 m) + side wing -> FITS strictly inside valid envelope!
    p_l_valid = Polygon([
        (x0 + 140, y0 + 20), (x0 + 180, y0 + 20), (x0 + 180, y0 + 34),
        (x0 + 166, y0 + 34), (x0 + 166, y0 + 46), (x0 + 140, y0 + 46),
    ])
    b_lv = kp.check_parcel_buildability(
        p_l_valid,
        bundle,
        house_width_m=12.0,
        house_length_m=10.0,
        min_setback_m=4.0,
        min_garden_m2=150.0,
        opn_gdf=opn_gdf,
    )
    assert b_lv["house_fits_geometrically"] is True and b_lv["is_buildable"] is True
    assert b_lv["buildable_envelope_d96"].buffer(0.06).contains(b_lv["house_poly_d96"])

    # (d) Top-5 Real Parcels 3D Re-Ranking + Unknown Purchase Price (NEVER 0 €!)
    # Plus 3 adjacent touching parcels for settlement clustering!
    parcels_gdf = gpd.GeoDataFrame(
        {
            "PARC_ST": ["201/1", "201/2", "201/3", "202/1", "203/1", "204/1"],
            "KO_ID": ["1720"] * 6,
            "KO_IME": ["Šempeter"] * 6,
        },
        geometry=[
            # 3 adjacent touching buildable parcels (each 40 x 40 m = 1600 m², total = 4800 m²)
            box(x0 + 20, y0 + 140, x0 + 60, y0 + 180),
            box(x0 + 60, y0 + 140, x0 + 100, y0 + 180),
            box(x0 + 100, y0 + 140, x0 + 140, y0 + 180),
            # 1 isolated flat buildable parcel (35 x 35 m = 1225 m²)
            box(x0 + 20, y0 + 260, x0 + 55, y0 + 295),
            # 1 sloped buildable parcel on eastern ramp (35 x 35 m = 1225 m²)
            box(x0 + 280, y0 + 260, x0 + 315, y0 + 295),
            # 1 K1 prohibited parcel (excluded from Mode 1 & settlement clustering)
            box(x0 + 390, y0 + 140, x0 + 440, y0 + 190),
        ],
        crs="EPSG:3794",
    )
    an = kp.analyze_cadastral_parcels(
        parcels_gdf,
        bundle,
        requirements=kp.ParcelSearchRequirements(min_area_m2=400.0, min_usable_area_m2=300.0, max_slope_deg=25.0),
        app_mode="compliant",
        opn_gdf=opn_gdf,
    )
    # Provide prices ONLY for 201/1 and 202/1; leave 201/2, 201/3, 203/1 WITHOUT asking price!
    top5 = kp.rerank_top_cadastral_parcels_3d(
        an,
        bundle,
        top_n=5,
        parcel_prices={
            "201/1": {"price_mode": "total", "asking_price_eur": 120000.0},
            "202/1": {"price_mode": "total", "asking_price_eur": 135000.0},
        },
        app_mode="compliant",
        opn_gdf=opn_gdf,
    )
    assert top5["status"] == "ok" and top5["top_count"] == 5
    fin_df = top5["financial_df"]
    assert len(fin_df) == 5
    # Verify unpriced parcels show 'Ni podatka' (NEVER '0 €') and are excluded from purchase cost comparison!
    unpriced_rows = fin_df[fin_df["Nakupna cena"] == "Ni podatka"]
    assert len(unpriced_rows) == 3
    assert all("Ne" in str(v) for v in unpriced_rows["Vključeno v primerjavo nakupne cene"])
    assert all("Ni podatka" in str(v) for v in unpriced_rows["Skupni stroški (nakup + priprava)"])
    for rec in top5["comparison_result"]["parcels_ordered_3d"]:
        if not rec["purchase_price_known"]:
            assert rec["excluded_from_purchase_cost_comparison"] is True
            assert rec["criteria_3d"]["costs"] == 50.0  # Neutral, never treated as 0 €!

    # (e) Adjacent Parcel Clustering for Residential Settlements (3 touching parcels -> 1 cluster of 4800 m²)
    cl = kp.cluster_adjacent_parcels_for_settlement(
        an,
        bundle,
        app_mode="compliant",
        min_cluster_area_m2=2500.0,
        min_parcels_in_cluster=2,
        run_abc_concepts=True,
    )
    assert cl["status"] == "ok" and len(cl["clusters"]) == 1
    c0 = cl["clusters"][0]
    assert c0["parcel_count"] == 3
    assert abs(c0["total_area_m2"] - 4800.0) < 5.0
    assert set(c0["parcel_numbers"]) == {"201/1", "201/2", "201/3"}
    assert set(c0["concepts"].keys()) == {"A", "B", "C"}
    assert "naprodaj" in cl["legal_note_sl"].lower()
    print(
        f"[PASS] 12. Buildability (spacious=OK, narrow=NO, L-narrow=NO, L-valid=OK), Top-5 3D re-rank (3 unpriced=Ni podatka), "
        f"& settlement clustering ({c0['parcel_count']} parcels, {c0['total_area_m2']:.0f} m², A/B/C units="
        f"{c0['concepts']['A']['housing_units']}/{c0['concepts']['B']['housing_units']}/{c0['concepts']['C']['housing_units']}) verified."
    )


if __name__ == "__main__":
    tests = [
        test_01_py_compile_all_repo_files,
        test_02_weights_presets_and_cost_scenarios,
        test_03_edge_cases_small_narrow_irregular_steep,
        test_04_no_parcel_fits_case,
        test_05_cross_output_consistency_and_pdf_export,
        test_06_ai_assistant_5_parcel_prompts,
        test_07_zero_duplicate_widget_keys_in_app,
        test_08_viewshed_privacy_and_solstice_solar,
        test_09_driveway_least_cost_and_breakeven,
        test_10_sky_photo_and_field_parcel_card_pdf,
        test_11_attribute_error_fixes_and_kataster_parcele,
        test_12_buildability_top5_rerank_and_settlement_clustering,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
            import traceback

            traceback.print_exc()
    print(f"\nSUMMARY: {len(tests) - failed}/{len(tests)} parcel analysis test suites PASSED, {failed} FAILED.")
    sys.exit(1 if failed else 0)
