"""Geodetically correct satellite slippy-map overlay engine (Web Visualization Layer).

Strictly separates geodetic computation/export (EPSG:3794 D96/TM & EPSG:32633 UTM 33N)
from web slippy-map visualization (EPSG:4326 / EPSG:3857):
- ``expand_bbox_for_panning`` expands the download bounding box by a RAM-safe buffer
  (default +35% on each side) so the user can smoothly pan around their AOI while
  keeping all statistics, histograms, and GeoTIFF exports locked to the exact original AOI.
- ``raster_to_map_overlay_png`` reprojects ONLY a lightweight visualization copy to
  EPSG:4326 with transparent alpha (`alpha = 0`) for NaN / cloud-masked / collar pixels
  and returns a compact PNG data URI plus exact Leaflet corner bounds.
- ``build_satellite_slippy_map`` builds a full-width Folium slippy map with persistent
  basemaps, QGIS-style LayerControl, MousePosition readout, and exact AOI boundary overlay.
"""

from __future__ import annotations

import base64
import html as _html
import io
import json
import math
from typing import Any, Sequence

import folium
from folium.plugins import Fullscreen, MeasureControl, MousePosition
import matplotlib
import numpy as np
from PIL import Image
from rasterio.enums import Resampling
import rioxarray  # noqa: F401 - registers .rio accessor on xarray objects
import xarray as xr

from geodezija_crs import EPSG_D96TM, EPSG_WGS84, get_best_metric_crs, get_ram_limits, transform_coords, validate_aoi_size

# Persistent cartographic basemap definitions (mirrors app.py)
SLIPPY_BASEMAP_SPECS: dict[str, dict[str, Any]] = {
    "satellite": {
        "name_sl": "🛰️ Satelitska podlaga (Esri)",
        "name_en": "🛰️ Satellite Imagery (Esri)",
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri World Imagery",
        "max_zoom": 19,
    },
    "topo": {
        "name_sl": "🗺️ Topografska (OpenTopoMap)",
        "name_en": "🗺️ Topographic (OpenTopoMap)",
        "tiles": "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        "attr": "Map data: © OpenStreetMap contributors, SRTM | Map style: © OpenTopoMap (CC-BY-SA)",
        "max_zoom": 17,
    },
    "osm": {
        "name_sl": "🛣️ Osnovna karta (OpenStreetMap)",
        "name_en": "🛣️ Street Map (OpenStreetMap)",
        "tiles": "OpenStreetMap",
        "attr": None,
        "max_zoom": 19,
    },
    "gurs_dof": {
        "name_sl": "🇸🇮 GURS Ortofoto (DOF 0,25 m)",
        "name_en": "🇸🇮 GURS Orthophoto (DOF 0.25 m)",
        "is_wms": True,
        "wms_url": "https://prostor4.gov.si/ows2-m-pub/wms",
        "wms_layers": "SI.GURS.ZPD:DOF025",
        "fmt": "image/jpeg",
        "version": "1.1.1",
        "attr": "© GURS — DOF 0,25 m",
        "max_zoom": 20,
    },
}

GURS_WMS_ENDPOINT: str = "https://prostor4.gov.si/ows2-m-pub/wms"
GURS_KN_LAYERS: str = "SI.GURS.KN:PARCELE_MEJE,SI.GURS.KN:PARCELE_STEVILKE"


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Convert any optional numeric/string value to float safely without raising on None."""
    if val is None:
        return float(default)
    try:
        out = float(val)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def expand_bbox_for_panning(
    bbox_4326: Sequence[float],
    buffer_factor: float = 0.35,
    max_area_km2: float | None = None,
) -> list[float]:
    """Expand an EPSG:4326 AOI bounding box on each side for smooth slippy-map panning.

    Caps the effective buffer automatically against the runtime's RAM limit and skips
    expansion when the core AOI already occupies >= 75% of the RAM cap so expanded
    buffers never pull in half-empty swath edges over large AOIs.
    """
    if len(bbox_4326) != 4:
        raise ValueError(f"bbox_4326 must contain 4 values, got {len(bbox_4326)}.")

    min_lon, min_lat, max_lon, max_lat = (_safe_float(v, 0.0) for v in bbox_4326)
    if min_lon >= max_lon or min_lat >= max_lat:
        return [min_lon, min_lat, max_lon, max_lat]

    factor = max(0.0, _safe_float(buffer_factor, 0.0))
    if factor == 0.0:
        return [min_lon, min_lat, max_lon, max_lat]

    runtime_max = _safe_float(get_ram_limits().get("max_area_km2"), 1200.0)
    eff_max = min(_safe_float(max_area_km2, runtime_max), runtime_max) if max_area_km2 is not None else runtime_max

    cur_area, _, _ = validate_aoi_size([min_lon, min_lat, max_lon, max_lat], max_area_km2=eff_max)
    safe_cap = eff_max * 0.95
    # Avoid pulling in distant partial-swath edges when core AOI is already large
    if cur_area <= 0.0 or cur_area >= eff_max * 0.75:
        return [min_lon, min_lat, max_lon, max_lat]

    # Expanding each side by f scales width & height by (1 + 2f) and area by (1 + 2f)^2
    max_linear_scale = math.sqrt(safe_cap / cur_area)
    max_safe_factor = max(0.0, 0.5 * (max_linear_scale - 1.0))
    eff_factor = min(factor, max_safe_factor)
    if eff_factor <= 0.01:
        return [min_lon, min_lat, max_lon, max_lat]

    width = max_lon - min_lon
    height = max_lat - min_lat

    for _ in range(4):
        cand = [
            max(-180.0, min_lon - width * eff_factor),
            max(-85.0, min_lat - height * eff_factor),
            min(180.0, max_lon + width * eff_factor),
            min(85.0, max_lat + height * eff_factor),
        ]
        cand_area, _, _ = validate_aoi_size(cand, max_area_km2=eff_max)
        if cand_area <= eff_max:
            return cand
        eff_factor *= 0.8

    return [min_lon, min_lat, max_lon, max_lat]


def _estimate_zoom_for_bbox(bbox_4326: Sequence[float]) -> int:
    """Estimate a comfortable Leaflet zoom level fitting an EPSG:4326 bounding box."""
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox_4326)
    span = max(abs(max_lon - min_lon), abs(max_lat - min_lat), 1e-4)
    if span <= 0.015:
        return 14
    if span <= 0.04:
        return 13
    if span <= 0.09:
        return 12
    if span <= 0.22:
        return 11
    if span <= 0.45:
        return 10
    return 9


def _stretch_channel_01(
    arr: np.ndarray,
    use_percentile_stretch: bool = True,
    fixed_range: tuple[float, float] = (0.0, 0.35),
    gamma: float = 1.0,
    optical_reflectance: bool = False,
) -> np.ndarray:
    """Normalize a float32 channel into [0, 1] using 2–98% stretch or fixed bounds + gamma."""
    if optical_reflectance:
        arr_clean = np.where(np.isfinite(arr), np.clip(arr, np.float32(0.0), np.float32(1.0)), np.nan)
        finite_vals = arr_clean[np.isfinite(arr_clean) & (arr_clean > 0.0) & (arr_clean <= 1.0)]
    else:
        arr_clean = arr
        finite_vals = arr_clean[np.isfinite(arr_clean)]

    if finite_vals.size == 0:
        finite_vals = arr_clean[np.isfinite(arr_clean)]
    if finite_vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)

    if use_percentile_stretch:
        p_low, p_high = np.percentile(finite_vals, [2.0, 98.0])
        if p_high <= p_low:
            p_low, p_high = float(finite_vals.min()), float(finite_vals.max())
    else:
        p_low, p_high = fixed_range

    denom = max(float(p_high - p_low), 1e-6)
    stretched = np.clip((arr_clean - np.float32(p_low)) / np.float32(denom), 0.0, 1.0)
    if gamma != 1.0 and gamma > 0.0:
        stretched = np.power(np.clip(stretched, 0.0, 1.0), np.float32(1.0 / gamma))
    return stretched.astype(np.float32, copy=False)


def _bounds_3857_to_4326(reproj: xr.DataArray) -> tuple[float, float, float, float]:
    """Convert an EPSG:3857 (or EPSG:4326) raster's bounds to WGS84 ``(west, south, east, north)``."""
    xmin, ymin, xmax, ymax = [float(v) for v in reproj.rio.bounds()]
    crs_obj = reproj.rio.crs
    if crs_obj is not None and str(crs_obj).upper() not in ("EPSG:4326", "OGC:CRS84"):
        from pyproj import Transformer

        tr = Transformer.from_crs(crs_obj, "EPSG:4326", always_xy=True)
        west, south = tr.transform(xmin, ymin)
        east, north = tr.transform(xmax, ymax)
    else:
        west, south, east, north = xmin, ymin, xmax, ymax
    south = float(np.clip(south, -85.05, 85.05))
    north = float(np.clip(north, -85.05, 85.05))
    west = float(np.clip(west, -180.0, 180.0))
    east = float(np.clip(east, -180.0, 180.0))
    return west, south, east, north


def _prepare_vis_dataarray(
    da: xr.DataArray,
    src_epsg: int | str,
    resampling: Resampling,
    nodata: float | int,
) -> xr.DataArray:
    """Ensure CRS/spatial dims and reproject a visualization copy to Web Mercator (EPSG:3857).

    Leaflet ``L.imageOverlay`` stretches PNG pixels linearly in Web Mercator (EPSG:3857)
    projection space, not equirectangular EPSG:4326. Reprojecting directly to EPSG:3857
    guarantees pixel-perfect basemap and AOI alignment even across Greenland and Antarctica
    (70°–83° N/S), while clamping latitude safely inside ``[-85.0, 85.0]`` prevents Mercator
    overflow near the exact poles.
    """
    from rasterio.warp import transform_bounds as _rio_transform_bounds

    work = da
    if "time" in work.dims and work.sizes["time"] == 1:
        work = work.isel(time=0, drop=True)

    dims = set(work.dims)
    if "x" in dims and "y" in dims:
        work = work.rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=False)
    elif "longitude" in dims and "latitude" in dims:
        work = work.rio.set_spatial_dims(x_dim="longitude", y_dim="latitude", inplace=False)

    if work.rio.crs is None:
        crs_str = f"EPSG:{src_epsg}" if isinstance(src_epsg, int) else str(src_epsg)
        work = work.rio.write_crs(crs_str, inplace=False)

    work = work.rio.write_nodata(nodata, inplace=False)

    # Guard against latitudes exceeding Web Mercator's ±85° safe domain
    try:
        w4326, s4326, e4326, n4326 = _rio_transform_bounds(
            work.rio.crs, "EPSG:4326", *work.rio.bounds(), densify_pts=21
        )
        if s4326 < -85.0 or n4326 > 85.0:
            tmp_4326 = work.rio.reproject("EPSG:4326", resampling=resampling, nodata=nodata)
            y_v = tmp_4326.coords["y"].values
            y_mask = (y_v >= -85.0) & (y_v <= 85.0)
            if np.any(y_mask):
                work = tmp_4326.isel(y=y_mask).rio.write_crs("EPSG:4326", inplace=False).rio.write_nodata(nodata, inplace=False)
    except Exception:
        pass

    reproj = work.rio.reproject("EPSG:3857", resampling=resampling, nodata=nodata)
    return reproj


def _orient_north_up(arr: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
    """Ensure row 0 is North (max latitude) so ImageOverlay matches Leaflet bounds."""
    if y_coords.size > 1 and float(y_coords[0]) < float(y_coords[-1]):
        return arr[::-1, ...]
    return arr


def _encode_rgba_to_data_uri(
    rgba: np.ndarray,
    max_width: int = 1800,
    discrete: bool = False,
) -> str:
    """Encode an ``(H, W, 4) uint8`` RGBA array to a compact PNG base64 data URI."""
    img = Image.fromarray(rgba, mode="RGBA")
    if max_width > 0 and img.width > int(max_width):
        scale = float(max_width) / float(img.width)
        new_h = max(1, int(round(img.height * scale)))
        resamp = Image.Resampling.NEAREST if discrete else Image.Resampling.LANCZOS
        img = img.resize((int(max_width), new_h), resample=resamp)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def raster_to_map_overlay_png(
    data_array_or_rgb: xr.DataArray | xr.Dataset,
    src_epsg: int | str = "EPSG:3794",
    is_rgb: bool = True,
    cmap_name: str = "RdYlGn",
    vmin: float = -1.0,
    vmax: float = 1.0,
    *,
    bands: Sequence[str] | None = None,
    use_percentile_stretch: bool = True,
    gamma: float = 1.0,
    fixed_ranges: Sequence[tuple[float, float]] | None = None,
    max_width: int = 1800,
    discrete_rgba_map: dict[int, tuple[int, int, int, int]] | None = None,
    transparent_below: float | None = None,
    **_extra_kwargs: Any,
) -> tuple[str, list[list[float]]]:
    """Reproject a visualization copy of a geodetic raster to EPSG:4326 and encode as RGBA PNG.

    NaN / cloud-masked / reprojection-collar pixels receive ``alpha = 0`` (fully transparent)
    so underlying basemaps shine cleanly around irregular edges or masked clouds.

    Returns
    -------
    tuple[str, list[list[float]]]
        ``(png_data_uri, [[south, west], [north, east]])`` ready for ``folium.raster_layers.ImageOverlay``.
    """
    if is_rgb:
        is_sar_fc = False
        # Build a 3-band float32 DataArray (band, y, x) in source CRS before a single clean reprojection
        if isinstance(data_array_or_rgb, xr.Dataset):
            ds = data_array_or_rgb
            req_bands = list(bands) if bands else list(ds.data_vars)[:3]

            # Special case: Sentinel-1 2-pol false color composite (VV, VH -> R=VV, G=VH, B=VV-VH)
            if len(req_bands) == 2 and set(req_bands) == {"VV", "VH"}:
                is_sar_fc = True
                vv = ds["VV"].astype(np.float32, copy=False)
                vh = ds["VH"].astype(np.float32, copy=False)
                diff = (vv - vh).astype(np.float32, copy=False)
                stacked = xr.concat([vv, vh, diff], dim="band")
                if fixed_ranges is None:
                    fixed_ranges = [(-22.0, -2.0), (-28.0, -8.0), (2.0, 14.0)]
            elif len(req_bands) >= 3:
                ch_list = [ds[b].astype(np.float32, copy=False) for b in req_bands[:3]]
                stacked = xr.concat(ch_list, dim="band")
            else:
                raise ValueError(f"RGB overlay requires 3 bands (or SAR VV+VH), got {req_bands!r}.")

            if ds.rio.crs is not None:
                stacked = stacked.rio.write_crs(ds.rio.crs, inplace=False)
        elif isinstance(data_array_or_rgb, xr.DataArray):
            stacked = data_array_or_rgb.astype(np.float32, copy=False)
            if stacked.ndim != 3:
                raise ValueError(f"RGB DataArray must be 3D (band, y, x), got shape {stacked.shape}.")
            if stacked.shape[0] != 3 and stacked.shape[-1] == 3:
                dims_3 = list(stacked.dims)
                stacked = stacked.transpose(dims_3[2], dims_3[0], dims_3[1])
        else:
            raise TypeError(f"Expected xarray DataArray or Dataset, got {type(data_array_or_rgb).__name__}.")

        # Mask optical all-zero NoData pixels to NaN BEFORE reprojection so bilinear interpolation
        # never bleeds black (0,0,0) swath borders into adjacent valid pixels.
        if not is_sar_fc:
            src_vals = stacked.values.astype(np.float32, copy=True)
            src_valid = (
                np.isfinite(src_vals[0])
                & np.isfinite(src_vals[1])
                & np.isfinite(src_vals[2])
                & ~((src_vals[0] <= 0.0) & (src_vals[1] <= 0.0) & (src_vals[2] <= 0.0))
            )
            src_vals[:, ~src_valid] = np.nan
            src_crs_saved = stacked.rio.crs
            stacked = xr.DataArray(src_vals, dims=stacked.dims, coords=stacked.coords, attrs=dict(stacked.attrs))
            if src_crs_saved is not None:
                stacked = stacked.rio.write_crs(src_crs_saved, inplace=False)

        reproj = _prepare_vis_dataarray(stacked, src_epsg=src_epsg, resampling=Resampling.bilinear, nodata=np.nan)
        west, south, east, north = _bounds_3857_to_4326(reproj)
        y_coords = np.asarray(reproj.coords["y"].values, dtype=np.float64)

        arr3 = reproj.values.astype(np.float32, copy=False)  # (3, H, W)
        valid_mask = np.isfinite(arr3[0]) & np.isfinite(arr3[1]) & np.isfinite(arr3[2])
        if not is_sar_fc:
            valid_mask &= ~((arr3[0] <= 0.0) & (arr3[1] <= 0.0) & (arr3[2] <= 0.0))

        h, w = arr3.shape[1], arr3.shape[2]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        for idx in range(3):
            f_range = (
                fixed_ranges[idx]
                if (fixed_ranges is not None and idx < len(fixed_ranges))
                else (0.0, 0.35)
            )
            ch_valid_only = np.where(valid_mask, arr3[idx], np.nan)
            stretched = _stretch_channel_01(
                ch_valid_only,
                use_percentile_stretch=use_percentile_stretch,
                fixed_range=f_range,
                gamma=gamma,
                optical_reflectance=(not is_sar_fc),
            )
            rgba[..., idx] = np.where(
                valid_mask,
                np.clip(np.round(stretched * 255.0), 0, 255),
                0,
            ).astype(np.uint8)
        rgba[..., 3] = np.where(valid_mask, 255, 0).astype(np.uint8)
        rgba = _orient_north_up(rgba, y_coords)
        data_uri = _encode_rgba_to_data_uri(rgba, max_width=max_width, discrete=False)
        return data_uri, [[float(south), float(west)], [float(north), float(east)]]

    # Single-band visualization (Spectral Index, SAR dB, or Discrete SAR Water Mask)
    if isinstance(data_array_or_rgb, xr.Dataset):
        var_name = bands[0] if bands else next(iter(data_array_or_rgb.data_vars))
        da_in = data_array_or_rgb[var_name]
        if da_in.rio.crs is None and data_array_or_rgb.rio.crs is not None:
            da_in = da_in.rio.write_crs(data_array_or_rgb.rio.crs, inplace=False)
    elif isinstance(data_array_or_rgb, xr.DataArray):
        da_in = data_array_or_rgb
    else:
        raise TypeError(f"Expected xarray DataArray or Dataset, got {type(data_array_or_rgb).__name__}.")

    if discrete_rgba_map is not None:
        da_u8 = da_in.astype(np.uint8, copy=False)
        reproj = _prepare_vis_dataarray(da_u8, src_epsg=src_epsg, resampling=Resampling.nearest, nodata=255)
        west, south, east, north = _bounds_3857_to_4326(reproj)
        y_coords = np.asarray(reproj.coords["y"].values, dtype=np.float64)
        vals = reproj.values.astype(np.uint8, copy=False)

        rgba = np.zeros((vals.shape[0], vals.shape[1], 4), dtype=np.uint8)
        for cls_val, col_rgba in discrete_rgba_map.items():
            mask = vals == np.uint8(cls_val)
            if np.any(mask):
                rgba[mask] = np.array(col_rgba, dtype=np.uint8)
        rgba = _orient_north_up(rgba, y_coords)
        data_uri = _encode_rgba_to_data_uri(rgba, max_width=max_width, discrete=True)
        return data_uri, [[float(south), float(west)], [float(north), float(east)]]

    da_f32 = da_in.astype(np.float32, copy=False)
    reproj = _prepare_vis_dataarray(da_f32, src_epsg=src_epsg, resampling=Resampling.bilinear, nodata=np.nan)
    west, south, east, north = _bounds_3857_to_4326(reproj)
    y_coords = np.asarray(reproj.coords["y"].values, dtype=np.float64)
    vals = reproj.values.astype(np.float32, copy=False)

    finite = np.isfinite(vals)
    denom = max(float(vmax - vmin), 1e-6)
    norm = np.clip((np.nan_to_num(vals, nan=vmin) - np.float32(vmin)) / np.float32(denom), 0.0, 1.0)

    cmap = matplotlib.colormaps[cmap_name]
    rgba_f = cmap(norm)  # (H, W, 4) in [0, 1]
    rgba = np.clip(np.round(rgba_f * 255.0), 0, 255).astype(np.uint8)
    visible = finite & (vals >= np.float32(transparent_below)) if transparent_below is not None else finite
    rgba[..., 3] = np.where(visible, 255, 0).astype(np.uint8)
    rgba = _orient_north_up(rgba, y_coords)
    data_uri = _encode_rgba_to_data_uri(rgba, max_width=max_width, discrete=False)
    return data_uri, [[float(south), float(west)], [float(north), float(east)]]


def render_diverging_change_overlay(
    diff_da: xr.DataArray,
    src_epsg: int | str = "EPSG:3794",
    *,
    index_name: str = "NDSI",
    vmin: float | None = None,
    vmax: float | None = None,
    neutral_threshold: float | None = None,
    max_width: int = 1200,
) -> tuple[str, list[list[float]], float, float, str]:
    """Render a pixel-aligned Δ (t2 - t1) DataArray as a high-contrast diverging RGBA PNG overlay.

    - ``NDSI`` / ``NDWI`` / ``MNDWI`` -> ``RdBu`` (Red = loss/melt/retreat, Blue = gain)
    - ``NDVI`` / ``NBR`` -> ``RdYlGn`` (Red = vegetation/burn loss, Green = gain)
    - ``NDBI`` / ``LST`` -> ``RdBu_r`` (Red = urban expansion/warming, Blue = decrease)
    - NaN / NoData pixels have ``alpha = 0``; near-zero unchanged pixels smoothly fade to
      semi-transparent so underlying satellite imagery remains readable.

    Returns ``(data_uri, bounds_4326, eff_vmin, eff_vmax, cmap_name)``.
    """
    idx_u = str(index_name or "NDVI").strip().upper()
    if idx_u in ("NDSI", "NDWI", "MNDWI"):
        cmap_name = "RdBu"
    elif idx_u in ("NDBI", "LST"):
        cmap_name = "RdBu_r"
    else:
        cmap_name = "RdYlGn"

    reproj = _prepare_vis_dataarray(
        diff_da.astype(np.float32, copy=False),
        src_epsg=src_epsg,
        resampling=Resampling.bilinear,
        nodata=np.nan,
    )
    west, south, east, north = _bounds_3857_to_4326(reproj)
    y_coords = np.asarray(reproj.coords["y"].values, dtype=np.float64)
    vals = np.asarray(reproj.values, dtype=np.float32)
    finite = np.isfinite(vals)

    if vmin is None or vmax is None:
        if idx_u == "LST":
            lim = 8.0
        elif idx_u in ("VV", "VH"):
            lim = 6.0
        else:
            fin_abs = np.abs(vals[finite])
            p96 = float(np.percentile(fin_abs, 96.0)) if fin_abs.size > 0 else 0.5
            lim = float(np.clip(max(p96, 0.30), 0.30, 0.60))
        eff_vmin = -lim if vmin is None else float(vmin)
        eff_vmax = lim if vmax is None else float(vmax)
    else:
        eff_vmin, eff_vmax = float(vmin), float(vmax)

    denom = max(eff_vmax - eff_vmin, 1e-6)
    norm = np.clip((np.nan_to_num(vals, nan=0.0) - np.float32(eff_vmin)) / np.float32(denom), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgba_f = cmap(norm)
    rgba = np.clip(np.round(rgba_f * 255.0), 0, 255).astype(np.uint8)

    # Keep moderate changes (|Δ| >= 0.08) vivid while keeping unchanged pixels transparent
    thr = float(
        neutral_threshold
        if neutral_threshold is not None
        else (1.0 if idx_u in ("LST", "VV", "VH") else 0.08)
    )
    abs_v = np.abs(np.nan_to_num(vals, nan=0.0))
    alpha_f = np.where(
        ~finite,
        0.0,
        np.where(abs_v < thr, 0.0, 0.92),
    )
    rgba[..., 3] = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    rgba = _orient_north_up(rgba, y_coords)
    data_uri = _encode_rgba_to_data_uri(rgba, max_width=max_width, discrete=False)
    return data_uri, [[float(south), float(west)], [float(north), float(east)]], eff_vmin, eff_vmax, cmap_name


def build_horizontal_colorbar_html(
    cmap_name: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 100.0,
    *,
    label: str = "",
    title: str = "",
    units: str = "",
    unit: str = "",
    ticks: Sequence[float] | None = None,
    discrete_items: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Build a crisp cartographic horizontal legend HTML bar for the slippy map.

    Accepts both ``label``/``title`` and ``units``/``unit`` for full backward compatibility.
    """
    eff_label = str(label or title or "").strip()
    eff_unit = str(units or unit or "").strip()
    safe_label = eff_label.replace("<", "&lt;").replace(">", "&gt;")
    unit_str = f" [{eff_unit}]" if eff_unit else ""

    if discrete_items:
        swatches = "".join(
            f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px;'
            f'font-size:12px;color:#0F172A;font-weight:500;">'
            f'<span style="display:inline-block;width:14px;height:14px;border-radius:3px;'
            f'background:{color};border:1px solid #94A3B8;"></span>{text}</span>'
            for text, color in discrete_items
        )
        return (
            f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;'
            f'gap:8px;padding:8px 14px;margin:4px 0 8px 0;background:#FFFFFF;border:1px solid #CBD5E1;'
            f'border-radius:8px;border-left:4px solid #0F766E;">'
            f'<span style="font-size:12px;font-weight:700;color:#0F172A;">{safe_label}</span>'
            f'<div style="display:flex;align-items:center;flex-wrap:wrap;">{swatches}</div>'
            f'</div>'
        )

    cmap = matplotlib.colormaps[cmap_name]
    stops: list[str] = []
    n_stops = 16
    for i in range(n_stops):
        frac = float(i) / float(n_stops - 1)
        r, g, b, _ = cmap(frac)
        stops.append(f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)}) {frac * 100:.1f}%")
    gradient_css = f"linear-gradient(90deg, {', '.join(stops)})"
    vmid = 0.5 * (float(vmin) + float(vmax))
    fmt = "{:.1f}" if abs(vmax - vmin) >= 5.0 else "{:.2f}"

    if ticks:
        tick_spans = "".join(f"<span>{fmt.format(float(t))}</span>" for t in ticks)
    else:
        tick_spans = f"<span>{fmt.format(vmin)}</span><span>{fmt.format(vmid)}</span><span>{fmt.format(vmax)}</span>"

    return (
        f'<div style="padding:8px 14px;margin:4px 0 8px 0;background:#FFFFFF;border:1px solid #CBD5E1;'
        f'border-radius:8px;border-left:4px solid #0F766E;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">'
        f'<span style="font-size:12px;font-weight:700;color:#0F172A;">{safe_label}{unit_str}</span>'
        f'<span style="font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;'
        f'font-size:11px;color:#475569;">{fmt.format(vmin)} → {fmt.format(vmax)}{unit_str}</span>'
        f'</div>'
        f'<div style="height:12px;width:100%;border-radius:4px;background:{gradient_css};'
        f'border:1px solid #CBD5E1;"></div>'
        f'<div style="display:flex;justify-content:space-between;margin-top:3px;'
        f'font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px;color:#334155;">'
        f'{tick_spans}'
        f'</div>'
        f'</div>'
    )


def _metric_bbox_to_wgs84_ring(
    bbox_metric: Sequence[float],
    metric_crs: int | str = EPSG_D96TM,
) -> list[list[float]]:
    min_e, min_n, max_e, max_n = (float(v) for v in bbox_metric)
    corners = [
        (min_e, min_n),
        (max_e, min_n),
        (max_e, max_n),
        (min_e, max_n),
        (min_e, min_n),
    ]
    ring: list[list[float]] = []
    for e_val, n_val in corners:
        lon, lat = transform_coords(e_val, n_val, metric_crs, EPSG_WGS84)
        ring.append([lat, lon])
    return ring


def _d96tm_bbox_to_wgs84_ring(bbox_3794: Sequence[float]) -> list[list[float]]:
    return _metric_bbox_to_wgs84_ring(bbox_3794, metric_crs=EPSG_D96TM)


def build_satellite_slippy_map(
    center_lat: float,
    center_lon: float,
    zoom: int | None = None,
    basemap_mode: str = "satellite",
    overlay_layers: Sequence[dict[str, Any]] = (),
    aoi_bbox_4326: Sequence[float] | None = None,
    aoi_polygon_geojson: dict[str, Any] | None = None,
    *,
    aoi_bbox_3794: Sequence[float] | None = None,
    aoi_metric_crs: int | str | None = None,
    aoi_outline_label: str = "AOI (meja analize)",
    transect_latlon: tuple[tuple[float, float], tuple[float, float]] | None = None,
    height: int = 470,
    lang: str = "sl",
    add_layer_control: bool = True,
) -> folium.Map:
    """Build a full-width interactive Folium slippy map with satellite/index overlays & collapsible LayerControl.

    Parameters
    ----------
    overlay_layers : Sequence[dict[str, Any]]
        Each dict contains ``name``, ``image`` (PNG data URI), ``bounds`` (``[[S, W], [N, E]]``),
        and optional ``opacity`` (0..1), ``show`` (bool), ``zindex`` (int).
    """
    active_bm = basemap_mode if basemap_mode in SLIPPY_BASEMAP_SPECS else "satellite"
    name_key = "name_en" if lang == "en" else "name_sl"

    if zoom is None:
        if aoi_bbox_4326 is not None and len(aoi_bbox_4326) == 4:
            zoom_val = _estimate_zoom_for_bbox(aoi_bbox_4326)
        else:
            zoom_val = 12
    else:
        zoom_val = int(zoom)

    fmap = folium.Map(
        location=[float(center_lat), float(center_lon)],
        zoom_start=zoom_val,
        tiles=None,
        control_scale=True,
        max_zoom=19,
        scroll_wheel_zoom=True,
        height=f"{int(height)}px",
    )

    # Add persistent basemap as active base layer plus alternatives inside LayerControl
    ordered_bm_keys = [active_bm] + [k for k in ("satellite", "gurs_dof", "topo", "osm") if k != active_bm]
    for bm_key in ordered_bm_keys:
        spec = SLIPPY_BASEMAP_SPECS[bm_key]
        if spec.get("is_wms"):
            folium.WmsTileLayer(
                url=str(spec["wms_url"]),
                layers=str(spec["wms_layers"]),
                name=spec[name_key],
                fmt=str(spec.get("fmt", "image/jpeg")),
                transparent=False,
                version=str(spec.get("version", "1.1.1")),
                attr=str(spec.get("attr", "© GURS")),
                overlay=False,
                control=True,
                show=(bm_key == active_bm),
            ).add_to(fmap)
        else:
            tile_kw: dict[str, Any] = {
                "tiles": spec["tiles"],
                "name": spec[name_key],
                "overlay": False,
                "control": True,
                "show": (bm_key == active_bm),
                "max_zoom": int(spec["max_zoom"]),
            }
            if spec["attr"]:
                tile_kw["attr"] = spec["attr"]
            folium.TileLayer(**tile_kw).add_to(fmap)

    # Toggleable official Slovenian GURS Cadastral Parcels (KN) WMS overlay (zero server RAM)
    folium.WmsTileLayer(
        url=GURS_WMS_ENDPOINT,
        layers=GURS_KN_LAYERS,
        name="📐 GURS Kataster nepremičnin (parcele)" if lang == "sl" else "📐 GURS Cadastral Parcels (KN)",
        fmt="image/png",
        transparent=True,
        version="1.1.1",
        attr="© GURS — Kataster nepremičnin",
        overlay=True,
        control=True,
        show=False,
    ).add_to(fmap)

    # Add satellite / spectral index / SAR ImageOverlay layers
    for idx, layer in enumerate(overlay_layers):
        img_uri = layer.get("image")
        bounds = layer.get("bounds")
        if not img_uri or not bounds:
            continue
        folium.raster_layers.ImageOverlay(
            name=str(layer.get("name", f"Layer {idx + 1}")),
            image=img_uri,
            bounds=bounds,
            opacity=float(np.clip(float(layer.get("opacity", 1.0)), 0.0, 1.0)),
            interactive=True,
            cross_origin=False,
            zindex=int(layer.get("zindex", 10 + idx)),
            show=bool(layer.get("show", True)),
        ).add_to(fmap)

    # Draw exact original AOI analysis outline on top (crisp teal dashed border, no fill)
    if aoi_polygon_geojson is not None or aoi_bbox_3794 is not None or aoi_bbox_4326 is not None:
        aoi_fg = folium.FeatureGroup(name=aoi_outline_label, show=True)
        if aoi_polygon_geojson is not None:
            folium.GeoJson(
                data={"type": "Feature", "geometry": aoi_polygon_geojson, "properties": {}},
                style_function=lambda _f: {
                    "color": "#0F766E",
                    "weight": 2.8,
                    "dashArray": "6, 4",
                    "fill": False,
                    "fillOpacity": 0.0,
                },
                tooltip=aoi_outline_label,
            ).add_to(aoi_fg)
        elif aoi_bbox_3794 is not None and len(aoi_bbox_3794) == 4:
            if aoi_metric_crs is not None:
                eff_ring_crs: int | str = aoi_metric_crs
            else:
                eff_ring_crs, _ = get_best_metric_crs(float(center_lat), float(center_lon), mode="auto")
            ring = _metric_bbox_to_wgs84_ring(aoi_bbox_3794, metric_crs=eff_ring_crs)
            folium.Polygon(
                locations=ring,
                color="#0F766E",
                weight=2.8,
                dash_array="6, 4",
                fill=False,
                tooltip=aoi_outline_label,
            ).add_to(aoi_fg)
        elif aoi_bbox_4326 is not None and len(aoi_bbox_4326) == 4:
            min_lon, min_lat, max_lon, max_lat = (float(v) for v in aoi_bbox_4326)
            folium.Rectangle(
                bounds=[[min_lat, min_lon], [max_lat, max_lon]],
                color="#0F766E",
                weight=2.8,
                dash_array="6, 4",
                fill=False,
                tooltip=aoi_outline_label,
            ).add_to(aoi_fg)
        aoi_fg.add_to(fmap)

    if transect_latlon is not None and len(transect_latlon) == 2:
        (lat_a, lon_a), (lat_b, lon_b) = transect_latlon
        tr_fg = folium.FeatureGroup(name="📐 Profil A → B" if lang == "sl" else "📐 Profile A → B", show=True)
        folium.PolyLine(
            locations=[[float(lat_a), float(lon_a)], [float(lat_b), float(lon_b)]],
            color="#EA580C",
            weight=3.2,
            opacity=0.95,
            tooltip="A → B",
        ).add_to(tr_fg)
        for lbl_pt, (p_lat, p_lon) in (("A", (lat_a, lon_a)), ("B", (lat_b, lon_b))):
            folium.CircleMarker(
                location=[float(p_lat), float(p_lon)],
                radius=6,
                color="#0F172A",
                weight=2,
                fill=True,
                fill_color="#EA580C",
                fill_opacity=1.0,
                tooltip=f"{'Točka' if lang == 'sl' else 'Point'} {lbl_pt}",
            ).add_to(tr_fg)
        tr_fg.add_to(fmap)

    # Live cursor coordinate readout (WGS84 lat, lon)
    MousePosition(
        position="bottomleft",
        separator=" , ",
        empty_string="",
        lng_first=False,
        num_digits=5,
        prefix="WGS84 (φ, λ):",
    ).add_to(fmap)

    # Interactive distance (m / km) & area (ha / km²) measurement tool
    MeasureControl(
        position="topleft",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
        primary_area_unit="hectares",
        secondary_area_unit="sqkilometers",
    ).add_to(fmap)

    # Fullscreen toggle button (touch-friendly, 1-tap full screen on tablet/desktop)
    Fullscreen(
        position="topleft",
        title="Celozaslonski način" if lang == "sl" else "Fullscreen",
        title_cancel="Izhod iz celozaslonskega načina" if lang == "sl" else "Exit Fullscreen",
        force_separate_button=True,
    ).add_to(fmap)

    # Auto-fit tightly to AOI bounds (both immediately and after iframe layout settles)
    if aoi_bbox_4326 is not None and len(aoi_bbox_4326) == 4:
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in aoi_bbox_4326)
        fmap.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]], padding=(18, 18))
        map_var = fmap.get_name()
        fmap.get_root().script.add_child(
            folium.Element(
                f"""
                setTimeout(function() {{
                    try {{
                        {map_var}.invalidateSize(true);
                        {map_var}.fitBounds([[{min_lat}, {min_lon}], [{max_lat}, {max_lon}]], {{padding: [18, 18]}});
                    }} catch (e) {{}}
                }}, 160);
                """
            )
        )

    if add_layer_control:
        folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
    return fmap


def build_zoomable_swipe_map(
    *,
    overlay_uri_t1: str,
    bounds_t1: list[list[float]],
    overlay_uri_t2: str,
    bounds_t2: list[list[float]],
    label_t1: str,
    label_t2: str,
    center_lat: float,
    center_lon: float,
    basemap_mode: str = "satellite",
    aoi_bbox_4326: Sequence[float] | None = None,
    aoi_polygon_geojson: dict[str, Any] | None = None,
    aoi_bbox_3794: Sequence[float] | None = None,
    aoi_metric_crs: int | str | None = None,
    aoi_outline_label: str = "AOI",
    height: int = 470,
    opacity: float = 1.0,
    lang: str = "sl",
) -> str:
    """Build a bulletproof, self-contained HTML5 + Leaflet 1.9.4 zoomable curtain swipe map (`t1 ↔ t2`).

    Does NOT rely on Folium ``MacroElement`` or auto-generated ``map_xxxx`` variable injection.
    Renders both ``L.imageOverlay`` rasters in dedicated panes (``t1Pane`` zIndex 450, ``t2Pane``
    zIndex 460) clipped via ``map.containerPointToLayerPoint`` on every pan/zoom/resize event,
    paired with static HTML date badges and a 44×44 px touch-friendly draggable ``↔`` handle.
    """
    t1_uri = str(overlay_uri_t1 or "")
    t2_uri = str(overlay_uri_t2 or "")
    if not t1_uri.startswith("data:image/"):
        raise ValueError("overlay_uri_t1 must be a valid base64 image data URI.")
    if not t2_uri.startswith("data:image/"):
        raise ValueError("overlay_uri_t2 must be a valid base64 image data URI.")

    def _norm_bounds(b: Sequence[Sequence[float]]) -> list[list[float]]:
        if len(b) != 2 or len(b[0]) != 2 or len(b[1]) != 2:
            raise ValueError(f"Overlay bounds must be [[south, west], [north, east]], got {b!r}.")
        return [
            [float(b[0][0]), float(b[0][1])],
            [float(b[1][0]), float(b[1][1])],
        ]

    b1 = _norm_bounds(bounds_t1)
    b2 = _norm_bounds(bounds_t2)
    op_val = float(np.clip(float(opacity), 0.0, 1.0))
    map_h = max(320, int(height))

    bm_key = basemap_mode if basemap_mode in SLIPPY_BASEMAP_SPECS else "satellite"
    name_key = "name_en" if lang == "en" else "name_sl"

    # Build real tile URLs for standalone Leaflet 1.9.4 (resolve Folium's 'OpenStreetMap' shortcut)
    basemap_defs: list[dict[str, Any]] = []
    ordered_keys = [bm_key] + [k for k in ("satellite", "topo", "osm") if k != bm_key]
    for k in ordered_keys:
        spec = SLIPPY_BASEMAP_SPECS[k]
        tile_url = str(spec["tiles"])
        attr = spec["attr"]
        if tile_url == "OpenStreetMap":
            tile_url = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            attr = "© OpenStreetMap contributors"
        basemap_defs.append(
            {
                "key": k,
                "name": str(spec[name_key]),
                "url": tile_url,
                "attr": str(attr or ""),
                "maxZoom": int(spec["max_zoom"]),
                "active": (k == bm_key),
            }
        )

    # Prepare exact AOI geometry payload for Leaflet
    aoi_payload: dict[str, Any] | None = None
    aoi_bounds_rect: list[list[float]] | None = None
    if aoi_polygon_geojson is not None:
        aoi_payload = {"kind": "geojson", "data": aoi_polygon_geojson}
    elif aoi_bbox_3794 is not None and len(aoi_bbox_3794) == 4:
        if aoi_metric_crs is not None:
            eff_ring_crs: int | str = aoi_metric_crs
        else:
            eff_ring_crs, _ = get_best_metric_crs(float(center_lat), float(center_lon), mode="auto")
        ring = _metric_bbox_to_wgs84_ring(aoi_bbox_3794, metric_crs=eff_ring_crs)
        aoi_payload = {"kind": "polygon", "coords": ring}
    elif aoi_bbox_4326 is not None and len(aoi_bbox_4326) == 4:
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in aoi_bbox_4326)
        aoi_bounds_rect = [[min_lat, min_lon], [max_lat, max_lon]]
        aoi_payload = {"kind": "rectangle", "bounds": aoi_bounds_rect}

    # Initial fitBounds target: exact union of t1/t2 overlays or AOI bbox
    fit_bounds = [
        [min(b1[0][0], b2[0][0]), min(b1[0][1], b2[0][1])],
        [max(b1[1][0], b2[1][0]), max(b1[1][1], b2[1][1])],
    ]
    if aoi_bbox_4326 is not None and len(aoi_bbox_4326) == 4:
        fit_bounds = [
            [float(aoi_bbox_4326[1]), float(aoi_bbox_4326[0])],
            [float(aoi_bbox_4326[3]), float(aoi_bbox_4326[2])],
        ]

    safe_t1 = _html.escape(str(label_t1))
    safe_t2 = _html.escape(str(label_t2))
    safe_aoi_lbl = _html.escape(str(aoi_outline_label))

    # Safe JSON serialization preventing accidental </script> termination
    def _js_json(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="{_html.escape(lang)}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
  <style>
    * {{
      box-sizing: border-box;
    }}
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: {map_h}px;
      overflow: hidden;
      background: #F8FAFC;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    #swipe-wrapper {{
      position: relative;
      width: 100%;
      height: {map_h}px;
      overflow: hidden;
      border-radius: 10px;
      border: 1px solid #CBD5E1;
      background: #0F172A;
    }}
    #swipe-map {{
      width: 100%;
      height: 100%;
    }}
    .swipe-badge {{
      position: absolute;
      top: 12px;
      z-index: 1000;
      padding: 6px 12px;
      border-radius: 8px;
      color: #FFFFFF;
      font-size: 12.5px;
      font-weight: 600;
      letter-spacing: 0.01em;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.40);
      pointer-events: none;
      max-width: 42%;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      line-height: 1.3;
    }}
    #swipe-badge-t1 {{
      left: 54px;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid rgba(255, 255, 255, 0.25);
      border-left: 3.5px solid #14B8A6;
    }}
    #swipe-badge-t2 {{
      right: 12px;
      background: rgba(15, 118, 110, 0.94);
      border: 1px solid rgba(255, 255, 255, 0.30);
    }}
    #swipe-divider {{
      position: absolute;
      top: 0;
      bottom: 0;
      left: 50%;
      width: 3px;
      margin-left: -1.5px;
      background: #FFFFFF;
      box-shadow: 0 0 8px rgba(0, 0, 0, 0.65);
      z-index: 1001;
      cursor: ew-resize;
      touch-action: none;
      user-select: none;
      -webkit-user-select: none;
    }}
    #swipe-hitarea {{
      position: absolute;
      top: 0;
      bottom: 0;
      left: -22px;
      width: 47px;
      cursor: ew-resize;
      touch-action: none;
      user-select: none;
      -webkit-user-select: none;
    }}
    #swipe-handle {{
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      width: 44px;
      height: 44px;
      border-radius: 50%;
      background: #0F766E;
      color: #FFFFFF;
      border: 2.5px solid #FFFFFF;
      box-shadow: 0 3px 14px rgba(15, 23, 42, 0.55);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 20px;
      font-weight: 700;
      line-height: 1;
      cursor: ew-resize;
      touch-action: none;
      user-select: none;
      -webkit-user-select: none;
      transition: background 0.15s ease, transform 0.15s ease;
    }}
    #swipe-handle:hover, #swipe-divider.dragging #swipe-handle {{
      background: #115E59;
      transform: translate(-50%, -50%) scale(1.06);
    }}
    #swipe-wrapper:fullscreen, #swipe-wrapper:-webkit-full-screen {{
      width: 100vw !important;
      height: 100vh !important;
      border-radius: 0 !important;
      border: none !important;
    }}
    #swipe-wrapper.is-maximized {{
      position: fixed !important;
      inset: 0 !important;
      width: 100vw !important;
      height: 100vh !important;
      z-index: 99999 !important;
      border-radius: 0 !important;
    }}
    #swipe-fs-btn {{
      position: absolute;
      top: 82px;
      left: 10px;
      z-index: 1002;
      width: 34px;
      height: 34px;
      border-radius: 6px;
      border: 2px solid rgba(15, 23, 42, 0.25);
      background: #FFFFFF;
      color: #0F172A;
      font-size: 17px;
      font-weight: 700;
      line-height: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.25);
    }}
    #swipe-fs-btn:hover {{
      background: #F0FDFA;
      color: #0F766E;
      border-color: #0F766E;
    }}
    #swipe-coords {{
      position: absolute;
      left: 12px;
      bottom: 34px;
      z-index: 999;
      padding: 3px 8px;
      border-radius: 5px;
      background: rgba(255, 255, 255, 0.88);
      color: #0F172A;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
      border: 1px solid #CBD5E1;
      pointer-events: none;
    }}
  </style>
</head>
<body>
  <div id="swipe-wrapper">
    <div id="swipe-map"></div>
    <button id="swipe-fs-btn" type="button" title="{_html.escape('Celozaslonski način' if lang == 'sl' else 'Fullscreen')}" aria-label="Fullscreen">⛶</button>
    <div id="swipe-badge-t1" class="swipe-badge">◀ {safe_t1}</div>
    <div id="swipe-badge-t2" class="swipe-badge">{safe_t2} ▶</div>
    <div id="swipe-divider" title="↔">
      <div id="swipe-hitarea"></div>
      <div id="swipe-handle">↔</div>
    </div>
    <div id="swipe-coords">WGS84 (φ, λ): {float(center_lat):.5f}, {float(center_lon):.5f}</div>
  </div>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
  <script>
    (function () {{
      const t1Uri = {_js_json(t1_uri)};
      const t2Uri = {_js_json(t2_uri)};
      const bounds1 = {_js_json(b1)};
      const bounds2 = {_js_json(b2)};
      const fitBounds = {_js_json(fit_bounds)};
      const opacity = {op_val:.3f};
      const basemapDefs = {_js_json(basemap_defs)};
      const aoiPayload = {_js_json(aoi_payload)};
      const aoiLabel = {_js_json(safe_aoi_lbl)};
      const initCenter = [{float(center_lat):.6f}, {float(center_lon):.6f}];

      const map = L.map('swipe-map', {{
        center: initCenter,
        zoom: 12,
        zoomControl: true,
        scrollWheelZoom: true,
        preferCanvas: true,
        maxZoom: 19
      }});

      const baseLayers = {{}};
      basemapDefs.forEach(function (bm) {{
        const layer = L.tileLayer(bm.url, {{
          attribution: bm.attr,
          maxZoom: bm.maxZoom
        }});
        baseLayers[bm.name] = layer;
        if (bm.active) {{
          layer.addTo(map);
        }}
      }});

      const t1Pane = map.createPane('t1Pane');
      t1Pane.style.zIndex = 450;
      t1Pane.style.pointerEvents = 'none';
      t1Pane.style.position = 'absolute';

      const t2Pane = map.createPane('t2Pane');
      t2Pane.style.zIndex = 460;
      t2Pane.style.pointerEvents = 'none';
      t2Pane.style.position = 'absolute';

      const aoiPane = map.createPane('aoiPane');
      aoiPane.style.zIndex = 470;
      aoiPane.style.pointerEvents = 'none';

      L.imageOverlay(t1Uri, bounds1, {{
        pane: 't1Pane',
        opacity: opacity,
        interactive: false
      }}).addTo(map);

      L.imageOverlay(t2Uri, bounds2, {{
        pane: 't2Pane',
        opacity: opacity,
        interactive: false
      }}).addTo(map);

      const overlayLayers = {{}};
      if (aoiPayload) {{
        const aoiStyle = {{
          color: '#0F766E',
          weight: 2.5,
          dashArray: '6, 6',
          fill: false,
          fillOpacity: 0.0,
          pane: 'aoiPane',
          interactive: false
        }};
        let aoiLayer = null;
        if (aoiPayload.kind === 'geojson') {{
          aoiLayer = L.geoJSON(aoiPayload.data, {{ style: function () {{ return aoiStyle; }}, pane: 'aoiPane' }});
        }} else if (aoiPayload.kind === 'polygon') {{
          aoiLayer = L.polygon(aoiPayload.coords, aoiStyle);
        }} else if (aoiPayload.kind === 'rectangle') {{
          aoiLayer = L.rectangle(aoiPayload.bounds, aoiStyle);
        }}
        if (aoiLayer) {{
          aoiLayer.addTo(map);
          overlayLayers['📐 ' + aoiLabel] = aoiLayer;
        }}
      }}

      L.control.scale({{ imperial: false, position: 'bottomleft' }}).addTo(map);
      L.control.layers(baseLayers, overlayLayers, {{ position: 'bottomright', collapsed: true }}).addTo(map);

      map.fitBounds(fitBounds, {{ padding: [15, 15] }});

      const wrapper = document.getElementById('swipe-wrapper');
      const divider = document.getElementById('swipe-divider');
      const coordsEl = document.getElementById('swipe-coords');

      map.on('mousemove', function (ev) {{
        if (ev && ev.latlng && coordsEl) {{
          coordsEl.textContent = 'WGS84 (φ, λ): ' + ev.latlng.lat.toFixed(5) + ', ' + ev.latlng.lng.toFixed(5);
        }}
      }});

      let splitRatio = 0.5;
      let isDragging = false;

      function updateClip() {{
        const size = map.getSize();
        const w = size.x;
        const h = size.y;
        if (!w || !h) return;
        const splitX = Math.max(0, Math.min(w, Math.round(w * splitRatio)));
        divider.style.left = splitX + 'px';

        const nw = map.containerPointToLayerPoint([0, 0]);
        const se = map.containerPointToLayerPoint([w, h]);
        const clipX = map.containerPointToLayerPoint([splitX, 0]).x;

        t1Pane.style.clip = 'rect(' + nw.y + 'px, ' + clipX + 'px, ' + se.y + 'px, ' + nw.x + 'px)';
        t2Pane.style.clip = 'rect(' + nw.y + 'px, ' + se.x + 'px, ' + se.y + 'px, ' + clipX + 'px)';
      }}

      function setFromClientX(clientX) {{
        const rect = wrapper.getBoundingClientRect();
        if (rect.width <= 0) return;
        const ratio = (clientX - rect.left) / rect.width;
        splitRatio = Math.max(0.02, Math.min(0.98, ratio));
        updateClip();
      }}

      function startDrag(e) {{
        isDragging = true;
        divider.classList.add('dragging');
        if (e.preventDefault) e.preventDefault();
        if (e.stopPropagation) e.stopPropagation();
        if (map.dragging && map.dragging.enabled()) {{
          map.dragging.disable();
        }}
        if (e.pointerId !== undefined && divider.setPointerCapture) {{
          try {{ divider.setPointerCapture(e.pointerId); }} catch (_err) {{}}
        }}
        if (e.touches && e.touches.length > 0) {{
          setFromClientX(e.touches[0].clientX);
        }} else if (typeof e.clientX === 'number') {{
          setFromClientX(e.clientX);
        }}
      }}

      function moveDrag(e) {{
        if (!isDragging) return;
        if (e.preventDefault) e.preventDefault();
        if (e.stopPropagation) e.stopPropagation();
        if (e.touches && e.touches.length > 0) {{
          setFromClientX(e.touches[0].clientX);
        }} else if (typeof e.clientX === 'number') {{
          setFromClientX(e.clientX);
        }}
      }}

      function endDrag(e) {{
        if (!isDragging) return;
        isDragging = false;
        divider.classList.remove('dragging');
        if (e && e.pointerId !== undefined && divider.releasePointerCapture) {{
          try {{ divider.releasePointerCapture(e.pointerId); }} catch (_err) {{}}
        }}
        if (map.dragging && !map.dragging.enabled()) {{
          map.dragging.enable();
        }}
      }}

      L.DomEvent.disableClickPropagation(divider);
      L.DomEvent.disableScrollPropagation(divider);

      if (window.PointerEvent) {{
        divider.addEventListener('pointerdown', startDrag);
        window.addEventListener('pointermove', moveDrag);
        window.addEventListener('pointerup', endDrag);
        window.addEventListener('pointercancel', endDrag);
      }} else {{
        divider.addEventListener('mousedown', startDrag);
        divider.addEventListener('touchstart', startDrag, {{ passive: false }});
        window.addEventListener('mousemove', moveDrag);
        window.addEventListener('touchmove', moveDrag, {{ passive: false }});
        window.addEventListener('mouseup', endDrag);
        window.addEventListener('touchend', endDrag);
        window.addEventListener('touchcancel', endDrag);
      }}

      map.on('move zoom moveend zoomend viewreset resize', updateClip);
      map.whenReady(function () {{
        updateClip();
        setTimeout(updateClip, 150);
        setTimeout(updateClip, 400);
      }});
      window.addEventListener('resize', function () {{
        map.invalidateSize();
        updateClip();
      }});

      const fsBtn = document.getElementById('swipe-fs-btn');
      function syncFsIcon() {{
        const inFs = Boolean(document.fullscreenElement || document.webkitFullscreenElement || wrapper.classList.contains('is-maximized'));
        if (fsBtn) fsBtn.textContent = inFs ? '✕' : '⛶';
        setTimeout(function () {{
          map.invalidateSize();
          updateClip();
        }}, 120);
      }}
      if (fsBtn) {{
        L.DomEvent.disableClickPropagation(fsBtn);
        fsBtn.addEventListener('click', function (ev) {{
          ev.preventDefault();
          ev.stopPropagation();
          const inNativeFs = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
          if (inNativeFs) {{
            if (document.exitFullscreen) document.exitFullscreen();
            else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
          }} else if (wrapper.classList.contains('is-maximized')) {{
            wrapper.classList.remove('is-maximized');
            syncFsIcon();
          }} else {{
            const req = wrapper.requestFullscreen || wrapper.webkitRequestFullscreen;
            if (req) {{
              try {{
                const p = req.call(wrapper);
                if (p && typeof p.catch === 'function') {{
                  p.catch(function () {{
                    wrapper.classList.add('is-maximized');
                    syncFsIcon();
                  }});
                }}
              }} catch (_e) {{
                wrapper.classList.add('is-maximized');
                syncFsIcon();
              }}
            }} else {{
              wrapper.classList.add('is-maximized');
              syncFsIcon();
            }}
          }}
        }});
      }}
      document.addEventListener('fullscreenchange', syncFsIcon);
      document.addEventListener('webkitfullscreenchange', syncFsIcon);
    }})();
  </script>
</body>
</html>
"""
    return html_doc


def _parcel_strengths_weaknesses(
    rec: dict[str, Any],
    rec_3d: dict[str, Any] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Derive factual strengths, weaknesses, and exclusion reasons from real computed parcel attributes."""
    strengths: list[str] = []
    weaknesses: list[str] = []
    exclusions: list[str] = []

    lc = str(rec.get("legal_class") or "SIVA")
    if lc == "ZELENA":
        strengths.append("Skladno z OPN (ZELENA cona brez zaznanih trdih izključitev)")
    elif lc == "RUMENA":
        exclusions.append("Pogojna cona (RUMENA) — potrebna dodatna soglasja / preveritve")
    elif lc == "RDEČA":
        isect = rec.get("intersection") or {}
        blk = str(isect.get("block_reason_sl") or "Zaznana izključujoča omejitev OPN / pravni režim")
        exclusions.append(blk)
    else:
        exclusions.append("SIVA — manjka uradni OPN ali premalo podatkov za zanesljivo presojo")

    for rf in rec.get("requirement_failures_sl") or []:
        if rf not in exclusions:
            exclusions.append(str(rf))

    sl = rec.get("mean_slope_deg")
    if sl is not None:
        if float(sl) <= 6.0:
            strengths.append(f"Raven do blag teren (povp. naklon {float(sl):.1f}°)")
        elif float(sl) >= 14.0:
            weaknesses.append(f"Strmejši teren (povp. naklon {float(sl):.1f}° — višji izkopi)")

    sol = rec.get("mean_solar_index")
    if sol is not None:
        if float(sol) >= 65.0:
            strengths.append(f"Dobra osončenost ({float(sol):.0f}/100, lega {rec.get('aspect_dir_sl', '—')})")
        elif float(sol) < 45.0:
            weaknesses.append(f"Slabša osončenost ({float(sol):.0f}/100, lega {rec.get('aspect_dir_sl', '—')})")

    dr = rec.get("dist_roads_m")
    if dr is not None:
        if float(dr) <= 60.0:
            strengths.append(f"Neposredna bližina javne ceste (~{float(dr):.0f} m)")
        elif float(dr) > 200.0:
            weaknesses.append(f"Daljši dostop do javne ceste (~{float(dr):.0f} m)")
    else:
        weaknesses.append("Oddaljenost od ceste ni preverjena (OSM nedosegljiv)")

    ds = rec.get("dist_services_m")
    if ds is not None:
        if float(ds) <= 800.0:
            strengths.append(f"Blizu javnih storitev (~{float(ds):.0f} m)")
        elif float(ds) > 2000.0:
            weaknesses.append(f"Večja oddaljenost od javnih storitev (~{float(ds):.0f} m)")

    bld = rec.get("buildability") or {}
    if bld.get("is_buildable"):
        g_m2 = float(bld.get("remaining_garden_m2") or 0.0)
        strengths.append(
            f"Hiša se geometrijsko prilega (orient. {float(bld.get('orientation_deg') or 0.0):.0f}°, vrt ~{g_m2:.0f} m²)"
        )
    elif bld and not bld.get("house_fits_geometrically", True):
        weaknesses.append("Želene hiše ob odmiku ni mogoče geometrijsko umestiti")

    if rec.get("is_partial_usable"):
        weaknesses.append(f"Delno zazidljiva parcela ({float(rec.get('buildable_share_pct') or 0.0):.0f} % uporabne površine)")

    if rec.get("raster_res_warning_sl"):
        weaknesses.append("Majhna parcela glede na ločljivost rastra DMR")

    if rec_3d is not None:
        p3 = rec_3d.get("placement_3d") or {}
        if p3.get("fits"):
            ew_t = float(p3.get("total_earthworks_m3") or 0.0)
            if ew_t <= 120.0:
                strengths.append(f"Nizka zemeljska dela 3D (~{ew_t:.0f} m³)")
            elif ew_t >= 300.0:
                weaknesses.append(f"Obsežnejši 3D izkopi/nasipi (~{ew_t:.0f} m³)")
            sol_d = p3.get("solstice") or {}
            if sol_d.get("winter_sun_hours") is not None and float(sol_d["winter_sun_hours"]) < 2.5:
                weaknesses.append(f"Kratko zimsko sonce ({float(sol_d['winter_sun_hours']):.1f} h na 21. 12.)")

    return strengths, weaknesses, exclusions


def _build_cadastral_parcel_popup_html(
    rec: dict[str, Any],
    *,
    top_rank: int | None = None,
    rec_3d: dict[str, Any] | None = None,
) -> str:
    """Build clean, scrollable HTML popup for a real cadastral parcel (max-width 360px, max-height 260px)."""
    lc = str(rec.get("legal_class") or "SIVA")
    badge_colors = {
        "ZELENA": ("#16A34A", "#F0FDF4"),
        "RUMENA": ("#D97706", "#FFFBEB"),
        "RDEČA": ("#DC2626", "#FEF2F2"),
        "SIVA": ("#475569", "#F8FAFC"),
    }
    fg_c, bg_c = badge_colors.get(lc, ("#475569", "#F8FAFC"))

    pnum = _html.escape(str(rec.get("parcel_number") or "—"))
    ko_n = _html.escape(str(rec.get("ko_name") or "Ni podatka"))
    ko_c = _html.escape(str(rec.get("ko_code") or ""))
    ko_lbl = f"{ko_n} ({ko_c})" if (ko_c and ko_c != "Ni podatka") else ko_n

    rank_hdr = (
        f"<span style='background:#0F766E;color:#fff;padding:1px 6px;border-radius:10px;font-weight:700;margin-right:6px;'>#{top_rank}</span>"
        if top_rank is not None
        else ""
    )
    status_sl = _html.escape(str(rec.get("legal_status_sl") or lc))

    sl_txt = f"{float(rec['mean_slope_deg']):.1f}°" if rec.get("mean_slope_deg") is not None else "Ni podatka"
    sol_txt = f"{float(rec['mean_solar_index']):.0f}/100 ({_html.escape(str(rec.get('aspect_dir_sl') or '—'))})" if rec.get("mean_solar_index") is not None else "Ni podatka"
    rd_txt = f"~{float(rec['dist_roads_m']):.0f} m" if rec.get("dist_roads_m") is not None else "Ni podatka (OSM)"
    sv_txt = f"~{float(rec['dist_services_m']):.0f} m" if rec.get("dist_services_m") is not None else "Ni podatka (OSM)"

    sc2d = f"{float(rec.get('rank_score') or 0.0):.1f}"
    score_line = f"<b>2D ocena:</b> {sc2d}/100"
    if rec_3d is not None:
        sc3d = f"{float(rec_3d.get('score_3d') or 0.0):.1f}/100" if rec_3d.get("eligible_3d") else "Ni mogoče umestiti"
        chg = _html.escape(str(rec_3d.get("rank_change_sl") or ""))
        score_line = f"<b>2D / 3D ocena:</b> {float(rec_3d.get('score_2d') or 0.0):.1f} → {sc3d}"
        if chg:
            score_line += f"<br/><span style='color:#0F766E;'>{chg}</span>"

    strengths, weaknesses, exclusions = _parcel_strengths_weaknesses(rec, rec_3d=rec_3d)

    def _ul(items: list[str], color: str) -> str:
        if not items:
            return ""
        lis = "".join(f"<li style='margin:1px 0;'>{_html.escape(it)}</li>" for it in items[:4])
        return f"<ul style='margin:2px 0 4px 16px;padding:0;color:{color};'>{lis}</ul>"

    parts = [
        "<div style='min-width:280px;max-width:360px;max-height:260px;overflow-y:auto;font-family:Inter,Arial,sans-serif;font-size:12px;line-height:1.4;padding:4px 6px;color:#0F172A;'>",
        f"<div style='font-weight:700;font-size:13px;margin-bottom:4px;'>{rank_hdr}Parcela {pnum} · K.O. {ko_lbl}</div>",
        f"<div style='display:inline-block;background:{bg_c};color:{fg_c};border:1px solid {fg_c};border-radius:4px;padding:1px 6px;font-weight:600;margin-bottom:6px;'>{status_sl}</div>",
        f"<div><b>Površina / Uporabna:</b> {float(rec.get('total_area_m2') or 0.0):,.0f} m² / {float(rec.get('usable_area_m2') or 0.0):,.0f} m² ({float(rec.get('buildable_share_pct') or 0.0):.0f} %)</div>",
        f"<div><b>Naklon / Sonce:</b> {sl_txt} · {sol_txt}</div>",
        f"<div><b>Cesta / Storitve:</b> {rd_txt} · {sv_txt}</div>",
        f"<div style='margin-top:3px;'>{score_line}</div>",
    ]
    if strengths:
        parts.append("<div style='margin-top:5px;font-weight:700;color:#15803D;'>Prednosti:</div>" + _ul(strengths, "#166534"))
    if weaknesses:
        parts.append("<div style='margin-top:4px;font-weight:700;color:#B45309;'>Slabosti / opozorila:</div>" + _ul(weaknesses, "#92400E"))
    if exclusions:
        parts.append("<div style='margin-top:4px;font-weight:700;color:#B91C1C;'>Razlogi izključitve / omejitve:</div>" + _ul(exclusions, "#991B1B"))
    parts.append("</div>")
    return "".join(parts)


def build_interactive_cadastral_parcel_map(
    spatial_bundle: dict[str, Any],
    cadastral_analysis: dict[str, Any],
    *,
    top5_3d_res: dict[str, Any] | None = None,
    mcda_result: dict[str, Any] | None = None,
    opn_gdf: Any = None,
    selected_parcel_id: str | None = None,
    max_draw_parcels: int = 160,
) -> folium.Map:
    """Build full interactive cadastral parcel map with collapsible LayerControl and tight fit_bounds.

    Toggleable layers:
    - Ortofoto (Esri Satelit + GURS DOF 0,25 m)
    - Dejanske parcelne meje (ZELENA / RUMENA / RDEČA / SIVA) with rich scrollable popups
    - Parcelne številke
    - Namenska raba prostora (OPN)
    - Karta primernosti (MCDA)
    - Prostorske omejitve
    - Zazidljivi del posamezne parcele
    - Predlagani položaj stavbe
    - Top 5 najprimernejših parcel (oznake 1–5)
    """
    from pyproj import Transformer
    from shapely.geometry import box as _shp_box, mapping as _shp_mapping
    from shapely.ops import transform as _shp_transform

    mg = spatial_bundle["master_grid"]
    to_wgs = Transformer.from_crs(EPSG_D96TM, EPSG_WGS84, always_xy=True).transform
    records: list[dict[str, Any]] = list(cadastral_analysis.get("records") or [])[:max_draw_parcels]

    # Map Top-5 3D re-ranked parcels if available; else fall back to Top-5 recommended_records
    rec3d_by_pid: dict[str, dict[str, Any]] = {}
    top5_ranked: list[tuple[int, dict[str, Any], dict[str, Any] | None]] = []
    if top5_3d_res and top5_3d_res.get("status") == "ok" and top5_3d_res.get("comparison_result"):
        comp_ord = top5_3d_res["comparison_result"].get("parcels_ordered_3d") or []
        rec_by_name = {str(r["name"]): r for r in records}
        for r3 in comp_ord:
            pid = str(r3.get("parcel_id") or r3.get("name"))
            rec3d_by_pid[pid] = r3
            rec3d_by_pid[str(r3["name"])] = r3
            if r3.get("eligible_3d") and r3.get("rank_3d") is not None and len(top5_ranked) < 5:
                base_r = rec_by_name.get(str(r3["name"])) or r3
                top5_ranked.append((int(r3["rank_3d"]), base_r, r3))
    else:
        for idx_t, r_rec in enumerate((cadastral_analysis.get("recommended_records") or [])[:5], start=1):
            top5_ranked.append((idx_t, r_rec, None))

    top_rank_by_pid: dict[str, int] = {}
    for rk, br, _ in top5_ranked:
        top_rank_by_pid[str(br.get("parcel_id") or br.get("name"))] = rk
        top_rank_by_pid[str(br.get("name"))] = rk

    center_lat = float(mg.get("center_lat", 46.05))
    center_lon = float(mg.get("center_lon", 14.51))
    m = folium.Map(location=[center_lat, center_lon], zoom_start=16, tiles=None, control_scale=True)

    # 1. Basemaps: Esri Satelit + GURS DOF 0,25 m + OpenStreetMap
    folium.TileLayer(
        tiles=SLIPPY_BASEMAP_SPECS["satellite"]["tiles"],
        attr=SLIPPY_BASEMAP_SPECS["satellite"]["attr"],
        name="🛰️ Ortofoto — Esri Satelit",
        max_zoom=19,
        show=True,
    ).add_to(m)
    folium.WmsTileLayer(
        url=SLIPPY_BASEMAP_SPECS["gurs_dof"]["wms_url"],
        layers=SLIPPY_BASEMAP_SPECS["gurs_dof"]["wms_layers"],
        fmt="image/jpeg",
        transparent=False,
        version="1.1.1",
        attr=SLIPPY_BASEMAP_SPECS["gurs_dof"]["attr"],
        name="🇸🇮 Ortofoto — GURS DOF 0,25 m",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="🗺️ OpenStreetMap",
        max_zoom=19,
        show=False,
    ).add_to(m)

    # 2. MCDA Suitability Raster Layer (strictly masked to AOI)
    fg_mcda = folium.FeatureGroup(name="🎯 Karta primernosti (MCDA)", show=False)
    if mcda_result is not None and mcda_result.get("suitability_score") is not None:
        try:
            suit_da = mcda_result["suitability_score"]
            aoi_m = (spatial_bundle.get("rasters") or {}).get("aoi_mask")
            if aoi_m is not None:
                suit_da = suit_da.where(np.asarray(aoi_m.values) > 0.5)
            ov_mcda = raster_to_map_overlay_png(suit_da, cmap_name="RdYlGn", vmin=0.0, vmax=100.0, opacity=0.65)
            folium.raster_layers.ImageOverlay(
                image=ov_mcda["data_uri"],
                bounds=ov_mcda["bounds"],
                opacity=0.65,
                name="Karta primernosti (MCDA)",
                interactive=False,
            ).add_to(fg_mcda)
        except Exception:
            pass
    fg_mcda.add_to(m)

    # 3. OPN Namenska raba prostora (clipped to parcels bounding box)
    fg_opn = folium.FeatureGroup(name="🏛️ Namenska raba prostora (OPN)", show=False)
    eff_opn = opn_gdf if (opn_gdf is not None and not getattr(opn_gdf, "empty", True)) else (spatial_bundle.get("vectors") or {}).get("opn_gdf")
    all_parcel_bounds_d96: list[tuple[float, float, float, float]] = [
        r["polygon_d96"].bounds for r in records if r.get("polygon_d96") is not None and not r["polygon_d96"].is_empty
    ]
    if eff_opn is not None and not getattr(eff_opn, "empty", True) and all_parcel_bounds_d96:
        minx = min(b[0] for b in all_parcel_bounds_d96) - 120.0
        miny = min(b[1] for b in all_parcel_bounds_d96) - 120.0
        maxx = max(b[2] for b in all_parcel_bounds_d96) + 120.0
        maxy = max(b[3] for b in all_parcel_bounds_d96) + 120.0
        clip_box = _shp_box(minx, miny, maxx, maxy)
        try:
            opn_sub = eff_opn.to_crs(EPSG_D96TM) if str(getattr(eff_opn, "crs", "")) != EPSG_D96TM else eff_opn
            opn_hits = opn_sub[opn_sub.intersects(clip_box)].head(180)
            opn_colors = {"S": "#F97316", "C": "#A855F7", "K": "#84CC16", "G": "#15803D", "V": "#0284C7", "I": "#64748B", "P": "#64748B"}
            for _, orow in opn_hits.iterrows():
                og = orow.geometry.intersection(clip_box)
                if og is None or og.is_empty:
                    continue
                code = str(orow.get("PNRP") or orow.get("NRP") or orow.get("nrp_oznaka") or orow.get("NAMENSKA_RABA") or "").strip().upper()
                eup = str(orow.get("EUP") or orow.get("eup_oznaka") or "—").strip()
                col = opn_colors.get(code[:1], "#94A3B8")
                gw = _shp_transform(to_wgs, og)
                folium.GeoJson(
                    {"type": "Feature", "geometry": _shp_mapping(gw), "properties": {"nrp": code, "eup": eup}},
                    tooltip=f"OPN: {code or '—'} (EUP: {eup})",
                    style_function=lambda _f, _c=col: {"color": _c, "weight": 1.0, "fillColor": _c, "fillOpacity": 0.22},
                ).add_to(fg_opn)
        except Exception:
            pass
    fg_opn.add_to(m)

    # 4. FeatureGroups for Parcel Borders, Numbers, Constraints, Buildable Envelopes, Proposed Houses, Top 5
    fg_borders = folium.FeatureGroup(name="📐 Dejanske parcelne meje", show=True)
    fg_numbers = folium.FeatureGroup(name="🔢 Parcelne številke", show=True)
    fg_constraints = folium.FeatureGroup(name="⛔ Prostorske omejitve", show=False)
    fg_buildable = folium.FeatureGroup(name="🟢 Zazidljivi del parcele", show=True)
    fg_houses = folium.FeatureGroup(name="🏠 Predlagani položaj stavbe", show=True)
    fg_top5 = folium.FeatureGroup(name="🏆 Top 5 najprimernejših parcel (1–5)", show=True)

    status_palette = {
        "ZELENA": ("#16A34A", "#22C55E"),
        "RUMENA": ("#D97706", "#FACC15"),
        "RDEČA": ("#DC2626", "#EF4444"),
        "SIVA": ("#64748B", "#94A3B8"),
    }
    map_bounds_wgs: list[list[float]] = []

    for idx_r, rec in enumerate(records):
        poly_d96 = rec.get("polygon_d96")
        if poly_d96 is None or poly_d96.is_empty:
            continue
        pid = str(rec.get("parcel_id") or rec.get("parcel_number") or idx_r)
        pname = str(rec.get("name") or rec.get("parcel_number") or pid)
        lc = str(rec.get("legal_class") or "SIVA")
        stroke_c, fill_c = status_palette.get(lc, ("#64748B", "#94A3B8"))
        is_sel = selected_parcel_id is not None and str(selected_parcel_id) in (pid, str(rec.get("parcel_number")), pname)
        top_rk = top_rank_by_pid.get(pid) or top_rank_by_pid.get(pname)
        r3_match = rec3d_by_pid.get(pid) or rec3d_by_pid.get(pname)

        try:
            poly_wgs = _shp_transform(to_wgs, poly_d96)
            bminx, bminy, bmaxx, bmaxy = poly_wgs.bounds
            map_bounds_wgs.extend([[bminy, bminx], [bmaxy, bmaxx]])
        except Exception:
            continue

        # Scrollable rich popup + concise 2-line tooltip
        popup_html = _build_cadastral_parcel_popup_html(rec, top_rank=top_rk, rec_3d=r3_match)
        tip_html = (
            f"<b>Parc. {_html.escape(str(rec.get('parcel_number') or '—'))}</b> ({_html.escape(str(rec.get('ko_name') or '—'))})<br/>"
            f"{_html.escape(str(rec.get('legal_status_sl') or lc))} · {float(rec.get('total_area_m2') or 0.0):,.0f} m²"
        )
        gj_layer = folium.GeoJson(
            {"type": "Feature", "geometry": _shp_mapping(poly_wgs), "properties": {"parcel_id": pid}},
            tooltip=folium.Tooltip(tip_html, sticky=True),
            style_function=lambda _f, _sc="#0284C7" if is_sel else stroke_c, _fc=fill_c, _w=3.2 if is_sel else 1.8, _fo=0.32 if is_sel else 0.18: {
                "color": _sc,
                "weight": _w,
                "fillColor": _fc,
                "fillOpacity": _fo,
            },
        )
        folium.Popup(popup_html, max_width=380, auto_pan=True).add_to(gj_layer)
        gj_layer.add_to(fg_borders)

        # Parcel number label (cap at 100 labels to keep map crisp)
        if idx_r < 100:
            try:
                rp_wgs = _shp_transform(to_wgs, poly_d96.representative_point())
                pnum_lbl = _html.escape(str(rec.get("parcel_number") or ""))
                folium.Marker(
                    location=[float(rp_wgs.y), float(rp_wgs.x)],
                    icon=folium.DivIcon(
                        html=(
                            f"<div style='font-size:10px;font-weight:700;color:#0F172A;"
                            f"background:rgba(255,255,255,0.82);border:1px solid rgba(15,23,42,0.25);"
                            f"border-radius:3px;padding:0px 3px;white-space:nowrap;transform:translate(-50%,-50%);'>"
                            f"{pnum_lbl}</div>"
                        )
                    ),
                ).add_to(fg_numbers)
            except Exception:
                pass

        # Spatial constraints layer (RDEČA / RUMENA intersections inside parcel)
        isect = rec.get("intersection") or {}
        for ck_geom, ck_col, ck_lbl in (
            ("rdeca_geom_d96", "#DC2626", "Trda izključitev (RDEČA)"),
            ("rumena_geom_d96", "#F59E0B", "Pogojna omejitev (RUMENA)"),
        ):
            cg = isect.get(ck_geom)
            if cg is not None and not cg.is_empty:
                try:
                    cg_wgs = _shp_transform(to_wgs, cg)
                    folium.GeoJson(
                        {"type": "Feature", "geometry": _shp_mapping(cg_wgs), "properties": {}},
                        tooltip=f"{ck_lbl} — Parc. {rec.get('parcel_number')}",
                        style_function=lambda _f, _c=ck_col: {"color": _c, "weight": 1.2, "fillColor": _c, "fillOpacity": 0.42, "dashArray": "4 3"},
                    ).add_to(fg_constraints)
                except Exception:
                    pass

        # Buildable envelope layer (after inward setback & subtracting exclusions)
        bld = (r3_match.get("buildability") if r3_match else None) or rec.get("buildability") or {}
        env_d96 = bld.get("buildable_envelope_d96") or rec.get("usable_poly_d96")
        if env_d96 is not None and not env_d96.is_empty and lc == "ZELENA":
            try:
                env_wgs = _shp_transform(to_wgs, env_d96)
                folium.GeoJson(
                    {"type": "Feature", "geometry": _shp_mapping(env_wgs), "properties": {}},
                    tooltip=f"Zazidljivo polje: {float(env_d96.area):,.0f} m² (Parc. {rec.get('parcel_number')})",
                    style_function=lambda _f: {"color": "#059669", "weight": 1.6, "fillColor": "#10B981", "fillOpacity": 0.25, "dashArray": "5 3"},
                ).add_to(fg_buildable)
            except Exception:
                pass

        # Proposed house footprint layer
        house_d96 = None
        h_orient = None
        h_ew = None
        if r3_match and (r3_match.get("placement_3d") or {}).get("fits"):
            p3 = r3_match["placement_3d"]
            house_d96 = p3.get("house_poly_d96")
            h_orient = p3.get("orientation_deg")
            h_ew = p3.get("total_earthworks_m3")
        elif bld.get("house_fits_geometrically") and bld.get("house_poly_d96") is not None:
            house_d96 = bld.get("house_poly_d96")
            h_orient = bld.get("orientation_deg")
            h_ew = bld.get("total_earthworks_m3")

        if house_d96 is not None and not house_d96.is_empty:
            try:
                hwgs = _shp_transform(to_wgs, house_d96)
                htip = f"🏠 Predlagana stavba (Parc. {rec.get('parcel_number')})"
                if h_orient is not None:
                    htip += f" · orient. {float(h_orient):.0f}°"
                if h_ew is not None:
                    htip += f" · zem. dela ~{float(h_ew):.0f} m³"
                folium.GeoJson(
                    {"type": "Feature", "geometry": _shp_mapping(hwgs), "properties": {}},
                    tooltip=htip,
                    style_function=lambda _f: {"color": "#0F172A", "weight": 2.2, "fillColor": "#F59E0B", "fillOpacity": 0.72},
                ).add_to(fg_houses)
            except Exception:
                pass

    # Top 5 highlighted outlines + numbered badges 1..5
    for rk, br, r3 in top5_ranked[:5]:
        p_d96 = br.get("polygon_d96")
        if p_d96 is None or p_d96.is_empty:
            continue
        try:
            pwgs = _shp_transform(to_wgs, p_d96)
            cpw = _shp_transform(to_wgs, p_d96.representative_point())
            popup_t5 = _build_cadastral_parcel_popup_html(br, top_rank=rk, rec_3d=r3)
            g5 = folium.GeoJson(
                {"type": "Feature", "geometry": _shp_mapping(pwgs), "properties": {"rank": rk}},
                tooltip=f"🏆 #{rk}: {br.get('name')} (Ocena {float((r3 or br).get('score_3d') or br.get('rank_score') or 0.0):.1f})",
                style_function=lambda _f, _rk=rk: {
                    "color": "#0F766E" if _rk == 1 else "#D97706",
                    "weight": 3.4 if _rk == 1 else 2.6,
                    "fillColor": "#14B8A6" if _rk == 1 else "#F59E0B",
                    "fillOpacity": 0.14,
                },
            )
            folium.Popup(popup_t5, max_width=380, auto_pan=True).add_to(g5)
            g5.add_to(fg_top5)
            badge_bg = "#0F766E" if rk == 1 else "#D97706"
            folium.Marker(
                location=[float(cpw.y), float(cpw.x)],
                icon=folium.DivIcon(
                    html=(
                        f"<div style='width:24px;height:24px;line-height:22px;text-align:center;"
                        f"border-radius:50%;background:{badge_bg};color:#FFFFFF;font-weight:800;font-size:12px;"
                        f"border:2px solid #FFFFFF;box-shadow:0 1px 4px rgba(0,0,0,0.45);"
                        f"transform:translate(-50%,-50%);'>{rk}</div>"
                    )
                ),
                popup=folium.Popup(popup_t5, max_width=380, auto_pan=True),
            ).add_to(fg_top5)
        except Exception:
            continue

    fg_borders.add_to(m)
    fg_numbers.add_to(m)
    fg_constraints.add_to(m)
    fg_buildable.add_to(m)
    fg_houses.add_to(m)
    fg_top5.add_to(m)

    # Optional official GURS KN WMS reference tiles
    folium.WmsTileLayer(
        url=GURS_WMS_ENDPOINT,
        layers=GURS_KN_LAYERS,
        fmt="image/png",
        transparent=True,
        version="1.1.1",
        attr="© GURS — Kataster nepremičnin",
        name="📐 GURS KN (uradni WMS sloj)",
        overlay=True,
        control=True,
        show=False,
    ).add_to(m)

    if map_bounds_wgs:
        m.fit_bounds(map_bounds_wgs, padding=(24, 24))
    else:
        bb_wgs = mg.get("bbox_4326")
        if bb_wgs and len(bb_wgs) == 4:
            m.fit_bounds([[bb_wgs[1], bb_wgs[0]], [bb_wgs[3], bb_wgs[2]]], padding=(24, 24))

    Fullscreen(position="topleft").add_to(m)
    MousePosition(position="bottomleft", separator=" , ", num_digits=5, prefix="WGS84:").add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


