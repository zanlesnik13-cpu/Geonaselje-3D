"""Geodetic Cartography & QGIS-Style Print Layout Composer.

Renders publication-grade metric maps strictly in the raster's true projected CRS
(D96/TM ``EPSG:3794`` or global auto-UTM) with 1:1 equal metric aspect ratio
(zero Web Mercator distortion).

Key Capabilities
----------------
- Unified, JSON-serializable ``DEFAULT_LAYOUT_CONFIG`` + ``merge_layout_config(...)``
  shared by Workspace 4 UI and the AI EO Assistant.
- 4 paper formats (``A4_LANDSCAPE``, ``A4_PORTRAIT``, ``A3_LANDSCAPE``, ``SQUARE_1_1``)
  and 3 cartographic themes (``classic_light``, ``minimal_white``, ``dark_technical``).
- Full placement control for Title Block, Custom Note, Coordinate Grid (``lines``,
  ``crosses``, ``ticks_only``), AOI Outline, North Arrow (3 styles × 3 sizes × 4 corners),
  Scale Bar (2 styles × 4 corners + numeric scale), Legend (right panel, bottom panel,
  or 3 inside-map corners), zero-dependency Vector Inset Locator Map (Slovenia outline
  with cities or global ±3° graticule), and optional geodetic point markers.
- Collision-aware corner stacking so inside-map elements never overlap.
- Exports 150 DPI preview PNG, 300 DPI print PNG, and 300 DPI vector-text PDF with
  immediate ``plt.close(fig)`` + ``gc.collect()`` memory cleanup.
"""

from __future__ import annotations

import copy
import gc
import html
import io
import math
import re
import textwrap
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import rioxarray  # noqa: F401 - registers .rio accessor
import xarray as xr
from pyproj import CRS, Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as shapely_transform

from geodezija_crs import (
    CRS_D96TM,
    CRS_WGS84,
    EPSG_D96TM,
    is_in_slovenia,
    normalize_crs,
)

# ---------------------------------------------------------------------------
# Constants: Page Formats, Themes, Grid Steps, Optical Wavelengths
# ---------------------------------------------------------------------------
MM_TO_INCH: float = 1.0 / 25.4

PAGE_FORMATS: dict[str, dict[str, Any]] = {
    "A4_LANDSCAPE": {
        "width_mm": 297.0,
        "height_mm": 210.0,
        "figsize": (297.0 * MM_TO_INCH, 210.0 * MM_TO_INCH),
        "orientation": "landscape",
    },
    "A4_PORTRAIT": {
        "width_mm": 210.0,
        "height_mm": 297.0,
        "figsize": (210.0 * MM_TO_INCH, 297.0 * MM_TO_INCH),
        "orientation": "portrait",
    },
    "A3_LANDSCAPE": {
        "width_mm": 420.0,
        "height_mm": 297.0,
        "figsize": (420.0 * MM_TO_INCH, 297.0 * MM_TO_INCH),
        "orientation": "landscape",
    },
    "SQUARE_1_1": {
        "width_mm": 210.0,
        "height_mm": 210.0,
        "figsize": (210.0 * MM_TO_INCH, 210.0 * MM_TO_INCH),
        "orientation": "square",
    },
}

# Legacy lowercase aliases kept for 100% backward compatibility
_FORMAT_ALIASES: dict[str, str] = {
    "a4_landscape": "A4_LANDSCAPE",
    "a4_portrait": "A4_PORTRAIT",
    "a3_landscape": "A3_LANDSCAPE",
    "square": "SQUARE_1_1",
    "square_1_1": "SQUARE_1_1",
}

THEME_STYLES: dict[str, dict[str, Any]] = {
    "classic_light": {
        "paper_bg": "#FFFFFF",
        "panel_bg": "#FFFFFF",
        "footer_bg": "#F8FAFC",
        "nodata_bg": "#EEF2F6",
        "text_primary": "#0F172A",
        "text_secondary": "#334155",
        "text_muted": "#64748B",
        "border": "#334155",
        "divider": "#CBD5E1",
        "accent": "#0F766E",
        "overlay_bg": "#FFFFFF",
        "overlay_edge": "#334155",
        "overlay_alpha": 0.92,
        "sheet_border": True,
        "inset_land": "#CCFBF1",
        "inset_land_edge": "#0F766E",
        "inset_bg": "#F8FAFC",
    },
    "minimal_white": {
        "paper_bg": "#FFFFFF",
        "panel_bg": "#FFFFFF",
        "footer_bg": "#FFFFFF",
        "nodata_bg": "#F1F5F9",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "border": "#94A3B8",
        "divider": "#E2E8F0",
        "accent": "#0F766E",
        "overlay_bg": "#FFFFFF",
        "overlay_edge": "#94A3B8",
        "overlay_alpha": 0.90,
        "sheet_border": False,
        "inset_land": "#E2E8F0",
        "inset_land_edge": "#334155",
        "inset_bg": "#FFFFFF",
    },
    "dark_technical": {
        "paper_bg": "#0F172A",
        "panel_bg": "#1E293B",
        "footer_bg": "#1E293B",
        "nodata_bg": "#1E293B",
        "text_primary": "#F8FAFC",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "border": "#475569",
        "divider": "#334155",
        "accent": "#14B8A6",
        "overlay_bg": "#0F172A",
        "overlay_edge": "#475569",
        "overlay_alpha": 0.88,
        "sheet_border": True,
        "inset_land": "#134E4A",
        "inset_land_edge": "#2DD4BF",
        "inset_bg": "#0F172A",
    },
}

NICE_GRID_INTERVALS_M: tuple[int, ...] = (
    100,
    250,
    500,
    1000,
    2000,
    5000,
    10000,
    20000,
    50000,
)

NICE_SCALEBAR_LENGTHS_M: tuple[int, ...] = (
    50,
    100,
    200,
    250,
    500,
    1000,
    2000,
    2500,
    5000,
    10000,
    20000,
    25000,
    50000,
)

BAND_WAVELENGTH_LABELS: dict[str, str] = {
    "B02": "B02 (490 nm — Blue)",
    "B03": "B03 (560 nm — Green)",
    "B04": "B04 (665 nm — Red)",
    "B05": "B05 (705 nm — Red Edge)",
    "B08": "B08 (842 nm — NIR)",
    "B11": "B11 (1610 nm — SWIR 1)",
    "B12": "B12 (2190 nm — SWIR 2)",
    "VV": "VV [dB]",
    "VH": "VH [dB]",
    "VV-VH": "VV − VH [dB]",
}

# Palette (strictly cartographic teal / slate, zero purple/violet)
COLOR_TEAL = "#0F766E"
COLOR_SLATE_900 = "#0F172A"
COLOR_SLATE_700 = "#334155"
COLOR_SLATE_500 = "#64748B"
COLOR_SLATE_300 = "#CBD5E1"
COLOR_BG_LIGHT = "#F8FAFC"
COLOR_NODATA = "#EEF2F6"

# Lightweight simplified Slovenia national boundary in WGS84 (lon, lat) — zero external dependencies
SLOVENIA_OUTLINE_WGS84: tuple[tuple[float, float], ...] = (
    (13.71, 46.52),  # Peč / Tromeja (Rateče)
    (14.08, 46.46),  # Karavanke W
    (14.54, 46.43),  # Jezersko
    (14.86, 46.51),  # Koroška / Mežica
    (15.05, 46.63),  # Dravograd / Radlje
    (15.56, 46.68),  # Šentilj
    (15.98, 46.69),  # Gornja Radgona
    (16.12, 46.87),  # Goričko N (Kuzma)
    (16.36, 46.84),  # Hodoš
    (16.59, 46.48),  # Lendava / Pince
    (16.25, 46.48),  # Ljutomer
    (16.14, 46.39),  # Ormož
    (15.86, 46.28),  # Haloze
    (15.65, 46.15),  # Rogaška / Bizeljsko
    (15.68, 45.88),  # Brežice
    (15.32, 45.73),  # Gorjanci / Metlika
    (15.35, 45.55),  # Črnomelj / Vinica
    (15.05, 45.45),  # Kolpa S
    (14.70, 45.53),  # Osilnica
    (14.43, 45.56),  # Snežnik
    (14.12, 45.47),  # Ilirska Bistrica / Brkini
    (13.86, 45.45),  # Dragonja
    (13.59, 45.52),  # Piran
    (13.73, 45.56),  # Koper
    (13.86, 45.65),  # Kras / Sežana
    (13.64, 45.85),  # Nova Gorica
    (13.50, 46.00),  # Goriška Brda
    (13.42, 46.24),  # Breginj / Kobarid
    (13.55, 46.37),  # Bovec / Kanin
    (13.68, 46.45),  # Mangart
    (13.71, 46.52),  # Close loop
)

SLOVENIA_REF_CITIES: tuple[tuple[str, float, float], ...] = (
    ("LJ", 14.506, 46.057),
    ("MB", 15.646, 46.555),
    ("KP", 13.730, 45.548),
)

# ---------------------------------------------------------------------------
# Unified QGIS-Style MapLayoutConfig (JSON-serializable)
# ---------------------------------------------------------------------------
DEFAULT_LAYOUT_CONFIG: dict[str, Any] = {
    # 1. Page & Theme
    "paper_format": "A4_LANDSCAPE",
    "theme": "classic_light",
    "dpi_export": 300,
    "dpi_preview": 150,
    "map_border_width": 1.2,
    # 2. Title Block & Metadata
    "show_title": True,
    "title": "",
    "subtitle": "",
    "author": "",
    "title_position": "top_left",
    "show_footer": True,
    "custom_note_text": "",
    "custom_note_position": "bottom_right",
    # 3. Coordinate Grid & Ticks
    "show_grid": True,
    "grid_spacing": "auto",
    "grid_style": "lines",
    "grid_color": "light",
    "grid_alpha": 0.45,
    "show_aoi_outline": True,
    "aoi_outline_color": "#0F766E",
    # 4. North Arrow
    "show_north_arrow": True,
    "north_position": "top_right",
    "north_style": "classic_compass",
    "north_size": "medium",
    # 5. Scale Bar
    "show_scale_bar": True,
    "scale_position": "bottom_left",
    "scale_style": "alternating_bar",
    "show_numeric_scale": True,
    # 6. Legend & Colorbar
    "show_legend": True,
    "legend_position": "right_panel",
    "legend_title": "",
    "show_metadata_in_legend": True,
    # 7. Overview / Inset Locator Map
    "show_inset_map": False,
    "inset_position": "right_panel_bottom",
    # 8. Vector / Point Annotations
    "markers": [],
}

LAYOUT_PRESETS: dict[str, dict[str, Any]] = {
    "thesis": {
        "paper_format": "A4_LANDSCAPE",
        "theme": "classic_light",
        "map_border_width": 1.2,
        "show_title": True,
        "title_position": "top_left",
        "show_footer": True,
        "show_grid": True,
        "grid_style": "lines",
        "grid_color": "light",
        "grid_alpha": 0.45,
        "show_aoi_outline": True,
        "aoi_outline_color": "#0F766E",
        "show_north_arrow": True,
        "north_position": "top_right",
        "north_style": "classic_compass",
        "north_size": "medium",
        "show_scale_bar": True,
        "scale_position": "bottom_left",
        "scale_style": "alternating_bar",
        "show_numeric_scale": True,
        "show_legend": True,
        "legend_position": "right_panel",
        "show_metadata_in_legend": True,
        "show_inset_map": True,
        "inset_position": "right_panel_bottom",
    },
    "poster": {
        "paper_format": "A3_LANDSCAPE",
        "theme": "minimal_white",
        "map_border_width": 0.9,
        "show_title": True,
        "title_position": "inside_top_center",
        "show_footer": False,
        "show_grid": True,
        "grid_style": "ticks_only",
        "grid_color": "dark",
        "grid_alpha": 0.35,
        "show_aoi_outline": False,
        "aoi_outline_color": "#FFFFFF",
        "show_north_arrow": True,
        "north_position": "top_right",
        "north_style": "minimal_arrow",
        "north_size": "small",
        "show_scale_bar": True,
        "scale_position": "bottom_left",
        "scale_style": "simple_line",
        "show_numeric_scale": True,
        "show_legend": True,
        "legend_position": "inside_bottom_right",
        "show_metadata_in_legend": False,
        "show_inset_map": False,
        "inset_position": "bottom_right",
    },
    "crisis": {
        "paper_format": "A4_LANDSCAPE",
        "theme": "dark_technical",
        "map_border_width": 1.3,
        "show_title": True,
        "title_position": "top_left",
        "show_footer": True,
        "show_grid": True,
        "grid_style": "crosses",
        "grid_color": "teal",
        "grid_alpha": 0.65,
        "show_aoi_outline": True,
        "aoi_outline_color": "#DC2626",
        "show_north_arrow": True,
        "north_position": "top_right",
        "north_style": "geodetic_star",
        "north_size": "medium",
        "show_scale_bar": True,
        "scale_position": "bottom_left",
        "scale_style": "alternating_bar",
        "show_numeric_scale": True,
        "show_legend": True,
        "legend_position": "right_panel",
        "show_metadata_in_legend": True,
        "show_inset_map": True,
        "inset_position": "right_panel_bottom",
    },
}

_VALID_TITLE_POS = ("top_left", "top_center", "inside_top_left", "inside_top_center", "none")
_VALID_NOTE_POS = ("bottom_left", "bottom_right", "below_legend", "none")
_VALID_GRID_STYLES = ("lines", "crosses", "ticks_only")
_VALID_GRID_COLORS = ("light", "dark", "teal")
_VALID_CORNERS = ("top_right", "top_left", "bottom_right", "bottom_left")
_VALID_NORTH_STYLES = ("classic_compass", "minimal_arrow", "geodetic_star")
_VALID_NORTH_SIZES = ("small", "medium", "large")
_VALID_SCALE_STYLES = ("alternating_bar", "simple_line")
_VALID_LEGEND_POS = (
    "right_panel",
    "bottom_panel",
    "inside_bottom_right",
    "inside_top_right",
    "inside_bottom_left",
)
_VALID_INSET_POS = ("bottom_right", "top_right", "bottom_left", "top_left", "right_panel_bottom")


def merge_layout_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a validated, JSON-serializable ``MapLayoutConfig`` dict merged over defaults."""
    cfg = copy.deepcopy(DEFAULT_LAYOUT_CONFIG)
    if not isinstance(overrides, dict):
        return cfg

    for key, val in overrides.items():
        if val is None and key not in ("grid_spacing",):
            continue
        if key in cfg:
            cfg[key] = copy.deepcopy(val)

    # Normalize paper format (accepts both uppercase & legacy lowercase)
    raw_fmt = str(cfg.get("paper_format", "A4_LANDSCAPE")).strip()
    norm_fmt = _FORMAT_ALIASES.get(raw_fmt.lower(), raw_fmt.upper())
    cfg["paper_format"] = norm_fmt if norm_fmt in PAGE_FORMATS else "A4_LANDSCAPE"

    # Normalize theme
    if cfg.get("theme") not in THEME_STYLES:
        cfg["theme"] = "classic_light"

    # Numeric bounds
    try:
        cfg["dpi_export"] = max(150, min(600, int(cfg.get("dpi_export", 300))))
    except Exception:
        cfg["dpi_export"] = 300
    try:
        cfg["dpi_preview"] = max(72, min(300, int(cfg.get("dpi_preview", 150))))
    except Exception:
        cfg["dpi_preview"] = 150
    try:
        cfg["map_border_width"] = max(0.4, min(3.0, float(cfg.get("map_border_width", 1.2))))
    except Exception:
        cfg["map_border_width"] = 1.2
    try:
        cfg["grid_alpha"] = max(0.10, min(1.0, float(cfg.get("grid_alpha", 0.45))))
    except Exception:
        cfg["grid_alpha"] = 0.45

    # Grid spacing ("auto" or positive int meters)
    gs = cfg.get("grid_spacing", "auto")
    if gs in (None, "", 0, "0", "auto", "AUTO"):
        cfg["grid_spacing"] = "auto"
    else:
        try:
            gs_i = int(gs)
            cfg["grid_spacing"] = gs_i if gs_i > 0 else "auto"
        except Exception:
            cfg["grid_spacing"] = "auto"

    # Enum validations
    if cfg.get("title_position") not in _VALID_TITLE_POS:
        cfg["title_position"] = "top_left"
    if cfg.get("custom_note_position") not in _VALID_NOTE_POS:
        cfg["custom_note_position"] = "bottom_right"
    if cfg.get("grid_style") not in _VALID_GRID_STYLES:
        cfg["grid_style"] = "lines"
    if cfg.get("grid_color") not in _VALID_GRID_COLORS:
        cfg["grid_color"] = "light"
    if cfg.get("north_position") not in _VALID_CORNERS:
        cfg["north_position"] = "top_right"
    if cfg.get("north_style") not in _VALID_NORTH_STYLES:
        cfg["north_style"] = "classic_compass"
    if cfg.get("north_size") not in _VALID_NORTH_SIZES:
        cfg["north_size"] = "medium"
    if cfg.get("scale_position") not in _VALID_CORNERS:
        cfg["scale_position"] = "bottom_left"
    if cfg.get("scale_style") not in _VALID_SCALE_STYLES:
        cfg["scale_style"] = "alternating_bar"
    if cfg.get("legend_position") not in _VALID_LEGEND_POS:
        cfg["legend_position"] = "right_panel"
    if cfg.get("inset_position") not in _VALID_INSET_POS:
        cfg["inset_position"] = "right_panel_bottom"

    if not isinstance(cfg.get("markers"), list):
        cfg["markers"] = []

    return cfg


# ---------------------------------------------------------------------------
# Metric Calculation Helpers
# ---------------------------------------------------------------------------
def format_metric_number(value: float | int) -> str:
    """Format an integer/metric coordinate with space thousands separators."""
    return f"{int(round(value)):,}".replace(",", " ")


def _clean_print_text(text: str | None) -> str:
    """Remove non-BMP emoji glyphs unsupported by DejaVu Sans while keeping diacritics and math symbols."""
    if not text:
        return ""
    cleaned = "".join(ch for ch in str(text) if ord(ch) <= 0xFFFF and ch != "\ufe0f")
    return " ".join(cleaned.split())


def compute_nice_grid_spacing(span_m: float, target_lines: int = 5) -> int:
    """Select a clean round metric grid interval in meters for a given map span."""
    span = max(float(span_m), 100.0)
    raw = span / max(float(target_lines), 2.0)
    for step in NICE_GRID_INTERVALS_M:
        if step >= raw * 0.85:
            return step
    return NICE_GRID_INTERVALS_M[-1]


def compute_nice_scalebar_length(width_m: float, target_fraction: float = 0.22) -> int:
    """Select a clean round metric scale-bar length (~20–25% of map width)."""
    target = max(float(width_m) * float(target_fraction), 50.0)
    best = NICE_SCALEBAR_LENGTHS_M[0]
    best_dist = abs(best - target)
    for cand in NICE_SCALEBAR_LENGTHS_M:
        if cand > width_m * 0.35:
            break
        dist = abs(cand - target)
        if dist < best_dist:
            best = cand
            best_dist = dist
    return best


def compute_nice_scale_denom(ground_width_m: float, paper_width_m: float) -> int:
    """Compute approximate printed numerical scale denominator (e.g. 25 000)."""
    if paper_width_m <= 0.0 or ground_width_m <= 0.0:
        return 10000
    raw = ground_width_m / paper_width_m
    if raw < 1000.0:
        return max(100, int(round(raw / 50.0) * 50))
    if raw < 10000.0:
        return int(round(raw / 250.0) * 250)
    if raw < 50000.0:
        return int(round(raw / 500.0) * 500)
    if raw < 200000.0:
        return int(round(raw / 1000.0) * 1000)
    return int(round(raw / 5000.0) * 5000)


def _format_scalebar_label(meters: float) -> str:
    if meters == 0:
        return "0"
    if meters >= 1000.0:
        km = meters / 1000.0
        if abs(km - round(km)) < 1e-6:
            return f"{int(round(km))} km"
        return f"{km:.1f} km"
    return f"{int(round(meters))} m"


def _crs_display_info(crs_spec: int | str | CRS, lang: str = "sl") -> tuple[str, str, str]:
    """Return ``(crs_title, x_axis_label, y_axis_label)`` for a projected CRS."""
    crs_obj = normalize_crs(crs_spec)
    epsg = crs_obj.to_epsg()
    if epsg == EPSG_D96TM:
        return ("D96/TM (EPSG:3794)", "e [m]", "n [m]")
    if epsg is not None and 32601 <= epsg <= 32660:
        zone = epsg - 32600
        return (f"UTM {zone}N (EPSG:{epsg})", "E [m]", "N [m]")
    if epsg is not None and 32701 <= epsg <= 32760:
        zone = epsg - 32700
        return (f"UTM {zone}S (EPSG:{epsg})", "E [m]", "N [m]")
    label = f"EPSG:{epsg}" if epsg else crs_obj.name
    return (label, "X [m]", "Y [m]")


def _extract_extent_and_orientation(
    obj: xr.Dataset | xr.DataArray,
) -> tuple[float, float, float, float, bool]:
    """Return exact pixel-edge ``(min_e, max_e, min_n, max_n, y_is_ascending)``."""
    x_vals = np.asarray(obj.coords["x"].values, dtype=np.float64)
    y_vals = np.asarray(obj.coords["y"].values, dtype=np.float64)
    if x_vals.size == 0 or y_vals.size == 0:
        raise ValueError("Raster has empty spatial coordinates.")

    dx = float(abs(np.median(np.diff(x_vals)))) if x_vals.size > 1 else 10.0
    dy = float(abs(np.median(np.diff(y_vals)))) if y_vals.size > 1 else 10.0
    min_e = float(np.min(x_vals)) - 0.5 * dx
    max_e = float(np.max(x_vals)) + 0.5 * dx
    min_n = float(np.min(y_vals)) - 0.5 * dy
    max_n = float(np.max(y_vals)) + 0.5 * dy
    y_ascending = bool(y_vals.size > 1 and y_vals[0] < y_vals[-1])
    return min_e, max_e, min_n, max_n, y_ascending


def _stretch_channel_01(
    arr: np.ndarray,
    *,
    use_percentile_stretch: bool = True,
    fixed_range: tuple[float, float] = (0.0, 0.35),
    gamma: float = 1.0,
) -> np.ndarray:
    """Normalize a 2D float channel to ``[0, 1]`` cleanly ignoring NaNs."""
    data = np.asarray(arr, dtype=np.float32)
    valid = data[np.isfinite(data)]
    if valid.size == 0:
        return np.zeros_like(data, dtype=np.float32)

    if use_percentile_stretch:
        lo = float(np.percentile(valid, 2.0))
        hi = float(np.percentile(valid, 98.0))
        if hi <= lo + 1e-6:
            lo = float(np.min(valid))
            hi = float(np.max(valid))
    else:
        lo, hi = float(fixed_range[0]), float(fixed_range[1])

    if hi <= lo + 1e-6:
        hi = lo + 1.0

    norm = np.clip((np.nan_to_num(data, nan=lo) - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    g = float(max(gamma, 0.05))
    if abs(g - 1.0) > 1e-3:
        norm = np.power(norm, 1.0 / g)
    return norm


def _build_rgb_rgba_array(
    raster: xr.Dataset | xr.DataArray,
    bands: Sequence[str] | None,
    *,
    use_percentile_stretch: bool = True,
    gamma: float = 1.0,
    fixed_ranges: Sequence[tuple[float, float]] | None = None,
    y_ascending: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Build a north-up RGBA uint8 array (H, W, 4) for 3-band optical or 2-band SAR."""
    is_sar_fc = False
    if isinstance(raster, xr.Dataset):
        req_bands = list(bands) if bands else list(raster.data_vars)[:3]
        if len(req_bands) == 2 and set(req_bands) == {"VV", "VH"}:
            is_sar_fc = True
            vv = np.asarray(raster["VV"].values, dtype=np.float32)
            vh = np.asarray(raster["VH"].values, dtype=np.float32)
            ch_arrays = [vv, vh, vv - vh]
            legend_bands = ["VV", "VH", "VV-VH"]
            if fixed_ranges is None:
                fixed_ranges = [(-22.0, -2.0), (-28.0, -8.0), (2.0, 14.0)]
        elif len(req_bands) >= 3:
            ch_arrays = [np.asarray(raster[b].values, dtype=np.float32) for b in req_bands[:3]]
            legend_bands = list(req_bands[:3])
        else:
            raise ValueError(f"RGB rendering requires 3 bands (or SAR VV+VH), got {req_bands!r}.")
    elif isinstance(raster, xr.DataArray) and raster.ndim == 3:
        arr3 = np.asarray(raster.values, dtype=np.float32)
        if arr3.shape[0] != 3 and arr3.shape[-1] == 3:
            ch_arrays = [arr3[..., 0], arr3[..., 1], arr3[..., 2]]
        else:
            ch_arrays = [arr3[0], arr3[1], arr3[2]]
        legend_bands = list(bands[:3]) if (bands and len(bands) >= 3) else ["R", "G", "B"]
    else:
        raise TypeError("RGB mode requires an xarray.Dataset or 3D xarray.DataArray.")

    valid = np.isfinite(ch_arrays[0]) & np.isfinite(ch_arrays[1]) & np.isfinite(ch_arrays[2])
    if not is_sar_fc:
        valid &= ~((ch_arrays[0] <= 0.0) & (ch_arrays[1] <= 0.0) & (ch_arrays[2] <= 0.0))

    h, w = ch_arrays[0].shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for idx in range(3):
        f_rng = (
            fixed_ranges[idx]
            if (fixed_ranges is not None and idx < len(fixed_ranges))
            else (0.0, 0.35)
        )
        ch_valid = np.where(valid, ch_arrays[idx], np.nan)
        ch01 = _stretch_channel_01(
            ch_valid,
            use_percentile_stretch=use_percentile_stretch,
            fixed_range=f_rng,
            gamma=gamma,
        )
        rgba[..., idx] = np.where(valid, np.clip(np.round(ch01 * 255.0), 0, 255), 238).astype(np.uint8)
    rgba[..., 3] = np.where(valid, 255, 0).astype(np.uint8)

    if y_ascending:
        rgba = np.flipud(rgba)
    return rgba, legend_bands


def _project_aoi_to_crs(
    dst_crs_spec: int | str | CRS,
    aoi_polygon_geojson: dict[str, Any] | None = None,
    aoi_bbox_4326: Sequence[float] | None = None,
) -> Any | None:
    """Reproject an EPSG:4326 GeoJSON polygon or bbox into the raster's metric CRS."""
    geom_4326 = None
    if aoi_polygon_geojson is not None:
        try:
            geom_4326 = shape(aoi_polygon_geojson)
        except Exception:
            geom_4326 = None
    elif aoi_bbox_4326 is not None and len(aoi_bbox_4326) == 4:
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in aoi_bbox_4326)
        rect = box(min_lon, min_lat, max_lon, max_lat)
        max_seg = max((max_lon - min_lon) / 16.0, (max_lat - min_lat) / 16.0, 0.0005)
        geom_4326 = rect.segmentize(max_segment_length=max_seg)

    if geom_4326 is None or geom_4326.is_empty:
        return None

    dst_crs = normalize_crs(dst_crs_spec)
    transformer = Transformer.from_crs(CRS.from_user_input(CRS_WGS84), dst_crs, always_xy=True)
    return shapely_transform(transformer.transform, geom_4326)


def _extent_to_wgs84_bbox(
    extent: tuple[float, float, float, float],
    src_crs_spec: int | str | CRS,
) -> tuple[float, float, float, float]:
    """Convert metric extent ``(min_e, max_e, min_n, max_n)`` to WGS84 ``(min_lon, min_lat, max_lon, max_lat)``."""
    min_e, max_e, min_n, max_n = extent
    src_crs = normalize_crs(src_crs_spec)
    tf = Transformer.from_crs(src_crs, CRS.from_user_input(CRS_WGS84), always_xy=True)
    xs = [min_e, max_e, max_e, min_e]
    ys = [min_n, min_n, max_n, max_n]
    lons, lats = tf.transform(xs, ys)
    return (float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats)))


# ---------------------------------------------------------------------------
# Cartographic Drawing Helpers (AOI, Grid, Markers, North, Scale, Inset, Legend)
# ---------------------------------------------------------------------------
def _draw_aoi_outline(ax: plt.Axes, geom_metric: Any, outline_color: str = COLOR_TEAL) -> None:
    """Plot a high-contrast cartographic AOI boundary (contrasting halo + dashed line)."""
    if geom_metric is None or geom_metric.is_empty:
        return

    halo = "#0F172A" if str(outline_color).upper() in ("#FFFFFF", "#FFF", "WHITE") else "#FFFFFF"
    geoms = list(geom_metric.geoms) if hasattr(geom_metric, "geoms") else [geom_metric]
    for poly in geoms:
        if hasattr(poly, "exterior"):
            xs, ys = poly.exterior.xy
            ax.plot(xs, ys, color=halo, linewidth=2.8, alpha=0.88, zorder=7)
            ax.plot(xs, ys, color=outline_color, linewidth=1.65, linestyle="--", zorder=8)
            for interior in poly.interiors:
                ixs, iys = interior.xy
                ax.plot(ixs, iys, color=halo, linewidth=2.2, alpha=0.85, zorder=7)
                ax.plot(ixs, iys, color=outline_color, linewidth=1.25, linestyle="--", zorder=8)


def _draw_custom_markers(
    ax: plt.Axes,
    markers: Sequence[dict[str, Any]],
    crs_spec: int | str | CRS,
    theme_sty: dict[str, Any],
) -> None:
    """Render optional point markers (GNSS stations, epicenters, profile endpoints) with halo labels."""
    if not markers:
        return
    tf_wgs = None
    for m in markers:
        if not isinstance(m, dict):
            continue
        e_val = m.get("e", m.get("x"))
        n_val = m.get("n", m.get("y"))
        if (e_val is None or n_val is None) and ("lat" in m and "lon" in m):
            if tf_wgs is None:
                tf_wgs = Transformer.from_crs(
                    CRS.from_user_input(CRS_WGS84), normalize_crs(crs_spec), always_xy=True
                )
            e_val, n_val = tf_wgs.transform(float(m["lon"]), float(m["lat"]))
        if e_val is None or n_val is None:
            continue
        ev, nv = float(e_val), float(n_val)
        m_col = str(m.get("color") or "#DC2626")
        name = _clean_print_text(str(m.get("name") or ""))
        ax.scatter(
            [ev],
            [nv],
            s=58,
            c=m_col,
            edgecolors="#FFFFFF",
            linewidths=1.4,
            marker="D",
            zorder=14,
        )
        if name:
            ax.annotate(
                name,
                xy=(ev, nv),
                xytext=(7, 6),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                color=theme_sty["text_primary"],
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor=theme_sty["overlay_bg"],
                    edgecolor=m_col,
                    linewidth=0.85,
                    alpha=0.92,
                ),
                zorder=15,
            )


def _draw_scale_bar(
    ax: plt.Axes,
    extent: tuple[float, float, float, float],
    scalebar_m: int,
    scale_denom: int,
    *,
    position: str = "bottom_left",
    style: str = "alternating_bar",
    show_numeric_scale: bool = True,
    theme_sty: dict[str, Any] | None = None,
    corner_offsets: dict[str, float] | None = None,
) -> None:
    """Draw a geodetic scale bar + optional numerical scale in any of the 4 map corners."""
    sty = theme_sty or THEME_STYLES["classic_light"]
    min_e, max_e, min_n, max_n = extent
    width_m = max_e - min_e
    height_m = max_n - min_n

    bar_frac_w = min(max(float(scalebar_m) / max(width_m, 1.0), 0.08), 0.38)
    pad_x_f = 0.022
    pad_y_bot_f = 0.036
    bar_h_f = 0.017 if style == "alternating_bar" else 0.010
    pad_y_top_f = 0.046 if show_numeric_scale else 0.022

    box_w_f = bar_frac_w + 2.0 * pad_x_f
    box_h_f = pad_y_bot_f + bar_h_f + pad_y_top_f
    margin_x_f = 0.024
    margin_y_f = 0.026
    y_stack = float((corner_offsets or {}).get(position, 0.0))

    if position.endswith("left"):
        bx_f = margin_x_f
    else:
        bx_f = 1.0 - margin_x_f - box_w_f

    if position.startswith("bottom"):
        by_f = margin_y_f + y_stack
    else:
        by_f = 1.0 - margin_y_f - box_h_f - y_stack

    if corner_offsets is not None:
        corner_offsets[position] = y_stack + box_h_f + 0.018

    # Convert box & bar to data coordinates so bar length is EXACTLY ``scalebar_m``!
    box_x = min_e + bx_f * width_m
    box_y = min_n + by_f * height_m
    box_w = box_w_f * width_m
    box_h = box_h_f * height_m

    x0 = box_x + pad_x_f * width_m
    y0 = box_y + pad_y_bot_f * height_m
    bar_h = bar_h_f * height_m

    bg = mpatches.FancyBboxPatch(
        (box_x, box_y),
        box_w,
        box_h,
        boxstyle=f"round,pad=0,rounding_size={min(width_m, height_m) * 0.008}",
        facecolor=sty["overlay_bg"],
        edgecolor=sty["overlay_edge"],
        linewidth=0.75,
        alpha=sty["overlay_alpha"],
        zorder=10,
    )
    ax.add_patch(bg)

    fg_col = sty["text_primary"]
    alt_col = sty["overlay_bg"]

    if style == "simple_line":
        # Clean horizontal line with end + midpoint vertical ticks
        y_line = y0 + 0.35 * bar_h
        tick_h = height_m * 0.012
        ax.plot([x0, x0 + scalebar_m], [y_line, y_line], color=fg_col, linewidth=1.8, zorder=11)
        for frac in (0.0, 0.5, 1.0):
            tx = x0 + frac * scalebar_m
            ax.plot([tx, tx], [y_line, y_line + tick_h], color=fg_col, linewidth=1.4, zorder=11)
    else:
        # 4 classic alternating geodetic segments
        n_seg = 4
        seg_w = float(scalebar_m) / float(n_seg)
        for i in range(n_seg):
            seg_rect = mpatches.Rectangle(
                (x0 + i * seg_w, y0),
                seg_w,
                bar_h,
                facecolor=fg_col if (i % 2 == 0) else alt_col,
                edgecolor=fg_col,
                linewidth=0.75,
                zorder=11,
            )
            ax.add_patch(seg_rect)

    # Tick labels (0, half, full)
    label_y = y0 - height_m * 0.007
    for frac, lbl_txt in (
        (0.0, "0"),
        (0.5, _format_scalebar_label(0.5 * scalebar_m)),
        (1.0, _format_scalebar_label(scalebar_m)),
    ):
        ax.text(
            x0 + frac * scalebar_m,
            label_y,
            lbl_txt,
            fontsize=7.1,
            fontweight="bold",
            color=fg_col,
            ha="center",
            va="top",
            zorder=12,
        )

    if show_numeric_scale:
        ax.text(
            x0 + 0.5 * scalebar_m,
            y0 + bar_h + height_m * 0.011,
            f"M ≈ 1 : {format_metric_number(scale_denom)}",
            fontsize=7.7,
            fontweight="bold",
            color=fg_col,
            ha="center",
            va="bottom",
            zorder=12,
        )


def _draw_north_arrow(
    ax: plt.Axes,
    lang: str = "sl",
    *,
    position: str = "top_right",
    style: str = "classic_compass",
    size: str = "medium",
    theme_sty: dict[str, Any] | None = None,
    corner_offsets: dict[str, float] | None = None,
) -> None:
    """Draw a crisp cartographic North arrow in any corner (3 styles × 3 sizes)."""
    sty = theme_sty or THEME_STYLES["classic_light"]
    trans = ax.transAxes
    fig = ax.figure
    bbox = ax.get_window_extent(renderer=fig.canvas.get_renderer())
    ax_aspect = max(bbox.width / max(bbox.height, 1.0), 0.35)

    size_h = {"small": 0.098, "medium": 0.132, "large": 0.168}.get(size, 0.132)
    box_h = size_h
    width_ratio = 0.96 if style == "geodetic_star" else 0.78
    box_w = box_h / ax_aspect * width_ratio

    margin_y = 0.025
    margin_x = margin_y / ax_aspect
    y_stack = float((corner_offsets or {}).get(position, 0.0))

    bx = margin_x if position.endswith("left") else (1.0 - margin_x - box_w)
    by = (margin_y + y_stack) if position.startswith("bottom") else (1.0 - margin_y - box_h - y_stack)

    if corner_offsets is not None:
        corner_offsets[position] = y_stack + box_h + 0.018

    frame = mpatches.FancyBboxPatch(
        (bx, by),
        box_w,
        box_h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        transform=trans,
        facecolor=sty["overlay_bg"],
        edgecolor=sty["overlay_edge"],
        linewidth=0.75,
        alpha=sty["overlay_alpha"],
        zorder=10,
    )
    ax.add_patch(frame)

    fg_col = sty["text_primary"]
    bg_col = sty["overlay_bg"]
    north_letter = "S" if lang == "sl" else "N"
    cx = bx + 0.5 * box_w
    font_sz = {"small": 8.0, "medium": 9.4, "large": 10.8}.get(size, 9.4)

    if style == "minimal_arrow":
        tip_y = by + box_h * 0.72
        base_y = by + box_h * 0.15
        wing_dx = box_w * 0.22
        wing_y = by + box_h * 0.50
        ax.plot([cx, cx], [base_y, tip_y], transform=trans, color=fg_col, linewidth=1.7, zorder=11)
        ax.plot(
            [cx - wing_dx, cx, cx + wing_dx],
            [wing_y, tip_y, wing_y],
            transform=trans,
            color=fg_col,
            linewidth=1.7,
            zorder=11,
        )
        ax.text(
            cx,
            by + box_h * 0.87,
            north_letter,
            transform=trans,
            fontsize=font_sz,
            fontweight="bold",
            color=fg_col,
            ha="center",
            va="center",
            zorder=12,
        )
    elif style == "geodetic_star":
        cy = by + box_h * 0.45
        r_y = box_h * 0.30
        r_x = box_w * 0.30
        in_y = r_y * 0.26
        in_x = r_x * 0.26
        # 4-point compass star (8 triangles, alternating dark/light)
        facets = [
            ([(cx, cy), (cx, cy + r_y), (cx - in_x, cy + in_y)], fg_col),
            ([(cx, cy), (cx, cy + r_y), (cx + in_x, cy + in_y)], bg_col),
            ([(cx, cy), (cx + r_x, cy), (cx + in_x, cy + in_y)], fg_col),
            ([(cx, cy), (cx + r_x, cy), (cx + in_x, cy - in_y)], bg_col),
            ([(cx, cy), (cx, cy - r_y), (cx + in_x, cy - in_y)], fg_col),
            ([(cx, cy), (cx, cy - r_y), (cx - in_x, cy - in_y)], bg_col),
            ([(cx, cy), (cx - r_x, cy), (cx - in_x, cy - in_y)], fg_col),
            ([(cx, cy), (cx - r_x, cy), (cx - in_x, cy + in_y)], bg_col),
        ]
        for pts, fcol in facets:
            ax.add_patch(
                mpatches.Polygon(
                    pts,
                    closed=True,
                    transform=trans,
                    facecolor=fcol,
                    edgecolor=fg_col,
                    linewidth=0.55,
                    zorder=11,
                )
            )
        ax.text(
            cx,
            by + box_h * 0.88,
            north_letter,
            transform=trans,
            fontsize=font_sz,
            fontweight="bold",
            color=sty["accent"],
            ha="center",
            va="center",
            zorder=12,
        )
        e_lbl = "V" if lang == "sl" else "E"
        w_lbl = "Z" if lang == "sl" else "W"
        s_lbl = "J" if lang == "sl" else "S"
        small_fs = max(5.6, font_sz - 3.2)
        ax.text(cx + r_x + box_w * 0.11, cy, e_lbl, transform=trans, fontsize=small_fs, color=fg_col, ha="center", va="center", zorder=12)
        ax.text(cx - r_x - box_w * 0.11, cy, w_lbl, transform=trans, fontsize=small_fs, color=fg_col, ha="center", va="center", zorder=12)
        ax.text(cx, by + box_h * 0.08, s_lbl, transform=trans, fontsize=small_fs, color=fg_col, ha="center", va="center", zorder=12)
    else:
        # classic_compass
        tip_y = by + box_h * 0.71
        base_y = by + box_h * 0.14
        notch_y = by + box_h * 0.27
        wing_dx = box_w * 0.27
        left_poly = mpatches.Polygon(
            [(cx, tip_y), (cx - wing_dx, base_y), (cx, notch_y)],
            closed=True,
            transform=trans,
            facecolor=fg_col,
            edgecolor=fg_col,
            linewidth=0.75,
            zorder=11,
        )
        right_poly = mpatches.Polygon(
            [(cx, tip_y), (cx + wing_dx, base_y), (cx, notch_y)],
            closed=True,
            transform=trans,
            facecolor=bg_col,
            edgecolor=fg_col,
            linewidth=0.75,
            zorder=11,
        )
        ax.add_patch(left_poly)
        ax.add_patch(right_poly)
        ax.text(
            cx,
            by + box_h * 0.86,
            north_letter,
            transform=trans,
            fontsize=font_sz,
            fontweight="bold",
            color=fg_col,
            ha="center",
            va="center",
            zorder=12,
        )


def _draw_inset_locator_map(
    fig: plt.Figure,
    rect_fig: list[float],
    wgs84_bbox: tuple[float, float, float, float],
    theme_sty: dict[str, Any],
    lang: str = "sl",
) -> None:
    """Draw a crisp zero-dependency vector overview locator map (Slovenia outline or global ±3° grid)."""
    min_lon, min_lat, max_lon, max_lat = wgs84_bbox
    c_lon = 0.5 * (min_lon + max_lon)
    c_lat = 0.5 * (min_lat + max_lat)
    in_slo = is_in_slovenia(c_lat, c_lon)

    ix, iy, iw, ih = rect_fig
    # Outer container card
    card = mpatches.FancyBboxPatch(
        (ix, iy),
        iw,
        ih,
        boxstyle="round,pad=0.0,rounding_size=0.005",
        transform=fig.transFigure,
        facecolor=theme_sty["overlay_bg"],
        edgecolor=theme_sty["overlay_edge"],
        linewidth=0.85,
        alpha=0.95,
        zorder=12,
    )
    fig.patches.append(card)

    title_txt = (
        ("Pregledna karta (SLO)" if lang == "sl" else "Locator Map (Slovenia)")
        if in_slo
        else ("Pregledna lokacija" if lang == "sl" else "Overview Locator")
    )
    fig.text(
        ix + 0.008,
        iy + ih - 0.008,
        title_txt,
        fontsize=6.9,
        fontweight="bold",
        color=theme_sty["accent"],
        ha="left",
        va="top",
        zorder=14,
    )

    pad_l = 0.008
    pad_r = 0.008
    pad_b = 0.010 if in_slo else 0.022
    pad_t = 0.024
    in_ax = fig.add_axes(
        [ix + pad_l, iy + pad_b, max(iw - pad_l - pad_r, 0.02), max(ih - pad_b - pad_t, 0.02)]
    )
    in_ax.set_zorder(13)
    in_ax.set_facecolor(theme_sty["inset_bg"])

    if in_slo:
        sl_lons = [p[0] for p in SLOVENIA_OUTLINE_WGS84]
        sl_lats = [p[1] for p in SLOVENIA_OUTLINE_WGS84]
        in_ax.fill(
            sl_lons,
            sl_lats,
            facecolor=theme_sty["inset_land"],
            edgecolor=theme_sty["inset_land_edge"],
            linewidth=0.95,
            zorder=2,
        )
        # Subtle reference cities
        for cname, clon, clat in SLOVENIA_REF_CITIES:
            in_ax.scatter([clon], [clat], s=8, c=theme_sty["text_muted"], zorder=3)
            in_ax.text(
                clon + 0.06,
                clat - 0.02,
                cname,
                fontsize=5.4,
                color=theme_sty["text_muted"],
                ha="left",
                va="center",
                zorder=4,
            )
        # AOI marker + box
        bw = max(max_lon - min_lon, 0.10)
        bh = max(max_lat - min_lat, 0.07)
        in_ax.add_patch(
            mpatches.Rectangle(
                (c_lon - 0.5 * bw, c_lat - 0.5 * bh),
                bw,
                bh,
                facecolor=(0.86, 0.15, 0.15, 0.25),
                edgecolor="#DC2626",
                linewidth=1.3,
                zorder=6,
            )
        )
        in_ax.scatter([c_lon], [c_lat], s=26, c="#DC2626", edgecolors="#FFFFFF", linewidths=0.7, zorder=7)
        in_ax.set_xlim(13.22, 16.78)
        in_ax.set_ylim(45.30, 47.02)
        in_ax.set_aspect(1.0 / math.cos(math.radians(46.15)), adjustable="box")
        in_ax.set_xticks([])
        in_ax.set_yticks([])
    else:
        span = 3.0
        in_ax.set_xlim(c_lon - span, c_lon + span)
        in_ax.set_ylim(c_lat - span * 0.72, c_lat + span * 0.72)
        in_ax.grid(True, color=theme_sty["divider"], linestyle=":", linewidth=0.55, zorder=1)
        bw = max(max_lon - min_lon, 0.28)
        bh = max(max_lat - min_lat, 0.22)
        in_ax.add_patch(
            mpatches.Rectangle(
                (c_lon - 0.5 * bw, c_lat - 0.5 * bh),
                bw,
                bh,
                facecolor=(0.86, 0.15, 0.15, 0.25),
                edgecolor="#DC2626",
                linewidth=1.3,
                zorder=5,
            )
        )
        in_ax.scatter([c_lon], [c_lat], s=24, c="#DC2626", edgecolors="#FFFFFF", linewidths=0.7, zorder=6)
        in_ax.set_xticks([round(c_lon - 2.0, 1), round(c_lon, 1), round(c_lon + 2.0, 1)])
        in_ax.set_yticks([round(c_lat - 1.5, 1), round(c_lat + 1.5, 1)])
        in_ax.tick_params(labelsize=5.2, colors=theme_sty["text_muted"], length=2.0, pad=1.5)
        fig.text(
            ix + iw - 0.008,
            iy + 0.005,
            f"φ={c_lat:.2f}°, λ={c_lon:.2f}°",
            fontsize=5.6,
            color=theme_sty["text_muted"],
            ha="right",
            va="bottom",
            zorder=14,
        )

    for sp in in_ax.spines.values():
        sp.set_edgecolor(theme_sty["divider"])
        sp.set_linewidth(0.6)


def _draw_legend_block(
    fig: plt.Figure,
    rect_fig: list[float],
    *,
    is_rgb: bool,
    legend_bands: list[str],
    discrete_items: Sequence[tuple[int, str, str]] | None,
    mappable: Any,
    vmin: float,
    vmax: float,
    legend_title: str,
    legend_units: str,
    aoi_drawn: bool,
    aoi_outline_color: str,
    aoi_legend_label: str,
    stats_summary: Sequence[tuple[str, str]] | None,
    show_metadata: bool,
    horizontal: bool,
    compact_inside: bool,
    theme_sty: dict[str, Any],
    lang: str,
) -> None:
    """Render the legend (vertical side panel, horizontal bottom panel, or compact inside-map card)."""
    lx, ly, lw, lh = rect_fig
    leg_frame = mpatches.FancyBboxPatch(
        (lx, ly),
        lw,
        lh,
        boxstyle="round,pad=0.0,rounding_size=0.005",
        transform=fig.transFigure,
        facecolor=theme_sty["overlay_bg"] if compact_inside else theme_sty["panel_bg"],
        edgecolor=theme_sty["overlay_edge"] if compact_inside else theme_sty["divider"],
        linewidth=0.85,
        alpha=theme_sty["overlay_alpha"] if compact_inside else 1.0,
        zorder=12 if compact_inside else 2,
    )
    fig.patches.append(leg_frame)
    z_base = 13 if compact_inside else 4

    t_pri = theme_sty["text_primary"]
    t_mut = theme_sty["text_muted"]
    accent = theme_sty["accent"]
    div_col = theme_sty["divider"]

    leg_heading = "LEGENDA" if lang == "sl" else "LEGEND"
    head_fs = 7.4 if compact_inside else 8.5
    body_fs = 6.8 if compact_inside else 7.7
    fig.text(
        lx + 0.010,
        ly + lh - (0.010 if compact_inside else 0.016),
        leg_heading,
        fontsize=head_fs,
        fontweight="bold",
        color=accent,
        ha="left",
        va="top",
        zorder=z_base,
    )
    div_y = ly + lh - (0.028 if compact_inside else 0.036)
    fig.lines.append(
        plt.Line2D(
            [lx + 0.008, lx + lw - 0.008],
            [div_y, div_y],
            transform=fig.transFigure,
            color=div_col,
            linewidth=0.65,
            zorder=z_base,
        )
    )

    if is_rgb:
        subtitle_lbl = legend_title or (
            "Kombinacija pasov" if lang == "sl" else "Band Combination"
        )
        fig.text(
            lx + 0.010,
            div_y - 0.008,
            subtitle_lbl,
            fontsize=body_fs + 0.3,
            fontweight="bold",
            color=t_pri,
            ha="left",
            va="top",
            zorder=z_base,
        )
        ch_colors = ("#DC2626", "#16A34A", "#2563EB")
        ch_prefixes = ("R", "G", "B")
        if not horizontal:
            step_y = 0.028 if compact_inside else 0.035
            cur_y = div_y - (0.034 if compact_inside else 0.044)
            for idx, b_code in enumerate(legend_bands[:3]):
                b_desc = BAND_WAVELENGTH_LABELS.get(b_code, b_code)
                if compact_inside:
                    b_desc = b_code
                fig.patches.append(
                    mpatches.Rectangle(
                        (lx + 0.011, cur_y - 0.009),
                        0.013,
                        0.015,
                        transform=fig.transFigure,
                        facecolor=ch_colors[idx],
                        edgecolor=theme_sty["border"],
                        linewidth=0.5,
                        zorder=z_base,
                    )
                )
                fig.text(
                    lx + 0.029,
                    cur_y - 0.001,
                    f"{ch_prefixes[idx]}: {b_desc}",
                    fontsize=body_fs,
                    color=t_pri,
                    ha="left",
                    va="center",
                    zorder=z_base,
                )
                cur_y -= step_y
            if aoi_drawn and cur_y > ly + 0.018:
                cur_y -= 0.006
                fig.lines.append(
                    plt.Line2D(
                        [lx + 0.011, lx + 0.028],
                        [cur_y, cur_y],
                        transform=fig.transFigure,
                        color=aoi_outline_color,
                        linestyle="--",
                        linewidth=1.5,
                        zorder=z_base,
                    )
                )
                fig.text(
                    lx + 0.033,
                    cur_y,
                    aoi_legend_label,
                    fontsize=body_fs,
                    color=t_pri,
                    ha="left",
                    va="center",
                    zorder=z_base,
                )
                cur_y -= step_y
            if show_metadata and stats_summary and not compact_inside and cur_y > ly + 0.025:
                fig.lines.append(
                    plt.Line2D(
                        [lx + 0.008, lx + lw - 0.008],
                        [cur_y + 0.012, cur_y + 0.012],
                        transform=fig.transFigure,
                        color=div_col,
                        linewidth=0.6,
                        zorder=z_base,
                    )
                )
                for k_lbl, v_lbl in stats_summary[:5]:
                    if cur_y < ly + 0.012:
                        break
                    fig.text(lx + 0.011, cur_y, f"{k_lbl}:", fontsize=7.2, color=t_mut, ha="left", va="center", zorder=z_base)
                    fig.text(lx + lw - 0.010, cur_y, v_lbl, fontsize=7.3, fontweight="bold", color=t_pri, ha="right", va="center", zorder=z_base)
                    cur_y -= 0.026
        else:
            step_x = (lw - 0.028) / 3.0
            row_y = ly + lh * 0.36
            for idx, b_code in enumerate(legend_bands[:3]):
                bx_i = lx + 0.014 + idx * step_x
                b_desc = BAND_WAVELENGTH_LABELS.get(b_code, b_code)
                fig.patches.append(
                    mpatches.Rectangle(
                        (bx_i, row_y - 0.008),
                        0.016,
                        0.015,
                        transform=fig.transFigure,
                        facecolor=ch_colors[idx],
                        edgecolor=theme_sty["border"],
                        linewidth=0.5,
                        zorder=z_base,
                    )
                )
                fig.text(
                    bx_i + 0.022,
                    row_y,
                    f"{ch_prefixes[idx]}: {b_desc}",
                    fontsize=7.4,
                    color=t_pri,
                    ha="left",
                    va="center",
                    zorder=z_base,
                )
            if aoi_drawn:
                fig.lines.append(
                    plt.Line2D(
                        [lx + 0.014, lx + 0.038],
                        [ly + lh * 0.14, ly + lh * 0.14],
                        transform=fig.transFigure,
                        color=aoi_outline_color,
                        linestyle="--",
                        linewidth=1.5,
                        zorder=z_base,
                    )
                )
                fig.text(
                    lx + 0.045,
                    ly + lh * 0.14,
                    aoi_legend_label,
                    fontsize=7.3,
                    color=t_pri,
                    ha="left",
                    va="center",
                    zorder=z_base,
                )

    elif discrete_items:
        title_str = legend_title or ("Razredi" if lang == "sl" else "Classes")
        fig.text(
            lx + 0.010,
            div_y - 0.008,
            title_str,
            fontsize=body_fs + 0.3,
            fontweight="bold",
            color=t_pri,
            ha="left",
            va="top",
            zorder=z_base,
        )
        if not horizontal:
            step_y = 0.026 if compact_inside else 0.033
            cur_y = div_y - (0.034 if compact_inside else 0.044)
            for _val, cls_lbl, hex_col in discrete_items:
                if cur_y < ly + 0.014:
                    break
                fig.patches.append(
                    mpatches.Rectangle(
                        (lx + 0.011, cur_y - 0.009),
                        0.014,
                        0.015,
                        transform=fig.transFigure,
                        facecolor=hex_col,
                        edgecolor=theme_sty["border"],
                        linewidth=0.5,
                        zorder=z_base,
                    )
                )
                fig.text(
                    lx + 0.030,
                    cur_y - 0.001,
                    cls_lbl,
                    fontsize=body_fs,
                    color=t_pri,
                    ha="left",
                    va="center",
                    zorder=z_base,
                )
                cur_y -= step_y
            if aoi_drawn and cur_y > ly + 0.018:
                fig.lines.append(
                    plt.Line2D(
                        [lx + 0.011, lx + 0.028],
                        [cur_y, cur_y],
                        transform=fig.transFigure,
                        color=aoi_outline_color,
                        linestyle="--",
                        linewidth=1.5,
                        zorder=z_base,
                    )
                )
                fig.text(lx + 0.033, cur_y, aoi_legend_label, fontsize=body_fs, color=t_pri, ha="left", va="center", zorder=z_base)
                cur_y -= step_y
            if show_metadata and stats_summary and not compact_inside and cur_y > ly + 0.025:
                fig.lines.append(
                    plt.Line2D(
                        [lx + 0.008, lx + lw - 0.008],
                        [cur_y + 0.012, cur_y + 0.012],
                        transform=fig.transFigure,
                        color=div_col,
                        linewidth=0.6,
                        zorder=z_base,
                    )
                )
                for k_lbl, v_lbl in stats_summary[:5]:
                    if cur_y < ly + 0.012:
                        break
                    fig.text(lx + 0.011, cur_y, f"{k_lbl}:", fontsize=7.2, color=t_mut, ha="left", va="center", zorder=z_base)
                    fig.text(lx + lw - 0.010, cur_y, v_lbl, fontsize=7.3, fontweight="bold", color=t_pri, ha="right", va="center", zorder=z_base)
                    cur_y -= 0.026
        else:
            n_cls = max(len(discrete_items), 1)
            step_x = (lw - 0.028) / float(min(n_cls, 4))
            row_y = ly + lh * 0.36
            for idx, (_val, cls_lbl, hex_col) in enumerate(discrete_items[:4]):
                bx_i = lx + 0.014 + idx * step_x
                fig.patches.append(
                    mpatches.Rectangle(
                        (bx_i, row_y - 0.008),
                        0.016,
                        0.015,
                        transform=fig.transFigure,
                        facecolor=hex_col,
                        edgecolor=theme_sty["border"],
                        linewidth=0.5,
                        zorder=z_base,
                    )
                )
                fig.text(bx_i + 0.022, row_y, cls_lbl, fontsize=7.4, color=t_pri, ha="left", va="center", zorder=z_base)

    elif mappable is not None:
        unit_suffix = f" [{legend_units}]" if legend_units else ""
        cbar_title = f"{legend_title}{unit_suffix}" if legend_title else (
            "Vrednost" if lang == "sl" else "Value"
        )
        fig.text(
            lx + 0.010,
            div_y - 0.008,
            cbar_title,
            fontsize=body_fs + 0.3,
            fontweight="bold",
            color=t_pri,
            ha="left",
            va="top",
            zorder=z_base,
        )
        ticks = np.linspace(float(vmin), float(vmax), 5)
        tick_fmt = "{:.1f}" if abs(vmax - vmin) >= 5.0 else "{:.2f}"

        if horizontal or compact_inside:
            cax_y = ly + lh * (0.28 if horizontal else 0.25)
            cax_h = lh * (0.22 if horizontal else 0.20)
            cax = fig.add_axes([lx + 0.018, cax_y, max(lw - 0.036, 0.04), max(cax_h, 0.012)])
            cax.set_zorder(z_base + 1)
            cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
            cb.set_ticks(ticks if horizontal else [ticks[0], ticks[2], ticks[-1]])
            cb.set_ticklabels([tick_fmt.format(tv) for tv in (ticks if horizontal else [ticks[0], ticks[2], ticks[-1]])])
            cb.ax.tick_params(labelsize=6.6 if compact_inside else 7.3, colors=t_pri, length=2.5)
            cb.outline.set_edgecolor(theme_sty["border"])
            cb.outline.set_linewidth(0.6)
        else:
            cbar_h = min(lh * 0.42, 0.29)
            cbar_y = div_y - 0.040 - cbar_h
            cax = fig.add_axes([lx + 0.020, cbar_y, 0.022, cbar_h])
            cax.set_zorder(z_base + 1)
            cb = fig.colorbar(mappable, cax=cax, orientation="vertical")
            cb.set_ticks(ticks)
            cb.set_ticklabels([tick_fmt.format(tv) for tv in ticks])
            cb.ax.tick_params(labelsize=7.4, colors=t_pri, length=3.0)
            cb.outline.set_edgecolor(theme_sty["border"])
            cb.outline.set_linewidth(0.65)

            cur_y = cbar_y - 0.032
            if aoi_drawn and cur_y > ly + 0.020:
                fig.lines.append(
                    plt.Line2D(
                        [lx + 0.011, lx + 0.028],
                        [cur_y, cur_y],
                        transform=fig.transFigure,
                        color=aoi_outline_color,
                        linestyle="--",
                        linewidth=1.5,
                        zorder=z_base,
                    )
                )
                fig.text(lx + 0.033, cur_y, aoi_legend_label, fontsize=7.5, color=t_pri, ha="left", va="center", zorder=z_base)
                cur_y -= 0.030
            if show_metadata and stats_summary and cur_y > ly + 0.025:
                fig.lines.append(
                    plt.Line2D(
                        [lx + 0.008, lx + lw - 0.008],
                        [cur_y + 0.012, cur_y + 0.012],
                        transform=fig.transFigure,
                        color=div_col,
                        linewidth=0.6,
                        zorder=z_base,
                    )
                )
                for k_lbl, v_lbl in stats_summary[:5]:
                    if cur_y < ly + 0.012:
                        break
                    fig.text(lx + 0.011, cur_y, f"{k_lbl}:", fontsize=7.2, color=t_mut, ha="left", va="center", zorder=z_base)
                    fig.text(lx + lw - 0.010, cur_y, v_lbl, fontsize=7.3, fontweight="bold", color=t_pri, ha="right", va="center", zorder=z_base)
                    cur_y -= 0.025


# ---------------------------------------------------------------------------
# Main QGIS-Style Geodetic Print Layout Renderer
# ---------------------------------------------------------------------------
def render_geodetic_map(
    raster: xr.Dataset | xr.DataArray | dict[str, Any],
    crs: int | str | CRS = CRS_D96TM,
    *,
    layout_config: dict[str, Any] | None = None,
    is_rgb: bool = True,
    bands: Sequence[str] | None = None,
    use_percentile_stretch: bool = True,
    gamma: float = 1.0,
    fixed_ranges: Sequence[tuple[float, float]] | None = None,
    cmap_name: str = "RdYlGn",
    vmin: float = -0.2,
    vmax: float = 0.9,
    discrete_items: Sequence[tuple[int, str, str]] | None = None,
    legend_title: str = "",
    legend_units: str = "",
    stats_summary: Sequence[tuple[str, str]] | None = None,
    title: str = "Satelitska karta območja",
    subtitle: str = "",
    author: str = "Oddelek za geodezijo",
    sensor_label: str = "Sentinel-2 L2A",
    date_label: str = "",
    resolution_m: float = 10.0,
    data_source: str = "Copernicus / USGS (Planetary Computer STAC)",
    page_format: str = "a4_landscape",
    show_grid: bool = True,
    grid_spacing_m: int | None = None,
    grid_style: str = "light",
    show_scalebar: bool = True,
    show_north_arrow: bool = True,
    show_legend: bool = True,
    show_aoi_outline: bool = True,
    aoi_polygon_geojson: dict[str, Any] | None = None,
    aoi_bbox_4326: Sequence[float] | None = None,
    aoi_legend_label: str | None = None,
    lang: str = "sl",
    dpi: int | None = None,
    preview_dpi: int = 150,
    export_dpi: int = 300,
) -> dict[str, Any]:
    """Render a publication-grade geodetic map in strict metric projection (PNG + PDF).

    Accepts EITHER:
    - A ``layer_info`` dict (from Workspace 4 / AI Assistant) + optional ``layout_config`` dict, OR
    - Direct ``raster`` (``xr.Dataset | xr.DataArray``) + keyword args and/or ``layout_config`` dict
      (100% backward compatible with all legacy calls).
    """
    # Unpack layer_info dict when passed as first argument
    if isinstance(raster, dict):
        layer_info = raster
        raster = layer_info["raster"]
        crs = layer_info.get("crs", crs)
        is_rgb = bool(layer_info.get("is_rgb", is_rgb))
        bands = layer_info.get("bands", bands)
        use_percentile_stretch = bool(layer_info.get("use_percentile_stretch", use_percentile_stretch))
        gamma = float(layer_info.get("gamma", gamma))
        fixed_ranges = layer_info.get("fixed_ranges", fixed_ranges)
        cmap_name = str(layer_info.get("cmap_name", cmap_name))
        vmin = float(layer_info.get("vmin", vmin))
        vmax = float(layer_info.get("vmax", vmax))
        discrete_items = layer_info.get("discrete_items", discrete_items)
        legend_title = str(layer_info.get("legend_title", legend_title))
        legend_units = str(layer_info.get("legend_units", legend_units))
        stats_summary = layer_info.get("stats_summary", stats_summary)
        sensor_label = str(layer_info.get("sensor_label", sensor_label))
        date_label = str(layer_info.get("date_label", date_label))
        resolution_m = float(layer_info.get("resolution_m", resolution_m))
        if aoi_polygon_geojson is None:
            aoi_polygon_geojson = layer_info.get("aoi_polygon_4326", layer_info.get("aoi_polygon_geojson"))
        if aoi_bbox_4326 is None:
            aoi_bbox_4326 = layer_info.get("aoi_bbox_4326")
        if not title or title == "Satelitska karta območja":
            title = str(layer_info.get("default_title", title))
        if not subtitle:
            subtitle = str(layer_info.get("default_subtitle", subtitle))

    # Build unified MapLayoutConfig (legacy kwargs provide base, layout_config overrides them cleanly)
    base_overrides: dict[str, Any] = {
        "paper_format": page_format,
        "dpi_preview": int(dpi) if dpi is not None else preview_dpi,
        "dpi_export": export_dpi,
        "title": title,
        "subtitle": subtitle,
        "author": author,
        "legend_title": legend_title,
        "show_grid": show_grid,
        "grid_spacing": "auto" if (grid_spacing_m is None or int(grid_spacing_m) <= 0) else int(grid_spacing_m),
        "grid_color": grid_style if grid_style in _VALID_GRID_COLORS else "light",
        "grid_style": grid_style if grid_style in _VALID_GRID_STYLES else "lines",
        "show_scale_bar": show_scalebar,
        "show_north_arrow": show_north_arrow,
        "show_legend": show_legend,
        "show_aoi_outline": show_aoi_outline,
    }
    if isinstance(layout_config, dict):
        base_overrides.update(layout_config)
    cfg = merge_layout_config(base_overrides)

    # Clean printable strings
    eff_title = _clean_print_text(cfg["title"] or title) or (
        "Satelitska karta območja" if lang == "sl" else "Satellite Map of Area of Interest"
    )
    eff_subtitle = _clean_print_text(cfg["subtitle"])
    eff_author = _clean_print_text(cfg["author"])
    eff_legend_title = _clean_print_text(cfg["legend_title"] or legend_title)
    eff_note = _clean_print_text(cfg["custom_note_text"])
    sensor_label = _clean_print_text(sensor_label)
    if discrete_items:
        discrete_items = [(int(v), _clean_print_text(lbl), str(col)) for v, lbl, col in discrete_items]

    fmt_spec = PAGE_FORMATS[cfg["paper_format"]]
    fig_w_in, fig_h_in = fmt_spec["figsize"]
    orientation = fmt_spec["orientation"]
    sty = THEME_STYLES[cfg["theme"]]

    min_e, max_e, min_n, max_n, y_ascending = _extract_extent_and_orientation(raster)
    extent = (min_e, max_e, min_n, max_n)
    width_m = max(max_e - min_e, 1.0)
    height_m = max(max_n - min_n, 1.0)

    crs_title, x_lbl, y_lbl = _crs_display_info(crs, lang=lang)
    eff_grid_m = (
        int(cfg["grid_spacing"])
        if isinstance(cfg["grid_spacing"], int) and cfg["grid_spacing"] > 0
        else compute_nice_grid_spacing(max(width_m, height_m), target_lines=5)
    )
    scalebar_m = compute_nice_scalebar_length(width_m, target_fraction=0.22)

    aoi_metric = (
        _project_aoi_to_crs(crs, aoi_polygon_geojson=aoi_polygon_geojson, aoi_bbox_4326=aoi_bbox_4326)
        if cfg["show_aoi_outline"]
        else None
    )
    aoi_lbl = aoi_legend_label or ("Meja AOI" if lang == "sl" else "AOI Boundary")

    # Prepare raster display arrays
    rgb_rgba: np.ndarray | None = None
    legend_bands: list[str] = []
    scalar_arr: np.ndarray | None = None
    discrete_rgba: np.ndarray | None = None

    if is_rgb:
        rgb_rgba, legend_bands = _build_rgb_rgba_array(
            raster,
            bands=bands,
            use_percentile_stretch=use_percentile_stretch,
            gamma=gamma,
            fixed_ranges=fixed_ranges,
            y_ascending=y_ascending,
        )
    else:
        if isinstance(raster, xr.Dataset):
            var_name = bands[0] if bands else next(iter(raster.data_vars))
            da = raster[var_name]
        else:
            da = raster
        vals = np.asarray(da.values, dtype=np.float32)
        if y_ascending:
            vals = np.flipud(vals)

        if discrete_items:
            h, w = vals.shape
            discrete_rgba = np.zeros((h, w, 4), dtype=np.uint8)
            for cls_val, _lbl, hex_col in discrete_items:
                r_f, g_f, b_f, a_f = mcolors.to_rgba(hex_col)
                mask = np.isfinite(vals) & (np.round(vals).astype(np.int32) == int(cls_val))
                discrete_rgba[mask] = (
                    int(round(r_f * 255)),
                    int(round(g_f * 255)),
                    int(round(b_f * 255)),
                    int(round(a_f * 255)),
                )
        else:
            scalar_arr = vals

    # -----------------------------------------------------------------------
    # Build Matplotlib Figure with Collision-Free QGIS-Style Layout Regions
    # -----------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": sty["border"],
            "axes.linewidth": float(cfg["map_border_width"]),
        }
    )

    fig = plt.figure(figsize=(fig_w_in, fig_h_in), facecolor=sty["paper_bg"])
    try:
        # Outer neatline border (omitted in minimal_white)
        if sty["sheet_border"]:
            fig.patches.append(
                mpatches.Rectangle(
                    (0.015, 0.015),
                    0.970,
                    0.970,
                    transform=fig.transFigure,
                    facecolor="none",
                    edgecolor=sty["border"],
                    linewidth=1.1,
                    zorder=10,
                )
            )

        # Header band (when show_title & top_left/top_center)
        title_pos = cfg["title_position"]
        has_outer_header = bool(cfg["show_title"]) and title_pos in ("top_left", "top_center")
        header_top = 0.968
        if has_outer_header:
            header_h = 0.086 if orientation == "landscape" else 0.070
            header_y = header_top - header_h
            if title_pos == "top_left":
                fig.patches.append(
                    mpatches.Rectangle(
                        (0.025, header_y + 0.008),
                        0.006,
                        header_h - 0.014,
                        transform=fig.transFigure,
                        facecolor=sty["accent"],
                        edgecolor="none",
                        zorder=2,
                    )
                )
            fig.lines.append(
                plt.Line2D(
                    [0.025, 0.975],
                    [header_y, header_y],
                    transform=fig.transFigure,
                    color=sty["divider"],
                    linewidth=0.85,
                )
            )
            title_x = 0.50 if title_pos == "top_center" else 0.039
            title_ha = "center" if title_pos == "top_center" else "left"
            fig.text(
                title_x,
                header_y + header_h * (0.64 if eff_subtitle else 0.50),
                eff_title,
                fontsize=14.5 if orientation == "landscape" else 13.2,
                fontweight="bold",
                color=sty["text_primary"],
                ha=title_ha,
                va="center",
            )
            if eff_subtitle:
                fig.text(
                    title_x,
                    header_y + header_h * 0.24,
                    eff_subtitle,
                    fontsize=9.1,
                    color=sty["text_secondary"],
                    ha=title_ha,
                    va="center",
                )
            if eff_author and title_pos == "top_left":
                author_prefix = "Avtor:" if lang == "sl" else "Author:"
                fig.text(
                    0.968,
                    header_y + header_h * 0.62,
                    f"{author_prefix} {eff_author}",
                    fontsize=8.5,
                    fontweight="bold",
                    color=sty["text_secondary"],
                    ha="right",
                    va="center",
                )
            if date_label and title_pos == "top_left":
                fig.text(
                    0.968,
                    header_y + header_h * 0.24,
                    f"{sensor_label}  ·  {date_label}",
                    fontsize=8.1,
                    color=sty["text_muted"],
                    ha="right",
                    va="center",
                )
        else:
            header_y = 0.965

        # Footer band
        has_footer = bool(cfg["show_footer"])
        footer_y = 0.022
        footer_h = (0.066 if orientation == "landscape" else 0.058) if has_footer else 0.0
        footer_top = footer_y + footer_h
        if has_footer:
            fig.patches.append(
                mpatches.Rectangle(
                    (0.025, footer_y),
                    0.950,
                    footer_h,
                    transform=fig.transFigure,
                    facecolor=sty["footer_bg"],
                    edgecolor=sty["divider"],
                    linewidth=0.75,
                    zorder=1,
                )
            )

        # Side / Bottom Panels
        leg_pos = cfg["legend_position"]
        inset_pos = cfg["inset_position"]
        want_right_leg = bool(cfg["show_legend"]) and leg_pos == "right_panel"
        want_bottom_leg = bool(cfg["show_legend"]) and leg_pos == "bottom_panel"
        want_right_inset = bool(cfg["show_inset_map"]) and inset_pos == "right_panel_bottom"
        want_note_below_leg = bool(eff_note) and cfg["custom_note_position"] == "below_legend"

        has_right_panel = want_right_leg or want_right_inset
        right_panel_x = 0.768 if orientation == "landscape" else 0.742
        right_panel_w = 0.972 - right_panel_x

        leg_bot_h = (0.125 if orientation == "portrait" else 0.132) if want_bottom_leg else 0.0
        map_bot = footer_top + (leg_bot_h + 0.068 if want_bottom_leg else 0.058)
        map_top_pad = 0.044
        map_left = 0.086 if orientation == "landscape" else 0.098
        map_right = (right_panel_x - 0.040) if has_right_panel else 0.954
        map_rect = [
            map_left,
            map_bot,
            max(map_right - map_left, 0.30),
            max(header_y - map_bot - map_top_pad, 0.30),
        ]

        # Compute exact panel rectangles for legend & right-panel inset
        panel_bot = footer_top + (leg_bot_h + 0.028 if want_bottom_leg else 0.024)
        panel_top = header_y - 0.020
        panel_h = max(panel_top - panel_bot, 0.20)

        leg_panel_rect: list[float] | None = None
        inset_panel_rect: list[float] | None = None
        note_below_leg_y: float | None = None

        if want_bottom_leg:
            leg_panel_rect = [0.032, footer_top + 0.012, 0.936, leg_bot_h]

        if has_right_panel:
            note_reserve = 0.055 if (want_note_below_leg and want_right_leg) else 0.0
            if want_right_leg and want_right_inset:
                in_h = min(panel_h * 0.34, 0.255)
                inset_panel_rect = [right_panel_x, panel_bot, right_panel_w, in_h]
                leg_y0 = panel_bot + in_h + 0.018 + note_reserve
                leg_panel_rect = [right_panel_x, leg_y0, right_panel_w, max(panel_top - leg_y0, 0.18)]
                if want_note_below_leg:
                    note_below_leg_y = panel_bot + in_h + 0.014
            elif want_right_leg:
                leg_y0 = panel_bot + note_reserve
                leg_panel_rect = [right_panel_x, leg_y0, right_panel_w, max(panel_top - leg_y0, 0.18)]
                if want_note_below_leg:
                    note_below_leg_y = panel_bot + 0.008
            elif want_right_inset:
                in_h = min(panel_h * 0.42, 0.28)
                inset_panel_rect = [right_panel_x, panel_bot, right_panel_w, in_h]

        # -------------------------------------------------------------------
        # Map Axes (Strict 1:1 Metric Aspect Ratio)
        # -------------------------------------------------------------------
        ax = fig.add_axes(map_rect)
        ax.set_zorder(2)
        ax.set_facecolor(sty["nodata_bg"])

        mappable = None
        if is_rgb and rgb_rgba is not None:
            ax.imshow(
                rgb_rgba,
                extent=extent,
                origin="upper",
                interpolation="nearest",
                zorder=2,
            )
        elif discrete_rgba is not None:
            ax.imshow(
                discrete_rgba,
                extent=extent,
                origin="upper",
                interpolation="nearest",
                zorder=2,
            )
        elif scalar_arr is not None:
            cmap = matplotlib.colormaps[cmap_name].copy()
            cmap.set_bad(color=sty["nodata_bg"])
            mappable = ax.imshow(
                scalar_arr,
                extent=extent,
                origin="upper",
                cmap=cmap,
                vmin=float(vmin),
                vmax=float(vmax),
                interpolation="nearest",
                zorder=2,
            )

        ax.set_xlim(min_e, max_e)
        ax.set_ylim(min_n, max_n)
        ax.set_aspect("equal", adjustable="box")

        for sp in ax.spines.values():
            sp.set_edgecolor(sty["border"])
            sp.set_linewidth(float(cfg["map_border_width"]))

        # AOI boundary overlay
        if aoi_metric is not None:
            _draw_aoi_outline(ax, aoi_metric, outline_color=str(cfg["aoi_outline_color"]))

        # Optional custom markers
        if cfg["markers"]:
            _draw_custom_markers(ax, cfg["markers"], crs_spec=crs, theme_sty=sty)

        # Metric coordinate ticks & grid styles (lines | crosses | ticks_only)
        x_ticks = np.arange(
            math.ceil(min_e / eff_grid_m) * eff_grid_m,
            max_e + 1e-6,
            eff_grid_m,
            dtype=np.float64,
        )
        y_ticks = np.arange(
            math.ceil(min_n / eff_grid_m) * eff_grid_m,
            max_n + 1e-6,
            eff_grid_m,
            dtype=np.float64,
        )
        if x_ticks.size < 2:
            x_ticks = np.linspace(min_e, max_e, 3)
        if y_ticks.size < 2:
            y_ticks = np.linspace(min_n, max_n, 3)

        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
        metric_fmt = mticker.FuncFormatter(lambda val, _pos: format_metric_number(val))
        ax.xaxis.set_major_formatter(metric_fmt)
        ax.yaxis.set_major_formatter(metric_fmt)

        ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=4.0,
            width=0.8,
            labelsize=7.5,
            colors=sty["text_primary"],
            top=True,
            right=True,
            labeltop=True,
            labelright=False,
        )
        for lbl in ax.get_yticklabels():
            lbl.set_rotation(90)
            lbl.set_va("center")

        ax.set_xlabel(x_lbl, fontsize=8.1, fontweight="bold", color=sty["text_primary"], labelpad=4)
        ax.set_ylabel(y_lbl, fontsize=8.1, fontweight="bold", color=sty["text_primary"], labelpad=4)

        if cfg["show_grid"]:
            g_col_map = {
                "light": "#FFFFFF",
                "dark": COLOR_SLATE_900,
                "teal": "#14B8A6",
            }
            g_color = g_col_map.get(cfg["grid_color"], "#FFFFFF")
            g_alpha = float(cfg["grid_alpha"])
            g_mode = cfg["grid_style"]
            if g_mode == "lines":
                ax.grid(
                    True,
                    which="major",
                    color=g_color,
                    linestyle="-",
                    linewidth=0.65,
                    alpha=g_alpha,
                    zorder=5,
                )
            elif g_mode == "crosses":
                ax.grid(False)
                gx, gy = np.meshgrid(x_ticks, y_ticks)
                ax.plot(
                    gx.ravel(),
                    gy.ravel(),
                    marker="+",
                    linestyle="none",
                    markersize=8.5,
                    markeredgewidth=0.95,
                    color=g_color,
                    alpha=min(1.0, g_alpha + 0.22),
                    zorder=6,
                )
            else:
                # ticks_only: outer metric ticks without interior lines
                ax.grid(False)
        else:
            ax.grid(False)

        # Force draw so we get EXACT rendered map box on paper for true scale & inside overlays!
        fig.canvas.draw()
        ax_pos = ax.get_position()
        paper_width_m = float(ax_pos.width * fig_w_in) * 0.0254
        scale_denom = compute_nice_scale_denom(width_m, paper_width_m)

        # Corner collision-stacking tracker (in axes-fraction height reserved per corner)
        corner_offsets: dict[str, float] = {
            "top_left": 0.0,
            "top_right": 0.0,
            "bottom_left": 0.0,
            "bottom_right": 0.0,
        }

        # Inside-map title block (when title_position is inside_top_left / inside_top_center)
        if cfg["show_title"] and title_pos in ("inside_top_left", "inside_top_center"):
            tx = 0.024 if title_pos == "inside_top_left" else 0.50
            tha = "left" if title_pos == "inside_top_left" else "center"
            t_block = f"{eff_title}\n{eff_subtitle}" if eff_subtitle else eff_title
            ax.text(
                tx,
                0.972,
                t_block,
                transform=ax.transAxes,
                fontsize=10.5 if not eff_subtitle else 9.6,
                fontweight="bold",
                color=sty["text_primary"],
                ha=tha,
                va="top",
                bbox=dict(
                    boxstyle="round,pad=0.38",
                    facecolor=sty["overlay_bg"],
                    edgecolor=sty["accent"],
                    linewidth=1.0,
                    alpha=sty["overlay_alpha"],
                ),
                zorder=15,
            )
            if title_pos == "inside_top_left":
                corner_offsets["top_left"] += 0.135 if eff_subtitle else 0.095

        # North arrow
        if cfg["show_north_arrow"]:
            _draw_north_arrow(
                ax,
                lang=lang,
                position=cfg["north_position"],
                style=cfg["north_style"],
                size=cfg["north_size"],
                theme_sty=sty,
                corner_offsets=corner_offsets,
            )

        # Scale bar
        if cfg["show_scale_bar"]:
            _draw_scale_bar(
                ax,
                extent=extent,
                scalebar_m=scalebar_m,
                scale_denom=scale_denom,
                position=cfg["scale_position"],
                style=cfg["scale_style"],
                show_numeric_scale=bool(cfg["show_numeric_scale"]),
                theme_sty=sty,
                corner_offsets=corner_offsets,
            )

        # Legend (right_panel, bottom_panel, OR inside-map card)
        if cfg["show_legend"]:
            if leg_panel_rect is not None:
                _draw_legend_block(
                    fig,
                    leg_panel_rect,
                    is_rgb=is_rgb,
                    legend_bands=legend_bands,
                    discrete_items=discrete_items,
                    mappable=mappable,
                    vmin=float(vmin),
                    vmax=float(vmax),
                    legend_title=eff_legend_title,
                    legend_units=legend_units,
                    aoi_drawn=(aoi_metric is not None),
                    aoi_outline_color=str(cfg["aoi_outline_color"]),
                    aoi_legend_label=aoi_lbl,
                    stats_summary=stats_summary,
                    show_metadata=bool(cfg["show_metadata_in_legend"]),
                    horizontal=want_bottom_leg,
                    compact_inside=False,
                    theme_sty=sty,
                    lang=lang,
                )
            elif leg_pos in ("inside_bottom_right", "inside_top_right", "inside_bottom_left"):
                corner_k = leg_pos.replace("inside_", "")
                card_w_ax = 0.28 if (not is_rgb and not discrete_items) else 0.25
                card_h_ax = 0.18 if (not is_rgb and not discrete_items) else min(
                    0.30, 0.10 + 0.036 * max(len(discrete_items or legend_bands), 2)
                )
                y_stk = corner_offsets.get(corner_k, 0.0)
                mx, my = 0.024, 0.026
                cx_ax = mx if corner_k.endswith("left") else (1.0 - mx - card_w_ax)
                cy_ax = (my + y_stk) if corner_k.startswith("bottom") else (1.0 - my - card_h_ax - y_stk)
                corner_offsets[corner_k] = y_stk + card_h_ax + 0.018
                inside_leg_rect = [
                    ax_pos.x0 + cx_ax * ax_pos.width,
                    ax_pos.y0 + cy_ax * ax_pos.height,
                    card_w_ax * ax_pos.width,
                    card_h_ax * ax_pos.height,
                ]
                _draw_legend_block(
                    fig,
                    inside_leg_rect,
                    is_rgb=is_rgb,
                    legend_bands=legend_bands,
                    discrete_items=discrete_items,
                    mappable=mappable,
                    vmin=float(vmin),
                    vmax=float(vmax),
                    legend_title=eff_legend_title,
                    legend_units=legend_units,
                    aoi_drawn=(aoi_metric is not None),
                    aoi_outline_color=str(cfg["aoi_outline_color"]),
                    aoi_legend_label=aoi_lbl,
                    stats_summary=None,
                    show_metadata=False,
                    horizontal=False,
                    compact_inside=True,
                    theme_sty=sty,
                    lang=lang,
                )

        # Overview / Inset Locator Map
        if cfg["show_inset_map"]:
            wgs_bbox = (
                tuple(float(v) for v in aoi_bbox_4326)
                if (aoi_bbox_4326 is not None and len(aoi_bbox_4326) == 4)
                else _extent_to_wgs84_bbox(extent, crs)
            )
            if inset_panel_rect is not None:
                _draw_inset_locator_map(fig, inset_panel_rect, wgs_bbox, theme_sty=sty, lang=lang)
            elif inset_pos in _VALID_CORNERS:
                in_w_ax = 0.26
                in_h_ax = 0.24
                y_stk = corner_offsets.get(inset_pos, 0.0)
                mx, my = 0.024, 0.026
                ix_ax = mx if inset_pos.endswith("left") else (1.0 - mx - in_w_ax)
                iy_ax = (my + y_stk) if inset_pos.startswith("bottom") else (1.0 - my - in_h_ax - y_stk)
                corner_offsets[inset_pos] = y_stk + in_h_ax + 0.018
                in_rect_fig = [
                    ax_pos.x0 + ix_ax * ax_pos.width,
                    ax_pos.y0 + iy_ax * ax_pos.height,
                    in_w_ax * ax_pos.width,
                    in_h_ax * ax_pos.height,
                ]
                _draw_inset_locator_map(fig, in_rect_fig, wgs_bbox, theme_sty=sty, lang=lang)

        # Custom Note / Thesis Caption
        note_pos = cfg["custom_note_position"]
        if eff_note and note_pos != "none":
            if note_pos == "below_legend" and note_below_leg_y is not None:
                fig.text(
                    right_panel_x + 0.004,
                    note_below_leg_y + 0.022,
                    eff_note,
                    fontsize=7.0,
                    style="italic",
                    color=sty["text_secondary"],
                    ha="left",
                    va="center",
                    wrap=True,
                    zorder=12,
                )
            elif note_pos in ("bottom_left", "bottom_right"):
                y_stk = corner_offsets.get(note_pos, 0.0)
                nx_ax = 0.024 if note_pos == "bottom_left" else 0.976
                nha = "left" if note_pos == "bottom_left" else "right"
                ax.text(
                    nx_ax,
                    0.026 + y_stk,
                    eff_note,
                    transform=ax.transAxes,
                    fontsize=7.2,
                    style="italic",
                    color=sty["text_primary"],
                    ha=nha,
                    va="bottom",
                    bbox=dict(
                        boxstyle="round,pad=0.28",
                        facecolor=sty["overlay_bg"],
                        edgecolor=sty["divider"],
                        linewidth=0.65,
                        alpha=sty["overlay_alpha"],
                    ),
                    zorder=14,
                )

        # -------------------------------------------------------------------
        # Geodetic Technical Metadata Footer
        # -------------------------------------------------------------------
        if has_footer:
            today_str = date.today().isoformat()
            if lang == "sl":
                row1_left = f"Koordinatni sistem: {crs_title}  |  Merilo: M ≈ 1 : {format_metric_number(scale_denom)}"
                row1_right = f"Prostorska ločljivost: {resolution_m:.0f} m  |  Mreža: {format_metric_number(eff_grid_m)} m"
                row2_left = f"Senzor in datum: {sensor_label}" + (f" ({date_label})" if date_label else "")
                row2_right = f"Vir podatkov: {data_source}  |  Izdelano: {today_str}"
            else:
                row1_left = f"Coordinate System: {crs_title}  |  Scale: M ≈ 1 : {format_metric_number(scale_denom)}"
                row1_right = f"Spatial Resolution: {resolution_m:.0f} m  |  Grid: {format_metric_number(eff_grid_m)} m"
                row2_left = f"Sensor & Date: {sensor_label}" + (f" ({date_label})" if date_label else "")
                row2_right = f"Data Source: {data_source}  |  Created: {today_str}"

            fig.text(0.036, footer_y + footer_h * 0.68, row1_left, fontsize=7.5, fontweight="bold", color=sty["text_primary"], ha="left", va="center")
            fig.text(0.964, footer_y + footer_h * 0.68, row1_right, fontsize=7.4, color=sty["text_secondary"], ha="right", va="center")
            fig.text(0.036, footer_y + footer_h * 0.28, row2_left, fontsize=7.2, color=sty["text_secondary"], ha="left", va="center")
            fig.text(0.964, footer_y + footer_h * 0.28, row2_right, fontsize=7.0, color=sty["text_muted"], ha="right", va="center")

        # -------------------------------------------------------------------
        # Export Buffers (Preview PNG, 300 DPI Print PNG, 300 DPI Vector PDF)
        # -------------------------------------------------------------------
        buf_prev = io.BytesIO()
        fig.savefig(buf_prev, format="png", dpi=int(cfg["dpi_preview"]), facecolor=sty["paper_bg"])
        png_preview_bytes = buf_prev.getvalue()
        buf_prev.close()

        buf_hi = io.BytesIO()
        fig.savefig(buf_hi, format="png", dpi=int(cfg["dpi_export"]), facecolor=sty["paper_bg"])
        png_hires_bytes = buf_hi.getvalue()
        buf_hi.close()

        buf_pdf = io.BytesIO()
        fig.savefig(
            buf_pdf,
            format="pdf",
            dpi=int(cfg["dpi_export"]),
            facecolor=sty["paper_bg"],
            metadata={
                "Title": eff_title,
                "Author": eff_author,
                "Subject": f"{sensor_label} | {crs_title}",
                "Creator": "Daljinsko zaznavanje — QGIS-Style Geodetic Composer",
            },
        )
        pdf_bytes = buf_pdf.getvalue()
        buf_pdf.close()

        return {
            "png_preview_bytes": png_preview_bytes,
            "png_hires_bytes": png_hires_bytes,
            "pdf_bytes": pdf_bytes,
            "scale_denom": int(scale_denom),
            "grid_spacing_m": int(eff_grid_m),
            "scalebar_length_m": int(scalebar_m),
            "extent_m": extent,
            "layout_config": cfg,
        }
    finally:
        plt.close(fig)
        gc.collect()


# ---------------------------------------------------------------------------
# Multi-Page Academic PDF Elaborat Composer (UTF-8 DejaVu Sans, Embedded Maps)
# ---------------------------------------------------------------------------
def _pdf_add_header_footer(
    fig: plt.Figure,
    *,
    title: str,
    subtitle: str,
    page_num: int,
    total_pages: int | None = None,
) -> None:
    """Draw a clean architectural teal header bar and subtle footer on an A4 portrait page."""
    # Top teal accent bar
    header_ax = fig.add_axes([0.0, 0.925, 1.0, 0.075])
    header_ax.set_xlim(0, 1)
    header_ax.set_ylim(0, 1)
    header_ax.axis("off")
    header_ax.add_patch(mpatches.Rectangle((0, 0), 1, 1, facecolor="#0F766E", edgecolor="none"))
    header_ax.text(
        0.045, 0.62, title, color="#FFFFFF", fontsize=12.5, fontweight="bold",
        va="center", ha="left", family="DejaVu Sans",
    )
    header_ax.text(
        0.045, 0.24, subtitle, color="#CCFBF1", fontsize=8.0,
        va="center", ha="left", family="DejaVu Sans",
    )
    # Footer
    page_txt = f"Stran {page_num}" + (f" / {total_pages}" if total_pages else "")
    fig.text(
        0.045, 0.018, "GeoNaselje 3D · Državni koordinatni sistem D96/TM (EPSG:3794)",
        fontsize=7.2, color="#64748B", family="DejaVu Sans",
    )
    fig.text(
        0.955, 0.018, page_txt, fontsize=7.2, color="#64748B",
        ha="right", family="DejaVu Sans",
    )


def get_elaborat_municipality_slug(spatial_bundle: dict[str, Any] | None) -> str:
    """Return a clean ASCII filename slug for the active municipality (e.g. 'bled', 'sempeter_vrtojba')."""
    mg = (spatial_bundle or {}).get("master_grid") or {}
    raw = mg.get("municipality_key") or mg.get("municipality_label") or "slovenija"
    s = str(raw).strip()
    # Drop trailing parenthetical annotations like "(46.3680° N, 14.1130° E)" or "(celotna občina)"
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    # Normalize Slovenian diacritics
    trans = str.maketrans(
        {"č": "c", "Č": "c", "š": "s", "Š": "s", "ž": "z", "Ž": "z", "đ": "d", "Đ": "d", "ć": "c", "Ć": "c"}
    )
    s = s.translate(trans).lower()
    for prefix in ("mestna obcina ", "celotna obcina ", "obcina "):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    slug = "".join(ch if ch.isalnum() else "_" for ch in s)
    while "__" in slug:
        slug = slug.replace("__", "_")
    slug = slug.strip("_")
    return slug or "slovenija"


def get_elaborat_pdf_filename(spatial_bundle: dict[str, Any] | None) -> str:
    """Return dynamic municipality-specific PDF elaborat filename (e.g. 'geonaselje_3d_elaborat_bled.pdf')."""
    return f"geonaselje_3d_elaborat_{get_elaborat_municipality_slug(spatial_bundle)}.pdf"


def _pdf_draw_styled_table(
    ax: plt.Axes,
    col_labels: list[str],
    rows: list[list[str]],
    *,
    col_widths: list[float] | None = None,
    font_size: float = 7.4,
    title: str = "",
) -> None:
    """Render a crisp publication-grade table inside a Matplotlib Axes with wrapped cell text."""
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color="#0F172A", pad=4, family="DejaVu Sans")
    if not rows:
        ax.text(0.0, 0.7, "Ni razpoložljivih podatkov.", fontsize=8.0, color="#64748B", family="DejaVu Sans")
        return
    widths = col_widths or [1.0 / max(1, len(col_labels))] * len(col_labels)
    wrapped_rows: list[list[str]] = []
    max_lines = 1
    for row in rows:
        wrow: list[str] = []
        for idx, cell_val in enumerate(row):
            w_frac = widths[idx] if idx < len(widths) else 0.2
            chars_per_line = max(12, int(round(w_frac * 110.0)))
            wrapped = textwrap.fill(str(cell_val if cell_val is not None else "—"), width=chars_per_line)
            max_lines = max(max_lines, wrapped.count("\n") + 1)
            wrow.append(wrapped)
        wrapped_rows.append(wrow)
    tbl = ax.table(
        cellText=wrapped_rows,
        colLabels=col_labels,
        colWidths=widths,
        loc="upper center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1.0, min(2.2, 1.25 + 0.35 * (max_lines - 1)))
    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.55)
        txt = cell.get_text()
        txt.set_family("DejaVu Sans")
        if r_idx == 0:
            cell.set_facecolor("#0F766E")
            txt.set_color("#FFFFFF")
            txt.set_fontweight("bold")
        else:
            cell.set_facecolor("#F8FAFC" if r_idx % 2 == 0 else "#FFFFFF")
            txt.set_color("#0F172A")


def _pdf_clip_str(val: Any, max_len: int = 44) -> str:
    s = str(val if val is not None else "—").replace("\n", " ").strip()
    return (s[: max_len - 1] + "…") if len(s) > max_len else s


def _pdf_downsample_2d(arr: np.ndarray, max_dim: int = 360) -> np.ndarray:
    if arr.ndim != 2:
        return arr
    h, w = arr.shape
    step = max(1, int(math.ceil(max(h, w) / float(max_dim))))
    return arr[::step, ::step]


def _register_rl_dejavu_fonts() -> tuple[str, str]:
    """Register DejaVuSans and DejaVuSans-Bold in ReportLab for full Slovenian diacritics support."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    registered = set(pdfmetrics.getRegisteredFontNames())
    if "DejaVuSans" in registered and "DejaVuSans-Bold" in registered:
        return "DejaVuSans", "DejaVuSans-Bold"

    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    search_dirs = [
        mpl_ttf,
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/TTF"),
    ]
    reg_path: Path | None = None
    bold_path: Path | None = None
    for d in search_dirs:
        if reg_path is None and (d / "DejaVuSans.ttf").is_file():
            reg_path = d / "DejaVuSans.ttf"
        if bold_path is None and (d / "DejaVuSans-Bold.ttf").is_file():
            bold_path = d / "DejaVuSans-Bold.ttf"

    if reg_path is not None:
        if "DejaVuSans" not in registered:
            pdfmetrics.registerFont(TTFont("DejaVuSans", str(reg_path)))
        bold_name = "DejaVuSans"
        if bold_path is not None:
            if "DejaVuSans-Bold" not in registered:
                pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold_path)))
            bold_name = "DejaVuSans-Bold"
        pdfmetrics.registerFontFamily(
            "DejaVuSans",
            normal="DejaVuSans",
            bold=bold_name,
            italic="DejaVuSans",
            boldItalic=bold_name,
        )
        return "DejaVuSans", bold_name

    return "Helvetica", "Helvetica-Bold"


def _fig_to_rl_image(fig: plt.Figure, width_pt: float, dpi: int = 180) -> Any:
    """Render a Matplotlib figure to an in-memory PNG and wrap it in a ReportLab Image flowable."""
    from reportlab.platypus import Image as RLImage

    w_in, h_in = fig.get_size_inches()
    aspect = (h_in / w_in) if w_in > 0 else 0.55
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    img_buf.seek(0)
    return RLImage(img_buf, width=width_pt, height=width_pt * aspect)


def _rl_styled_table(
    col_labels: list[str],
    rows: list[list[Any]],
    *,
    col_fracs: list[float],
    available_width: float,
    font_name: str,
    font_bold: str,
    font_size: float = 8.0,
) -> Any:
    """Create a ReportLab Platypus Table with Paragraph-wrapped cells and proportional widths summing to available_width."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, Table, TableStyle

    total_f = float(sum(col_fracs)) or 1.0
    col_widths = [available_width * (float(f) / total_f) for f in col_fracs]

    hdr_style = ParagraphStyle(
        "GnTblHdr",
        fontName=font_bold,
        fontSize=font_size,
        leading=font_size + 2.2,
        textColor=colors.white,
        wordWrap="CJK",
    )
    cell_style = ParagraphStyle(
        "GnTblCell",
        fontName=font_name,
        fontSize=font_size,
        leading=font_size + 2.2,
        textColor=colors.HexColor("#0F172A"),
        wordWrap="CJK",
    )

    def _p(val: Any, st_obj: ParagraphStyle) -> Paragraph:
        txt = html.escape(str(val if val is not None and str(val).strip() else "—")).replace("\n", "<br/>")
        return Paragraph(txt, st_obj)

    data: list[list[Any]] = [[_p(lbl, hdr_style) for lbl in col_labels]]
    n_cols = len(col_labels)
    for row in rows:
        norm_row = list(row)[:n_cols]
        while len(norm_row) < n_cols:
            norm_row.append("—")
        data.append([_p(v, cell_style) for v in norm_row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for r_idx in range(1, len(data)):
        bg = colors.HexColor("#F8FAFC") if r_idx % 2 == 0 else colors.white
        style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _pdf_format_osm_distance_labels(spatial_bundle: dict[str, Any], stats: dict[str, Any]) -> tuple[str, str]:
    """Return honest road and service distance labels, never showing fake '0 m' when OSM is unavailable."""
    osm_ok = spatial_bundle.get("osm_available", spatial_bundle.get("osm_ok", True))
    roads_cnt = stats.get("osm_roads", stats.get("roads_count", None))
    svc_cnt = stats.get("osm_services", stats.get("services_count", None))

    roads_val = stats.get("dist_roads_mean_m")
    if roads_val is None:
        roads_val = stats.get("dist_roads_median_m")
    svc_val = stats.get("dist_services_mean_m")
    if svc_val is None:
        svc_val = stats.get("dist_services_median_m")

    roads_ok = (
        osm_ok is not False
        and (roads_cnt is None or int(roads_cnt) > 0)
        and roads_val is not None
        and np.isfinite(float(roads_val))
    )
    svc_ok = (
        osm_ok is not False
        and (svc_cnt is None or int(svc_cnt) > 0)
        and svc_val is not None
        and np.isfinite(float(svc_val))
    )
    roads_lbl = f"Ceste: {float(roads_val):.0f} m" if roads_ok else "Ceste: Ni podatka (OSM nedosegljiv)"
    svc_lbl = f"Storitve: {float(svc_val):.0f} m" if svc_ok else "Storitve: Ni podatka (OSM nedosegljiv)"
    return roads_lbl, svc_lbl


def _build_table7_rows(
    topology_report: dict[str, Any] | None,
    cityjson_validation: dict[str, Any] | None,
    lod_level: str,
) -> list[list[str]]:
    """Build strictly 1-to-1 [label, result] rows for Table 7 (Topology 5 rules + CityJSON v2.0)."""
    tc_rows: list[list[str]] = []
    if isinstance(topology_report, dict) and topology_report:
        valid_c = int(topology_report.get("valid_count", 0))
        total_b = int(topology_report.get("total_buildings", 0))
        pass_pct = float(topology_report.get("pass_rate_pct", 0.0))
        tc_rows.append(
            [
                "Topološka kontrola (skupno, 5 pravil)",
                f"{valid_c} / {total_b} stavb ({pass_pct:.1f} %)",
            ]
        )
        rule_summary = topology_report.get("rule_summary") or {}
        if isinstance(rule_summary, dict):
            for rkey, rinfo in rule_summary.items():
                if not isinstance(rinfo, dict):
                    continue
                lbl = str(rinfo.get("label_sl") or rkey).strip()
                if rinfo.get("passed"):
                    st_t = "Skladno"
                else:
                    st_t = f"Napake: {int(rinfo.get('fail_count', 0))}"
                tc_rows.append([lbl, st_t])
    if isinstance(cityjson_validation, dict) and cityjson_validation:
        cj_st = "Veljaven CityJSON v2.0" if cityjson_validation.get("is_valid") else "Opozorila pri validaciji"
        tc_rows.append(
            [
                "CityJSON v2.0 (EPSG:3794)",
                (
                    f"{cj_st} · {int(cityjson_validation.get('n_buildings', 0))} stavb · "
                    f"{int(cityjson_validation.get('n_vertices', 0))} oglišč · "
                    f"{int(cityjson_validation.get('n_semantic_surfaces', 0))} ploskev "
                    f"(LoD {cityjson_validation.get('lod', lod_level)})"
                ),
            ]
        )
    if not tc_rows:
        tc_rows.append(["Topologija / CityJSON", "Ni bilo pognano v tej seji."])
    return [[str(r[0]).strip(), str(r[1]).strip()] for r in tc_rows]


def _render_pdf_terrain_cross_section_fig(
    concept: dict[str, Any] | None,
    spatial_bundle: dict[str, Any],
) -> plt.Figure | None:
    """Render a compact 2D geodetic terrain cross-section (original DEM, Cut/Fill, buildings) for PDF embedding."""
    if not isinstance(concept, dict):
        return None
    rasters = spatial_bundle.get("rasters") or {}
    dem_da = rasters.get("elevation_m")
    if dem_da is None:
        return None
    mg = spatial_bundle.get("master_grid") or {}
    elev = np.asarray(dem_da.values, dtype=np.float32)
    if elev.ndim != 2 or not np.any(np.isfinite(elev)):
        return None

    from scipy.interpolate import RegularGridInterpolator
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    xs_g = np.asarray(mg["x_coords"], dtype=np.float64)
    ys_g = np.asarray(mg["y_coords"], dtype=np.float64)
    fallback_z = float(np.nanmedian(elev))
    elev_filled = np.where(np.isfinite(elev), elev, fallback_z).astype(np.float64)

    # RegularGridInterpolator requires strictly increasing coordinates
    if ys_g.size >= 2 and ys_g[0] > ys_g[-1]:
        ys_asc = ys_g[::-1]
        elev_asc = elev_filled[::-1, :]
    else:
        ys_asc = ys_g
        elev_asc = elev_filled
    if xs_g.size < 2 or ys_asc.size < 2:
        return None

    interp = RegularGridInterpolator((ys_asc, xs_g), elev_asc, bounds_error=False, fill_value=fallback_z)

    def _sample(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        pts = np.column_stack([y_arr, x_arr])
        return np.asarray(interp(pts), dtype=np.float64)

    bldgs = concept.get("proposed_buildings") or []
    site_poly = concept.get("site_poly_d96")
    if site_poly is not None:
        cx, cy = float(site_poly.centroid.x), float(site_poly.centroid.y)
        minx, miny, maxx, maxy = site_poly.bounds
        span = max(60.0, math.hypot(maxx - minx, maxy - miny) * 0.65)
    elif bldgs and bldgs[0].get("poly_d96") is not None:
        u_b = unary_union([b["poly_d96"] for b in bldgs if b.get("poly_d96") is not None])
        cx, cy = float(u_b.centroid.x), float(u_b.centroid.y)
        minx, miny, maxx, maxy = u_b.bounds
        span = max(60.0, math.hypot(maxx - minx, maxy - miny) * 0.75)
    else:
        cx, cy = float(mg.get("center_e", np.mean(xs_g))), float(mg.get("center_n", np.mean(ys_g)))
        span = 90.0

    h_d = max(15.0, float(mg.get("resolution_m", 20.0)))
    gx = float(_sample(np.array([cx + h_d]), np.array([cy]))[0] - _sample(np.array([cx - h_d]), np.array([cy]))[0]) / (2.0 * h_d)
    gy = float(_sample(np.array([cx]), np.array([cy + h_d]))[0] - _sample(np.array([cx]), np.array([cy - h_d]))[0]) / (2.0 * h_d)
    gmag = math.hypot(gx, gy)
    ux, uy = (gx / gmag, gy / gmag) if gmag > 1e-4 else (1.0, 0.0)

    nx, ny = -uy, ux
    best_off = 0.0
    best_hits = -1
    if bldgs:
        for off in np.linspace(-min(35.0, span * 0.35), min(35.0, span * 0.35), 11):
            ocx, ocy = cx + nx * float(off), cy + ny * float(off)
            cand_line = LineString([(ocx - ux * span, ocy - uy * span), (ocx + ux * span, ocy + uy * span)])
            hits = sum(1 for b in bldgs if b.get("poly_d96") is not None and cand_line.intersects(b["poly_d96"]))
            if hits > best_hits:
                best_hits = hits
                best_off = float(off)

    tcx, tcy = cx + nx * best_off, cy + ny * best_off
    p0 = (tcx - ux * span, tcy - uy * span)
    p1 = (tcx + ux * span, tcy + uy * span)
    transect_len = 2.0 * span
    transect_line = LineString([p0, p1])

    s_vals = np.linspace(0.0, transect_len, 160, dtype=np.float64)
    px = p0[0] + ux * s_vals
    py = p0[1] + uy * s_vals
    z_terr = _sample(px, py)
    z_pad = z_terr.copy()

    bldg_spans: list[tuple[float, float, float, float]] = []
    for b in bldgs:
        poly = b.get("poly_d96")
        if poly is None or not transect_line.intersects(poly):
            continue
        inter = transect_line.intersection(poly)
        segs = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
        pad_z = float(b.get("pad_z_m", b.get("base_z_m", fallback_z)))
        h_m = float(b.get("height_m", 8.0))
        for seg in segs:
            if seg.is_empty or seg.length < 1.0:
                continue
            coords = list(seg.coords)
            s_a = (coords[0][0] - p0[0]) * ux + (coords[0][1] - p0[1]) * uy
            s_b = (coords[-1][0] - p0[0]) * ux + (coords[-1][1] - p0[1]) * uy
            s_lo, s_hi = (s_a, s_b) if s_a <= s_b else (s_b, s_a)
            bldg_spans.append((s_lo, s_hi, pad_z, h_m))
            mask = (s_vals >= s_lo) & (s_vals <= s_hi)
            z_pad[mask] = pad_z

    fig, ax = plt.subplots(figsize=(7.0, 2.35), facecolor="#FFFFFF")
    ax.plot(s_vals, z_terr, color="#475569", linewidth=1.6, label="Obstoječi teren (DMR)")
    ax.fill_between(s_vals, z_pad, z_terr, where=(z_terr > z_pad + 0.05), color="#DC2626", alpha=0.35, interpolate=True, label="Izkop")
    ax.fill_between(s_vals, z_terr, z_pad, where=(z_pad > z_terr + 0.05), color="#2563EB", alpha=0.35, interpolate=True, label="Nasip")
    for idx_b, (s_lo, s_hi, pad_z, h_m) in enumerate(bldg_spans):
        rect = mpatches.Rectangle(
            (s_lo, pad_z),
            max(1.0, s_hi - s_lo),
            h_m,
            facecolor="#CBD5E1",
            edgecolor="#0F172A",
            linewidth=0.9,
            zorder=4,
            label="Predlagane stavbe" if idx_b == 0 else None,
        )
        ax.add_patch(rect)
    z_min = float(np.min(np.minimum(z_terr, z_pad))) - 2.0
    z_max = max(float(np.max(z_terr)) + 4.0, max((pz + hm + 3.0 for _, _, pz, hm in bldg_spans), default=float(np.max(z_terr)) + 4.0))
    ax.set_ylim(z_min, z_max)
    ax.set_xlim(0.0, transect_len)
    ax.set_xlabel("Razdalja vzdolž prereza [m]", fontsize=7.5)
    ax.set_ylabel("Višina [m n.m.]", fontsize=7.5)
    ck = str(concept.get("key", "A")).upper()
    ax.set_title(f"2D geodetski prerez terena — Izkop / Nasip + stavbe (Zasnova {ck})", fontsize=8.5, fontweight="bold", color="#0F172A", loc="left")
    ax.tick_params(labelsize=7.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.6, ncol=2, framealpha=0.9)
    fig.tight_layout()
    return fig


def _build_pdf_conclusion_lines(
    spatial_bundle: dict[str, Any],
    *,
    mcda_result: dict[str, Any] | None = None,
    model_3d_eval: dict[str, Any] | None = None,
    permissibility_result: dict[str, Any] | None = None,
    compliance_audit: dict[str, Any] | None = None,
    app_mode: str = "compliant",
) -> list[str]:
    """Assemble concise Slovenian conclusion bullets covering winning concept, trade-offs, and missing official datasets."""
    lines: list[str] = []
    # 1. Winning concept & trade-offs
    if isinstance(model_3d_eval, dict) and model_3d_eval.get("evaluations"):
        rec_k = str(model_3d_eval.get("recommended_key") or next(iter(model_3d_eval["evaluations"].keys())))
        ev = model_3d_eval["evaluations"].get(rec_k) or {}
        name_sl = str(ev.get("name_sl") or f"Zasnova {rec_k}")
        lines.append(
            f"Priporočena zasnova: {name_sl} (skupna 3D ocena {float(ev.get('composite_score', 0)):.1f}/100, "
            f"{int(ev.get('n_units', 0))} stanovanj, FZ {float(ev.get('fz', 0)):.2f}, FI {float(ev.get('fi', 0)):.2f}, "
            f"FZP {float(ev.get('fzp_pct', 0)):.0f} %, osončenost {float(ev.get('daily_sun_hours', 0)):.1f} h/dan)."
        )
        lines.append(
            f"Ključni kompromisi: izkop {float(ev.get('cut_m3', 0)):.0f} m³ / nasip {float(ev.get('fill_m3', 0)):.0f} m³; "
            "izbira uravnoteži gostoto pozidave, delež zelenih površin (FZP), osončenost in obseg zemeljskih del."
        )
    elif isinstance(mcda_result, dict):
        cands = mcda_result.get("candidate_sites") or []
        if cands:
            top1 = cands[0]
            lines.append(
                f"Najbolje ocenjeno kandidatno območje MCDA je lokacija #{top1.get('rank', 1)} "
                f"({float(top1.get('area_ha', 0)):.2f} ha, ocena {float(top1.get('mean_score', 0)):.1f}/100)."
            )
        else:
            frag = mcda_result.get("fragmentation_diagnostic_sl")
            lines.append(
                frag
                or "V izbranem načinu in omejitvah nobeno strnjeno območje ni doseglo pogojev za kandidatno lokacijo."
            )
    else:
        lines.append("Elaborat povzema razpoložljive prostorske dejavnike in analize v D96/TM (EPSG:3794).")

    if app_mode == "evaluate_opn":
        lines.append("Opomba k načinu delovanja: analiza je bila izvedena v Načinu 2 (raziskovalni scenarij brez zakonske maske OPN).")

    # 2. Missing official datasets
    missing: list[str] = []
    if not (bool(spatial_bundle.get("flood_is_official")) or "uradni" in str(spatial_bundle.get("flood_provenance") or "").lower()):
        missing.append("DRSV (uradne karte poplavne nevarnosti)")
    if not (bool(spatial_bundle.get("landslide_is_official")) or "uradni" in str(spatial_bundle.get("landslide_provenance") or "").lower()):
        missing.append("GeoZS (uradna karta plazljivosti)")
    missing.append("GJI (zbirni kataster gospodarske javne infrastrukture)")
    has_off_opn = bool(
        spatial_bundle.get("opn_is_official")
        or spatial_bundle.get("opn_source_mode") == "official"
        or (isinstance(permissibility_result, dict) and permissibility_result.get("has_official_opn"))
    )
    if not has_off_opn:
        missing.append("uradni grafični OPN")
    missing.append("verificirani tekstualni PIP za posamezno EUP")
    stats = spatial_bundle.get("stats") or {}
    if spatial_bundle.get("osm_available") is False or spatial_bundle.get("osm_ok") is False or stats.get("osm_roads", stats.get("roads_count", 1)) == 0:
        missing.append("OSM cestno in storitveno omrežje (nedosegljivo v času analize)")

    lines.append("Manjkajoči oz. neverificirani uradni sloji za dokončno pravno presojo: " + "; ".join(missing) + ".")
    return lines


def build_parcel_pdf_report_payload(parcel_comparison_result: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic, cross-output-consistent tables and recommendation data for the PDF elaborat."""
    from parcelna_analiza import INFORMATIVE_DISCLAIMER_SL, fmt_eur

    ordered_3d = parcel_comparison_result.get("parcels_ordered_3d") or []
    summary_rows: list[list[str]] = []
    cost_rows: list[list[str]] = []
    rank_rows: list[list[str]] = []

    for r in ordered_3d:
        p3 = r["placement_3d"]
        c3_b = r["cost_3d"]["base"]
        slope_s = f"{r['mean_slope_deg']:.1f}°" if r["mean_slope_deg"] is not None else "Neznano"
        sun_s = (
            f"{p3['actual_solar_hours']:.1f} h/dan"
            if (p3["fits"] and p3.get("actual_solar_hours") is not None)
            else "Neznano"
        )
        ew_s = f"{p3['cut_m3']:.0f}/{p3['fill_m3']:.0f} m³ ({p3['total_earthworks_m3']:.0f})" if p3["fits"] else "Ni mogoče"
        rk2_s = f"#{r['rank_2d']}" if r["rank_2d"] is not None else "Izklj."
        rk3_s = f"#{r['rank_3d']}" if r["rank_3d"] is not None else "Ni mogoče umestiti"
        sc3_s = f"{r['score_3d']:.1f}" if r["eligible_3d"] else "—"

        summary_rows.append(
            [
                str(r["name"]),
                f"{r['total_area_m2']:.0f} / {r['usable_area_m2']:.0f} m²",
                slope_s,
                sun_s,
                str(r["permissibility_label_sl"]),
                str(p3["fit_status_sl"]),
                ew_s,
                f"{r['score_2d']:.1f} → {sc3_s}",
                rk3_s,
            ]
        )
        rank_rows.append(
            [
                str(r["name"]),
                f"{rk2_s} ({r['score_2d']:.1f})",
                f"{rk3_s} ({sc3_s})",
                str(r["rank_change_sl"]),
                str(r["change_reason_sl"]),
            ]
        )
        for sc_key in ("optimistic", "base", "pessimistic"):
            sc = r["cost_3d"][sc_key]
            m2_s = (
                f"{sc['cost_per_usable_m2_eur']:,.0f} €/m²".replace(",", ".")
                if sc["cost_per_usable_m2_eur"] is not None
                else "Neznano"
            )
            cost_rows.append(
                [
                    str(r["name"]),
                    str(sc["label_sl"]),
                    fmt_eur(sc["purchase_price_eur"]),
                    fmt_eur(sc["earthworks_cut_fill_eur"]),
                    fmt_eur(sc["retaining_wall_eur"]),
                    fmt_eur(sc["driveway_eur"]),
                    fmt_eur(sc["utilities_eur"]),
                    fmt_eur(sc["prep_cost_eur"]),
                    fmt_eur(sc["total_cost_eur"]),
                    m2_s,
                ]
            )

    return {
        "summary_rows": summary_rows,
        "cost_rows": cost_rows,
        "rank_rows": rank_rows,
        "recommendation": parcel_comparison_result.get("recommendation") or {},
        "disclaimer_sl": str(parcel_comparison_result.get("disclaimer_sl") or INFORMATIVE_DISCLAIMER_SL),
        "winner_name": (parcel_comparison_result.get("winner") or {}).get("name"),
        "winner_score_3d": (parcel_comparison_result.get("winner") or {}).get("score_3d"),
    }


def _render_pdf_parcel_layout_and_solar_fig(
    parcel_comparison_result: dict[str, Any],
    spatial_bundle: dict[str, Any],
) -> plt.Figure | None:
    """Render a compact 3-panel Matplotlib figure: 3D House Placement Map + Winner Cross-Section + Hourly Solar."""
    ordered_3d = parcel_comparison_result.get("parcels_ordered_3d") or []
    if not ordered_3d:
        return None
    winner = parcel_comparison_result.get("winner")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Relative metric layout of parcels & placed identical house footprints
    ax0 = axes[0]
    ax0.set_facecolor("#F8FAFC")
    n_p = len(ordered_3d)
    x_cursor = 0.0
    for idx, r in enumerate(ordered_3d[:4]):
        poly = r["polygon_d96"]
        p3 = r["placement_3d"]
        minx, miny, maxx, maxy = poly.bounds
        w_p = max(10.0, maxx - minx)
        h_p = max(10.0, maxy - miny)
        off_x = x_cursor - minx
        off_y = -miny
        col = "#16A34A" if r["rank_3d"] == 1 else ("#0EA5E9" if r["eligible_3d"] else "#DC2626")
        geoms = list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]
        for g in geoms:
            gx, gy = g.exterior.xy
            ax0.fill([v + off_x for v in gx], [v + off_y for v in gy], facecolor=col, alpha=0.22, edgecolor=col, linewidth=1.6)
        if p3["fits"] and p3.get("house_poly_d96") is not None:
            hx, hy = p3["house_poly_d96"].exterior.xy
            ax0.fill([v + off_x for v in hx], [v + off_y for v in hy], facecolor="#F59E0B", alpha=0.85, edgecolor="#0F172A", linewidth=1.3)
        lbl_s = f"{r['name'][:14]}\n(#{r['rank_3d']})" if r["rank_3d"] else f"{r['name'][:14]}\n(Ne ustreza)"
        ax0.text(x_cursor + 0.5 * w_p, h_p + 2.5, lbl_s, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0F172A")
        x_cursor += w_p + 12.0
    ax0.set_aspect("equal", adjustable="datalim")
    ax0.set_title("3D umestitev enake hiše (D96/TM)", fontsize=8.0, fontweight="bold", color="#0F172A", pad=10)
    ax0.set_xlabel("Relativna mera [m]", fontsize=6.8)
    ax0.tick_params(labelsize=6.2)
    ax0.grid(True, linestyle=":", alpha=0.45)

    # Panel 2: Winner terrain cross-section across house pad
    ax1 = axes[1]
    ax1.set_facecolor("#F8FAFC")
    if winner is not None and winner["placement_3d"]["fits"]:
        from model_3d import _build_dem_interpolator, _sample_dem_points

        mg = spatial_bundle["master_grid"]
        elev_arr = np.asarray(spatial_bundle["rasters"]["elevation_m"].values, dtype=np.float32)
        interp, fb_z = _build_dem_interpolator(elev_arr, mg)
        hp = winner["placement_3d"]["house_poly_d96"]
        cx, cy = float(hp.centroid.x), float(hp.centroid.y)
        dists = np.linspace(-18.0, 18.0, 45)
        zs = _sample_dem_points(interp, cx + dists, np.full_like(dists, cy), fb_z)
        pad_z = float(winner["placement_3d"]["pad_z_m"])
        half_w = float((parcel_comparison_result.get("house_spec") or {}).get("width_m", 12.0)) * 0.5
        house_h = float((parcel_comparison_result.get("house_spec") or {}).get("height_m", 7.5))
        in_pad = np.abs(dists) <= half_w

        ax1.plot(dists, zs, color="#334155", linewidth=1.6, label="Obstoječi teren (DMR)")
        ax1.fill_between(dists, np.minimum(zs, pad_z), zs, where=(in_pad & (zs > pad_z)), color="#EF4444", alpha=0.45, label="Izkop")
        ax1.fill_between(dists, zs, np.maximum(zs, pad_z), where=(in_pad & (zs < pad_z)), color="#3B82F6", alpha=0.45, label="Nasip")
        ax1.add_patch(mpatches.Rectangle((-half_w, pad_z), 2.0 * half_w, house_h, facecolor="#F59E0B", alpha=0.55, edgecolor="#0F172A", linewidth=1.2, label="Hiša"))
        ax1.set_title(f"Prerez terena: {winner['name'][:18]}", fontsize=8.0, fontweight="bold", color="#0F172A", pad=10)
        ax1.set_xlabel("Razdalja od osi hiše [m]", fontsize=6.8)
        ax1.set_ylabel("Nadm. višina [m]", fontsize=6.8)
        ax1.legend(fontsize=5.8, loc="upper right", framealpha=0.85)
    else:
        ax1.text(0.5, 0.5, "Nobena parcela ne omogoča\numestitve izbrane hiše.", ha="center", va="center", fontsize=7.5, color="#991B1B")
        ax1.set_title("Prerez terena", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax1.tick_params(labelsize=6.2)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Panel 3: Hourly solar insolation curve of winner
    ax2 = axes[2]
    ax2.set_facecolor("#F8FAFC")
    curve = (winner["placement_3d"].get("hourly_solar_curve") or []) if (winner and winner["placement_3d"]["fits"]) else []
    if curve:
        hrs = [c["hour_label"] for c in curve]
        pcts = [float(c["unshaded_pct"]) for c in curve]
        ax2.bar(hrs, pcts, color="#F59E0B", edgecolor="#B45309", linewidth=0.7)
        ax2.set_ylim(0, 110)
        ax2.set_title(f"Osončenost: {winner['placement_3d']['actual_solar_hours']:.1f} h/dan", fontsize=8.0, fontweight="bold", color="#0F172A", pad=10)
        ax2.set_ylabel("Neosenčenost [%]", fontsize=6.8)
        ax2.tick_params(axis="x", rotation=45, labelsize=5.8)
        ax2.tick_params(axis="y", labelsize=6.2)
    else:
        ax2.text(0.5, 0.5, "Urna krivulja osončenosti\nni na voljo.", ha="center", va="center", fontsize=7.5, color="#64748B")
        ax2.set_title("Analiza osončenosti", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=0.9)
    return fig


def _build_full_elaborat_pdf_reportlab(
    spatial_bundle: dict[str, Any],
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_gen: dict[str, Any] | None = None,
    model_3d_eval: dict[str, Any] | None = None,
    *,
    permissibility_result: dict[str, Any] | None = None,
    sensitivity_result: dict[str, Any] | None = None,
    topology_report: dict[str, Any] | None = None,
    benchmark_result: dict[str, Any] | None = None,
    cityjson_validation: dict[str, Any] | None = None,
    compliance_audit: dict[str, Any] | None = None,
    parcel_comparison_result: dict[str, Any] | None = None,
    app_mode: str | None = None,
    lod_level: str = "LoD 2",
) -> bytes:
    """Generate a multi-page A4 academic PDF elaborat using ReportLab Platypus with full text wrapping."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    font_name, font_bold = _register_rl_dejavu_fonts()

    mg = spatial_bundle["master_grid"]
    stats = spatial_bundle.get("stats") or {}
    prov = spatial_bundle.get("data_provenance") or {}
    rasters = spatial_bundle.get("rasters") or {}
    eff_perm = permissibility_result or (mcda_result or {}).get("permissibility_result")
    eff_mode = app_mode or ((model_3d_gen or {}).get("app_mode")) or "compliant"
    is_mode2 = eff_mode == "evaluate_opn"
    mode_lbl = (
        "Način 2 — Vrednotenje smiselnosti OPN (raziskovalni scenarij)"
        if is_mode2
        else "Način 1 — Načrtovanje v skladu s prostorskimi akti"
    )
    muni_lbl = str(mg.get("municipality_label") or "Slovenija")
    res_m = float(mg.get("resolution_m") or 20.0)
    today_s = date.today().strftime("%d. %m. %Y")
    hdr_sub = f"{muni_lbl}  ·  {mode_lbl}  ·  D96/TM (EPSG:3794, {res_m:.0f} m)  ·  {today_s}"

    opn_prov_rep = (
        (opn_result or {}).get("opn_provenance")
        or (eff_perm or {}).get("opn_provenance")
        or spatial_bundle.get("opn_source_meta")
        or {}
    )
    has_off_opn = bool(
        (opn_result and opn_result.get("is_actual_opn_evaluation"))
        or (eff_perm and eff_perm.get("has_official_opn"))
        or spatial_bundle.get("opn_source_mode") == "official"
    )
    opn_src_txt = (
        f"Uradni OPN: {opn_prov_rep.get('source_name') or 'PIS / GURS NRP'} "
        f"(datum: {opn_prov_rep.get('downloaded_date') or today_s})"
        if has_off_opn
        else "Manjkajoči podatki (uradni OPN ni naložen)"
    )

    bbox_3794 = mg.get("bbox_3794") or (0.0, 0.0, 1000.0, 1000.0)
    extent_km = [
        float(bbox_3794[0]) / 1000.0,
        float(bbox_3794[2]) / 1000.0,
        float(bbox_3794[1]) / 1000.0,
        float(bbox_3794[3]) / 1000.0,
    ]

    page_w, page_h = A4
    margin_x = 13.5 * mm
    top_margin = 24.5 * mm
    bottom_margin = 14.0 * mm
    available_width = page_w - 2.0 * margin_x

    sec_style = ParagraphStyle(
        "GnSecTitle",
        fontName=font_bold,
        fontSize=9.6,
        leading=12.5,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=6,
        spaceAfter=4,
        wordWrap="CJK",
    )
    body_style = ParagraphStyle(
        "GnBody",
        fontName=font_name,
        fontSize=8.0,
        leading=10.8,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=3,
        wordWrap="CJK",
    )
    body_bold_style = ParagraphStyle(
        "GnBodyBold",
        parent=body_style,
        fontName=font_bold,
    )
    muted_style = ParagraphStyle(
        "GnMuted",
        fontName=font_name,
        fontSize=7.5,
        leading=10.0,
        textColor=colors.HexColor("#475569"),
        spaceAfter=3,
        wordWrap="CJK",
    )
    warn_style = ParagraphStyle(
        "GnWarn",
        fontName=font_bold,
        fontSize=8.0,
        leading=11.0,
        textColor=colors.HexColor("#92400E"),
        wordWrap="CJK",
    )

    class _NumberedCanvas(rl_canvas.Canvas):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._saved_page_states: list[dict[str, Any]] = []

        def showPage(self) -> None:
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self) -> None:
            num_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_chrome(num_pages)
                super().showPage()
            super().save()

        def _draw_chrome(self, total_pages: int) -> None:
            self.saveState()
            hdr_h = 20.5 * mm
            self.setFillColor(colors.HexColor("#0F766E"))
            self.rect(0, page_h - hdr_h, page_w, hdr_h, stroke=0, fill=1)
            self.setFillColor(colors.white)
            self.setFont(font_bold, 12.0)
            self.drawString(margin_x, page_h - 8.8 * mm, "GeoNaselje 3D — Prostorsko-urbanistični elaborat")
            # Wrap or fit subtitle strictly within available_width
            sub_size = 7.8
            while sub_size > 6.0 and self.stringWidth(hdr_sub, font_name, sub_size) > available_width:
                sub_size -= 0.3
            self.setFillColor(colors.HexColor("#CCFBF1"))
            self.setFont(font_name, sub_size)
            self.drawString(margin_x, page_h - 15.2 * mm, hdr_sub)
            # Footer
            self.setFillColor(colors.HexColor("#64748B"))
            self.setFont(font_name, 7.2)
            self.drawString(margin_x, 6.5 * mm, "GeoNaselje 3D · Državni koordinatni sistem D96/TM (EPSG:3794)")
            self.drawRightString(page_w - margin_x, 6.5 * mm, f"Stran {self._pageNumber} / {total_pages}")
            self.restoreState()

    story: list[Any] = []

    # ---------------------------------------------------------------
    # PAGE 1: Naslovnica, opozorilo (Način 2), izvor podatkov, statistika + karta DMR
    # ---------------------------------------------------------------
    if is_mode2:
        warn_p = Paragraph(
            "OPOZORILO (Način 2): Raziskovalni scenarij. Prikazana pozidava je hipotetična in ne "
            "predstavlja potrditve dopustnosti gradnje po veljavnih prostorskih aktih.",
            warn_style,
        )
        warn_tbl = Table([[warn_p]], colWidths=[available_width])
        warn_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
                    ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#F59E0B")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(warn_tbl)
        story.append(Spacer(1, 5))

    prov_rows: list[list[str]] = [
        ["Občina / območje", f"{muni_lbl} ({mg.get('mode_label_sl', 'D96/TM')})"],
        ["Koordinatni sistem / mreža", f"D96/TM (EPSG:3794) · ločljivost {res_m:.0f} m · površina {float(stats.get('area_ha', 0.0)):.1f} ha"],
        ["Model reliefa (DMR)", str(spatial_bundle.get("dem_source") or "Copernicus DEM GLO-30")],
        ["Poplave / Plazljivost", f"{spatial_bundle.get('flood_provenance', '—')} / {spatial_bundle.get('landslide_provenance', '—')}"],
        ["Občinski prostorski načrt (OPN)", opn_src_txt],
    ]
    for pk, pv in prov.items():
        if isinstance(pv, dict):
            st_lbl = "Uradni podatek" if pv.get("status") == "official" else "Približek (odprti vir)"
            prov_rows.append([f"Sloj {pk.upper()}", f"{st_lbl} — {pv.get('source_label', '')}"])
    story.append(Paragraph("1. Območje analize in izvor prostorskih podatkov", sec_style))
    story.append(
        _rl_styled_table(
            ["Podatkovni sloj / parameter", "Izvor in status zanesljivosti"],
            prov_rows[:10],
            col_fracs=[0.32, 0.68],
            available_width=available_width,
            font_name=font_name,
            font_bold=font_bold,
            font_size=7.8,
        )
    )
    story.append(Spacer(1, 6))

    roads_lbl, svc_lbl = _pdf_format_osm_distance_labels(spatial_bundle, stats)
    elev_min_v = float(stats.get("elev_min_m") or 0.0)
    elev_max_v = float(stats.get("elev_max_m") or 0.0)
    elev_mean_v = float(stats.get("elev_mean_m") or 0.0)
    stat_rows = [
        ["Nadmorska višina [m n.m.]", f"{elev_min_v:.0f} \u2013 {elev_max_v:.0f} m", f"Povprečje: {elev_mean_v:.0f} m"],
        ["Naklon terena [°]", f"Povprečje: {float(stats.get('slope_mean_deg') or 0):.1f}°", "Izračun iz DMR (D96/TM)"],
        ["Indeks osončenosti [0–100]", f"Povprečje: {float(stats.get('solar_mean') or 0):.1f} / 100", "Prilagojeno za ~46° N (J/JV/JZ)"],
        ["Vegetacija (NDVI) in raba tal", f"NDVI: {float(stats.get('ndvi_mean') or 0):.2f}", f"Gozd: {float(stats.get('forest_pct') or 0):.1f} % · Pozidano: {float(stats.get('builtup_pct') or 0):.1f} %"],
        ["Prometna in storitvena dostopnost", roads_lbl, svc_lbl],
    ]
    story.append(Paragraph("2. Povzetek izračunanih prostorskih dejavnikov", sec_style))
    story.append(
        _rl_styled_table(
            ["Prostorski dejavnik", "Glavna metrika", "Dodatni kazalnik"],
            stat_rows,
            col_fracs=[0.34, 0.30, 0.36],
            available_width=available_width,
            font_name=font_name,
            font_bold=font_bold,
            font_size=7.8,
        )
    )
    story.append(Spacer(1, 8))

    dem_da = rasters.get("elevation_m")
    if dem_da is not None:
        with plt.rc_context({"font.family": "DejaVu Sans"}):
            fig_dem, ax_m1 = plt.subplots(figsize=(6.8, 3.2), facecolor="#FFFFFF")
            try:
                arr_dem = _pdf_downsample_2d(np.asarray(dem_da.values, dtype=np.float32))
                im = ax_m1.imshow(arr_dem, extent=extent_km, cmap="terrain", origin="upper", aspect="equal")
                cbar = fig_dem.colorbar(im, ax=ax_m1, fraction=0.036, pad=0.02)
                cbar.set_label("Nadmorska višina [m n.m.]", fontsize=7.5)
                cbar.ax.tick_params(labelsize=7.0)
                ax_m1.set_title("Karta 1: Digitalni model reliefa (DMR) v D96/TM", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                ax_m1.set_xlabel("D96/TM E [km]", fontsize=7.5)
                ax_m1.set_ylabel("D96/TM N [km]", fontsize=7.5)
                ax_m1.tick_params(labelsize=7.0)
                ax_m1.grid(True, linestyle="--", alpha=0.35, color="#475569")
                story.append(_fig_to_rl_image(fig_dem, width_pt=available_width * 0.94, dpi=180))
            finally:
                plt.close(fig_dem)
    else:
        story.append(Paragraph("Rasterski sloj DMR ni na voljo.", muted_style))

    # ---------------------------------------------------------------
    # PAGE 2: Presoja dopustnosti, pravni režimi in MCDA + Top 5
    # ---------------------------------------------------------------
    if eff_perm or mcda_result:
        story.append(PageBreak())
        if isinstance(eff_perm, dict):
            pm = eff_perm.get("metrics") or {}
            reg_rows: list[list[str]] = [
                ["ZELENA (Dopustno)", f"{float(pm.get('zelena_ha', 0)):.1f} ha ({float(pm.get('zelena_pct', 0)):.1f} %)", "Vstopa v MCDA", f"Tip {eff_perm.get('building_typology', 'A')}"],
                ["RUMENA (Pogojno / soglasja)", f"{float(pm.get('rumena_ha', 0)):.1f} ha ({float(pm.get('rumena_pct', 0)):.1f} %)", "Potrebne preveritve", "Izključeno v Načinu 1"],
                ["RDEČA (Prepoved / nedopustno)", f"{float(pm.get('rdeca_ha', 0)):.1f} ha ({float(pm.get('rdeca_pct', 0)):.1f} %)", "Pravno/prostorsko izklj.", "OPN / nevarnosti"],
                ["SIVA (Manjkajoči podatki)", f"{float(pm.get('siva_ha', 0)):.1f} ha ({float(pm.get('siva_pct', 0)):.1f} %)", "Ni mogoče presoditi", "Manjkajoči sloji"],
            ]
            for r in (eff_perm.get("regime_summary") or [])[:8]:
                reg_rows.append([
                    str(r.get("regime_sl", "—")),
                    f"{float(r.get('area_ha', 0.0)):.1f} ha",
                    str(r.get("legal_status", "missing_data")),
                    str(r.get("source", "—")),
                ])
            story.append(Paragraph("3. Presoja dopustnosti gradnje in preverjeni pravni režimi", sec_style))
            story.append(
                _rl_styled_table(
                    ["Kategorija / pravni režim", "Površina", "Status", "Vir / opomba"],
                    reg_rows,
                    col_fracs=[0.28, 0.24, 0.20, 0.28],
                    available_width=available_width,
                    font_name=font_name,
                    font_bold=font_bold,
                    font_size=7.5,
                )
            )
            story.append(Spacer(1, 6))

        if mcda_result:
            s_mc = mcda_result.get("summary") or {}
            wpct = mcda_result.get("weights_pct") or {}
            w_txt = ", ".join(f"{k}: {v:.0f}%" for k, v in wpct.items())
            mcda_line = (
                f"MCDA povzetek: Razred 5 = {float(s_mc.get('class5_ha', 0)):.1f} ha "
                f"({float(s_mc.get('class5_pct', 0)):.1f} %) · "
                f"Razred 4 = {float(s_mc.get('class4_ha', 0)):.1f} ha · "
                f"Izključeno = {float(s_mc.get('excluded_ha', 0)):.1f} ha"
            )
            if isinstance(sensitivity_result, dict) and sensitivity_result.get("n_scenarios"):
                mcda_line += (
                    f"<br/>Občutljivost ({sensitivity_result.get('n_scenarios')} scen.): "
                    f"stabilnost #1 = {float(sensitivity_result.get('top1_stability_pct', 0)):.1f} %"
                )
            story.append(Paragraph(mcda_line, body_bold_style))
            if w_txt:
                story.append(Paragraph(html.escape(f"Uteži: {w_txt}"), muted_style))

            c_rows = []
            for c in (mcda_result.get("candidate_sites") or [])[:5]:
                c_rows.append([
                    f"#{c['rank']}",
                    str(c.get("location_hint") or c.get("label") or "—"),
                    f"{float(c.get('area_ha', 0)):.2f} ha",
                    f"{float(c.get('mean_score', 0)):.1f}/100",
                    f"{c.get('mean_slope_deg', '—')}°",
                    f"{c.get('mean_solar_index', '—')}/100",
                ])
            story.append(Paragraph("4. Najboljša kandidatna območja (Top 5 MCDA)", sec_style))
            story.append(
                _rl_styled_table(
                    ["Rang", "Lokacija", "Površina", "Ocena", "Naklon", "Sonce"],
                    c_rows if c_rows else [["—", "Ni ustreznih kandidatnih območij za izbrane pogoje", "0.00 ha", "—", "—", "—"]],
                    col_fracs=[0.08, 0.36, 0.14, 0.14, 0.14, 0.14],
                    available_width=available_width,
                    font_name=font_name,
                    font_bold=font_bold,
                    font_size=7.6,
                )
            )
            story.append(Spacer(1, 8))

        with plt.rc_context({"font.family": "DejaVu Sans"}):
            fig_m2, ax_m2 = plt.subplots(figsize=(6.8, 3.2), facecolor="#FFFFFF")
            try:
                plotted_m2 = False
                if mcda_result and mcda_result.get("suitability_score") is not None:
                    arr_sc = _pdf_downsample_2d(np.asarray(mcda_result["suitability_score"], dtype=np.float32))
                    im2 = ax_m2.imshow(arr_sc, extent=extent_km, cmap="YlGn", vmin=0.0, vmax=100.0, origin="upper", aspect="equal")
                    cb2 = fig_m2.colorbar(im2, ax=ax_m2, fraction=0.036, pad=0.02)
                    cb2.set_label("Ocena primernosti MCDA [0–100]", fontsize=7.5)
                    cb2.ax.tick_params(labelsize=7.0)
                    for c in (mcda_result.get("candidate_sites") or [])[:5]:
                        ce, cn = c.get("centroid_d96", (None, None))
                        if ce is not None and cn is not None:
                            ax_m2.scatter([ce / 1000.0], [cn / 1000.0], s=65, facecolor="#0F766E", edgecolor="#FFFFFF", linewidth=1.2, zorder=5)
                            ax_m2.text(ce / 1000.0, cn / 1000.0, str(c["rank"]), color="#FFFFFF", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=6)
                    ax_m2.set_title("Karta 2: Večkriterijska primernost prostora (MCDA) in Top 5 lokacij", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                    plotted_m2 = True
                elif isinstance(eff_perm, dict) and eff_perm.get("permissibility_class") is not None:
                    pgrid = _pdf_downsample_2d(np.asarray(eff_perm["permissibility_class"], dtype=np.uint8))
                    cmap_p = mcolors.ListedColormap(["#FFFFFF", "#16A34A", "#EAB308", "#DC2626", "#94A3B8"])
                    ax_m2.imshow(pgrid, extent=extent_km, cmap=cmap_p, vmin=0, vmax=4, origin="upper", aspect="equal")
                    ax_m2.set_title("Karta 2: Dopustnost stanovanjske gradnje (ZELENA/RUMENA/RDEČA/SIVA)", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                    plotted_m2 = True
                if plotted_m2:
                    ax_m2.set_xlabel("D96/TM E [km]", fontsize=7.5)
                    ax_m2.set_ylabel("D96/TM N [km]", fontsize=7.5)
                    ax_m2.tick_params(labelsize=7.0)
                    ax_m2.grid(True, linestyle="--", alpha=0.35, color="#475569")
                    story.append(_fig_to_rl_image(fig_m2, width_pt=available_width * 0.94, dpi=180))
            finally:
                plt.close(fig_m2)

    # ---------------------------------------------------------------
    # PAGE 3: Primerjava z OPN (Matrika skladnosti, IoU + karta)
    # ---------------------------------------------------------------
    if opn_result is not None:
        story.append(PageBreak())
        m_opn = opn_result.get("metrics") or {}
        opn_src_clean = " ".join(str(opn_result.get("opn_source_label", "—")).split())
        opn_rows = [
            ["Vir OPN", opn_src_clean, f"Stolpec: {opn_result.get('nrp_column', '—')}"],
            ["Skladno (OPN + Model)", f"{float(m_opn.get('concordant_ha', 0)):.1f} ha", f"Potrjenost OPN: {float(m_opn.get('opn_validated_pct', 0)):.1f} %"],
            ["Neizkoriščen potencial (zunaj OPN)", f"{float(m_opn.get('potential_ha', 0)):.1f} ha", "Primerna zemljišča izven stan. OPN"],
            ["Konflikt / odstopanje (v OPN)", f"{float(m_opn.get('conflict_ha', 0)):.1f} ha", "Omejitve ali nizka primernost"],
            ["Indeks prekrivanja (IoU / Jaccard)", f"{float(m_opn.get('jaccard_iou_pct', 0)):.1f} %", "Usklajenost modela in OPN"],
        ]
        story.append(Paragraph("5. Matrika skladnosti z OPN in indeks IoU", sec_style))
        story.append(
            _rl_styled_table(
                ["Kazalnik skladnosti z OPN", "Vrednost", "Pojasnilo"],
                opn_rows,
                col_fracs=[0.28, 0.42, 0.30],
                available_width=available_width,
                font_name=font_name,
                font_bold=font_bold,
                font_size=7.6,
            )
        )
        story.append(Spacer(1, 8))

        cgrid = opn_result.get("concordance_grid")
        if cgrid is not None:
            with plt.rc_context({"font.family": "DejaVu Sans"}):
                fig_om, ax_om = plt.subplots(figsize=(6.8, 3.2), facecolor="#FFFFFF")
                try:
                    c_ds = _pdf_downsample_2d(np.asarray(cgrid, dtype=np.uint8))
                    cmap_c = mcolors.ListedColormap(["#F8FAFC", "#16A34A", "#2563EB", "#DC2626", "#E2E8F0"])
                    ax_om.imshow(c_ds, extent=extent_km, cmap=cmap_c, vmin=0, vmax=4, origin="upper", aspect="equal")
                    patches_c = [
                        mpatches.Patch(color="#16A34A", label="Skladno (OPN + Model)"),
                        mpatches.Patch(color="#2563EB", label="Neizkoriščen potencial"),
                        mpatches.Patch(color="#DC2626", label="Konflikt / odstopanje"),
                        mpatches.Patch(color="#E2E8F0", label="Ostalo"),
                    ]
                    ax_om.legend(handles=patches_c, loc="lower right", fontsize=6.8, framealpha=0.92)
                    ax_om.set_title("Karta 3: Prostorska skladnost modela z OPN (D96/TM)", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                    ax_om.set_xlabel("D96/TM E [km]", fontsize=7.5)
                    ax_om.set_ylabel("D96/TM N [km]", fontsize=7.5)
                    ax_om.tick_params(labelsize=7.0)
                    ax_om.grid(True, linestyle="--", alpha=0.35, color="#475569")
                    story.append(_fig_to_rl_image(fig_om, width_pt=available_width * 0.94, dpi=180))
                finally:
                    plt.close(fig_om)
            story.append(Spacer(1, 6))

        causes = [c for c in (opn_result.get("conflict_causes") or []) if float(c.get("area_ha", 0)) > 0][:6]
        if causes:
            with plt.rc_context({"font.family": "DejaVu Sans"}):
                fig_cb, ax_cb = plt.subplots(figsize=(6.8, 2.4), facecolor="#FFFFFF")
                try:
                    lbls = [textwrap.fill(str(c.get("vzrok", "—")), width=26) for c in causes][::-1]
                    vals = [float(c.get("area_ha", 0.0)) for c in causes][::-1]
                    ax_cb.barh(lbls, vals, color="#DC2626", alpha=0.82, height=0.62)
                    ax_cb.set_xlabel("Površina konflikta [ha]", fontsize=7.2)
                    ax_cb.set_title("Glavni vzroki konfliktov znotraj stanovanjskih površin OPN", fontsize=8.3, fontweight="bold", loc="left")
                    ax_cb.tick_params(axis="y", labelsize=6.3)
                    ax_cb.tick_params(axis="x", labelsize=6.8)
                    ax_cb.grid(True, axis="x", linestyle="--", alpha=0.35)
                    fig_cb.subplots_adjust(left=0.35, right=0.97, top=0.86, bottom=0.22)
                    story.append(_fig_to_rl_image(fig_cb, width_pt=available_width * 0.94, dpi=180))
                finally:
                    plt.close(fig_cb)
        else:
            story.append(Paragraph("Ni zaznanih izrazitih konfliktov znotraj stanovanjskih površin OPN.", muted_style))

    # ---------------------------------------------------------------
    # PAGE 4: 3D zasnova naselja (LoD 0–2), topologija, CityJSON, 2D-vs-3D
    # ---------------------------------------------------------------
    if model_3d_gen is not None and model_3d_eval is not None:
        story.append(PageBreak())
        m3_rows: list[list[str]] = []
        for ck in ("A", "B", "C"):
            ev = (model_3d_eval.get("evaluations") or {}).get(ck)
            if not ev:
                continue
            m3_rows.append([
                str(ev.get("name_sl", ck)),
                f"{ev.get('n_units', 0)} ({ev.get('target_units', 0)})",
                str(ev.get("total_parking_spaces", 0)),
                f"{float(ev.get('fz', 0)):.2f} / {float(ev.get('fi', 0)):.2f}",
                f"{float(ev.get('fzp_pct', 0)):.0f} %",
                f"{float(ev.get('cut_m3', 0)):.0f} / {float(ev.get('fill_m3', 0)):.0f}",
                f"{float(ev.get('daily_sun_hours', 0)):.1f} h",
                f"{float(ev.get('composite_score', 0)):.1f}",
            ])
        story.append(
            Paragraph(
                html.escape(
                    f"6. Primerjava 3D urbanističnih zasnov ({model_3d_gen.get('site_label', '—')}, "
                    f"{float(model_3d_gen.get('site_area_ha', 0)):.2f} ha, {lod_level})"
                ),
                sec_style,
            )
        )
        story.append(
            _rl_styled_table(
                ["Zasnova", "Stan. (cilj)", "PM", "FZ / FI", "FZP", "Izkop/Nasip [m³]", "Sonce", "Ocena"],
                m3_rows if m3_rows else [["—", "0", "0", "—", "—", "—", "—", "—"]],
                col_fracs=[0.22, 0.11, 0.06, 0.12, 0.08, 0.21, 0.10, 0.10],
                available_width=available_width,
                font_name=font_name,
                font_bold=font_bold,
                font_size=7.6,
            )
        )
        story.append(Spacer(1, 6))

        tc_rows = _build_table7_rows(topology_report, cityjson_validation, lod_level)
        story.append(Paragraph("7. Topološka kontrola (5 pravil) in standard CityJSON v2.0", sec_style))
        story.append(
            _rl_styled_table(
                ["Kontrola / standard", "Rezultat preverjanja"],
                tc_rows,
                col_fracs=[0.38, 0.62],
                available_width=available_width,
                font_name=font_name,
                font_bold=font_bold,
                font_size=7.6,
            )
        )
        story.append(Spacer(1, 8))

        rec_key = str(model_3d_eval.get("recommended_key") or "A")
        rec_ev = (model_3d_eval.get("evaluations") or {}).get(rec_key) or next(
            iter((model_3d_eval.get("evaluations") or {}).values()), {}
        )
        with plt.rc_context({"font.family": "DejaVu Sans"}):
            fig_ch, (ax_ch1, ax_ch2) = plt.subplots(1, 2, figsize=(7.0, 2.5), facecolor="#FFFFFF")
            try:
                hourly = rec_ev.get("hourly_solar_curve") or []
                if hourly:
                    hrs = [float(h.get("hour", 0)) for h in hourly]
                    pcts = [float(h.get("unshaded_pct", 0)) for h in hourly]
                    ax_ch1.fill_between(hrs, pcts, color="#F59E0B", alpha=0.28)
                    ax_ch1.plot(hrs, pcts, color="#D97706", linewidth=2.0, marker="o", markersize=3.5)
                    ax_ch1.set_xlim(6, 19)
                    ax_ch1.set_xticks([6, 9, 12, 15, 18])
                    ax_ch1.set_xticklabels(["06:00", "09:00", "12:00", "15:00", "18:00"], fontsize=6.8)
                    ax_ch1.set_ylim(0, 105)
                    ax_ch1.set_xlabel("Ura dneva (06:00–19:00)", fontsize=7.2)
                    ax_ch1.set_ylabel("Neosenčenost [%]", fontsize=7.2)
                    ax_ch1.set_title(f"Urni potek osončenosti (Zasnova {rec_key})", fontsize=8.2, fontweight="bold", loc="left")
                    ax_ch1.tick_params(labelsize=6.8)
                    ax_ch1.grid(True, linestyle="--", alpha=0.35)
                else:
                    ax_ch1.axis("off")

                if benchmark_result and benchmark_result.get("records"):
                    recs = benchmark_result["records"]
                    x_lbls = [f"#{r['rank_2d']}" for r in recs]
                    x_pos = np.arange(len(recs))
                    s2d = [float(r.get("mcda_score_2d", 0)) for r in recs]
                    s3d = [float(r.get("score_3d", 0)) for r in recs]
                    ax_ch2.bar(x_pos - 0.18, s2d, width=0.34, label="2D MCDA", color="#64748B")
                    ax_ch2.bar(x_pos + 0.18, s3d, width=0.34, label="3D Ocena", color="#0F766E")
                    ax_ch2.set_xticks(x_pos)
                    ax_ch2.set_xticklabels(x_lbls, fontsize=7.2)
                    ax_ch2.set_ylim(0, 105)
                    ax_ch2.set_ylabel("Ocena [0–100]", fontsize=7.2)
                    ax_ch2.set_title("2D MCDA vs. 3D ocena (Top 5)", fontsize=8.2, fontweight="bold", loc="left")
                    ax_ch2.legend(fontsize=6.8)
                    ax_ch2.grid(True, axis="y", linestyle="--", alpha=0.35)
                else:
                    cks = [k for k in ("A", "B", "C") if k in (model_3d_eval.get("evaluations") or {})]
                    x_pos = np.arange(len(cks))
                    cuts = [float(model_3d_eval["evaluations"][k].get("cut_m3", 0)) for k in cks]
                    fills = [float(model_3d_eval["evaluations"][k].get("fill_m3", 0)) for k in cks]
                    ax_ch2.bar(x_pos - 0.18, cuts, width=0.34, label="Izkop [m³]", color="#DC2626", alpha=0.82)
                    ax_ch2.bar(x_pos + 0.18, fills, width=0.34, label="Nasip [m³]", color="#2563EB", alpha=0.82)
                    ax_ch2.set_xticks(x_pos)
                    ax_ch2.set_xticklabels([f"Zasnova {k}" for k in cks], fontsize=7.2)
                    ax_ch2.set_ylabel("Volumen [m³]", fontsize=7.2)
                    ax_ch2.set_title("Bilanca zemeljskih del (Izkop vs. Nasip)", fontsize=8.2, fontweight="bold", loc="left")
                    ax_ch2.legend(fontsize=6.8)
                    ax_ch2.grid(True, axis="y", linestyle="--", alpha=0.35)
                fig_ch.tight_layout()
                story.append(_fig_to_rl_image(fig_ch, width_pt=available_width * 0.96, dpi=180))
            finally:
                plt.close(fig_ch)

        # 2D geodetic terrain cross-section (Cut / Fill + buildings)
        rec_concept = (model_3d_gen.get("concepts") or {}).get(rec_key) if isinstance(model_3d_gen, dict) else None
        if rec_concept is None and isinstance(model_3d_gen, dict) and model_3d_gen.get("concepts"):
            rec_concept = next(iter(model_3d_gen["concepts"].values()), None)
        if rec_concept is not None:
            with plt.rc_context({"font.family": "DejaVu Sans"}):
                fig_xsec = _render_pdf_terrain_cross_section_fig(rec_concept, spatial_bundle)
                if fig_xsec is not None:
                    try:
                        story.append(Spacer(1, 6))
                        story.append(_fig_to_rl_image(fig_xsec, width_pt=available_width * 0.96, dpi=180))
                    finally:
                        plt.close(fig_xsec)

    # ---------------------------------------------------------------
    # PAGE 5: Preveritev skladnosti 3D zasnove s prostorskimi pogoji (PIP)
    # ---------------------------------------------------------------
    if compliance_audit is not None and compliance_audit.get("rows"):
        story.append(PageBreak())
        story.append(Paragraph("8. Preveritev skladnosti 3D zasnove s prostorskimi pogoji (PIP)", sec_style))
        story.append(
            Paragraph(
                html.escape(
                    f"Skupna presoja: {compliance_audit.get('overall_status', '—')}  ·  "
                    f"Izpolnjeno: {compliance_audit.get('pass_count', 0)}  ·  "
                    f"Pogojno: {compliance_audit.get('conditional_count', 0)}  ·  "
                    f"Neizpolnjeno: {compliance_audit.get('fail_count', 0)}  ·  "
                    f"Ni bilo mogoče preveriti: {compliance_audit.get('unverified_count', 0)}"
                ),
                body_bold_style,
            )
        )
        story.append(Spacer(1, 4))
        ca_rows = [
            [
                str(r.get("Preverjeni pogoj", "—")),
                str(r.get("Predpisana vrednost", "—")),
                str(r.get("Modelirana vrednost", "—")),
                str(r.get("Rezultat preverjanja", "—")),
                str(r.get("Pravni vir", "—")),
                str(r.get("Morebitno odstopanje", "—")),
            ]
            for r in (compliance_audit.get("rows") or [])
        ]
        story.append(
            _rl_styled_table(
                ["Preverjeni pogoj", "Predpisano", "Modelirano", "Rezultat", "Pravni vir", "Odstopanje"],
                ca_rows,
                col_fracs=[0.20, 0.15, 0.15, 0.14, 0.17, 0.19],
                available_width=available_width,
                font_name=font_name,
                font_bold=font_bold,
                font_size=7.6,
            )
        )
        disc = str(compliance_audit.get("disclaimer_sl") or "").strip()
        if disc:
            story.append(Spacer(1, 6))
            story.append(Paragraph(html.escape(disc), muted_style))

    # ---------------------------------------------------------------
    # SECTION 9: Primerjava parcel (8 kriterijev, stroški, 2D vs. 3D, priporočilo)
    # ---------------------------------------------------------------
    if parcel_comparison_result is not None and parcel_comparison_result.get("parcels_ordered_3d"):
        story.append(PageBreak())
        pa_payload = build_parcel_pdf_report_payload(parcel_comparison_result)
        hs_pa = parcel_comparison_result.get("house_spec") or {}
        story.append(Paragraph("9. Primerjava parcel, stroškovna analiza in 2D vs. 3D umestitev enake hiše", sec_style))
        story.append(
            Paragraph(
                html.escape(
                    f"Primerjana hiša na vseh parcelah: {float(hs_pa.get('width_m', 12)):.0f} × {float(hs_pa.get('length_m', 10)):.0f} m "
                    f"({int(hs_pa.get('floors', 2))} et., višina {float(hs_pa.get('height_m', 7.5)):.1f} m, "
                    f"odmik od mej {float(hs_pa.get('setback_m', 4.0)):.1f} m)."
                ),
                body_bold_style,
            )
        )
        story.append(Spacer(1, 4))

        # Table 9a: Parcel summary & 2D->3D ranking
        story.append(
            _rl_styled_table(
                ["Parcela", "Povr./upor.", "Naklon", "Sonce", "Dopustnost", "Umestitev hiše", "Izkop/nasip", "2D→3D", "Rang"],
                pa_payload["summary_rows"],
                col_fracs=[0.13, 0.12, 0.07, 0.09, 0.14, 0.14, 0.12, 0.10, 0.09],
                available_width=available_width,
                font_name=font_name,
                font_bold=font_bold,
                font_size=7.0,
            )
        )
        story.append(Spacer(1, 6))

        # Visual: 3D house layout + terrain cross-section + hourly solar
        with plt.rc_context({"font.family": "DejaVu Sans"}):
            fig_pa = _render_pdf_parcel_layout_and_solar_fig(parcel_comparison_result, spatial_bundle)
            if fig_pa is not None:
                try:
                    story.append(_fig_to_rl_image(fig_pa, width_pt=available_width * 0.98, dpi=180))
                finally:
                    plt.close(fig_pa)
        story.append(Spacer(1, 6))

        # Table 9b: 2D vs. 3D re-ranking reasons
        story.append(Paragraph("9.1 Končna razvrstitev parcel (2D analiza vs. 3D modeliranje)", body_bold_style))
        story.append(
            _rl_styled_table(
                ["Parcela", "Začetni (2D)", "Končni (3D)", "Sprememba", "Razlogi za spremembo"],
                pa_payload["rank_rows"],
                col_fracs=[0.14, 0.12, 0.13, 0.21, 0.40],
                available_width=available_width,
                font_name=font_name,
                font_bold=font_bold,
                font_size=7.3,
            )
        )
        story.append(Spacer(1, 6))

        # Table 9c: 3-Scenario Financial Comparison
        story.append(Paragraph("9.2 Predhodna finančna primerjava (Optimistični / Srednji / Pesimistični)", body_bold_style))
        story.append(
            _rl_styled_table(
                ["Parcela", "Scenarij", "Nakup", "Izkop/nas.", "Zid", "Dovoz", "Komun.", "Priprava", "Skupaj", "€/m² up."],
                pa_payload["cost_rows"],
                col_fracs=[0.12, 0.09, 0.10, 0.10, 0.08, 0.09, 0.09, 0.11, 0.12, 0.10],
                available_width=available_width,
                font_name=font_name,
                font_bold=font_bold,
                font_size=6.8,
            )
        )
        story.append(Spacer(1, 6))

        # 9.3 Recommendation box
        rec_pa = pa_payload["recommendation"]
        story.append(Paragraph("9.3 Obrazložitev priporočila, slabosti in preveritve pred nakupom", body_bold_style))
        rec_headline = str(rec_pa.get("headline_sl") or "Priporočilo uporabniku").replace("🏆 ", "").replace("🚫 ", "")
        rec_narr_clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", str(rec_pa.get("narrative_md") or ""))
        rec_html_parts = [f"<b>{html.escape(rec_headline)}</b>"]
        for para_line in rec_narr_clean.split("\n\n"):
            if para_line.strip():
                rec_html_parts.append(html.escape(para_line.strip()))
        if rec_pa.get("slabosti_sl"):
            rec_html_parts.append(
                "<b>Slabosti priporočene parcele:</b> "
                + html.escape("; ".join(str(s) for s in rec_pa["slabosti_sl"]))
            )
        if rec_pa.get("manjkajoci_podatki_sl"):
            rec_html_parts.append(
                "<b>Manjkajoči podatki:</b> "
                + html.escape("; ".join(str(m) for m in rec_pa["manjkajoci_podatki_sl"]))
            )
        if rec_pa.get("preveritve_pred_nakupom_sl"):
            chk_clean = [re.sub(r"\*\*([^*]+)\*\*", r"\1", str(c)) for c in rec_pa["preveritve_pred_nakupom_sl"]]
            rec_html_parts.append(
                "<b>Seznam preveritev pred nakupom:</b><br/>"
                + "<br/>".join(f"• {html.escape(c)}" for c in chk_clean)
            )
        rec_tbl = Table([[Paragraph("<br/>".join(rec_html_parts), body_style)]], colWidths=[available_width])
        rec_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#94A3B8")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(rec_tbl)

    # ---------------------------------------------------------------
    # Kratek zaključek & Obvezno opozorilo at the end of the last page
    # ---------------------------------------------------------------
    concl_lines = _build_pdf_conclusion_lines(
        spatial_bundle,
        mcda_result=mcda_result,
        model_3d_eval=model_3d_eval,
        permissibility_result=eff_perm,
        compliance_audit=compliance_audit,
        app_mode=eff_mode,
    )
    if concl_lines:
        story.append(Spacer(1, 8))
        concl_html = "<b>Kratek zaključek</b><br/>" + "<br/>".join(
            f"• {html.escape(ln)}" for ln in concl_lines
        )
        concl_tbl = Table([[Paragraph(concl_html, body_style)]], colWidths=[available_width])
        concl_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0FDFA")),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#0F766E")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(concl_tbl)

    # Mandatory legal/informative disclaimer on final page
    story.append(Spacer(1, 6))
    mandatory_disc = (
        "<b>Omejitev odgovornosti in omejitve analize:</b> Vsi izračuni, kartografski prikazi, 3D umestitve in okvirne finančne ocene "
        "v tem elaboratu so izključno informativna podpora odločanju ter NE nadomeščajo uradne lokacijske informacije, geodetskega načrta, "
        "projektiranja, cenitve nepremičnin ali strokovne presoje pooblaščenih inženirjev."
    )
    disc_tbl = Table([[Paragraph(mandatory_disc, muted_style)]], colWidths=[available_width])
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#FCA5A5")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(disc_tbl)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=top_margin,
        bottomMargin=bottom_margin,
        title=f"GeoNaselje 3D — Prostorsko-urbanistični elaborat ({muni_lbl})",
        author="GeoNaselje 3D",
    )
    doc.build(story, canvasmaker=_NumberedCanvas)
    pdf_bytes = buf.getvalue()
    buf.close()
    gc.collect()
    return pdf_bytes


def build_full_elaborat_pdf(
    spatial_bundle: dict[str, Any],
    mcda_result: dict[str, Any] | None = None,
    opn_result: dict[str, Any] | None = None,
    model_3d_gen: dict[str, Any] | None = None,
    model_3d_eval: dict[str, Any] | None = None,
    *,
    permissibility_result: dict[str, Any] | None = None,
    sensitivity_result: dict[str, Any] | None = None,
    topology_report: dict[str, Any] | None = None,
    benchmark_result: dict[str, Any] | None = None,
    cityjson_validation: dict[str, Any] | None = None,
    compliance_audit: dict[str, Any] | None = None,
    parcel_comparison_result: dict[str, Any] | None = None,
    app_mode: str | None = None,
    lod_level: str = "LoD 2",
) -> bytes:
    """Generate a formatted, multi-page A4 academic PDF elaborat with embedded maps, charts, and wrapped tables.

    Uses ReportLab Platypus (``Paragraph`` + proportional ``Table`` widths + ``DejaVuSans`` TTF)
    for crisp word-wrapped Slovenian tables with zero text clipping, falling back to Matplotlib
    ``PdfPages`` only if ReportLab is unavailable.
    """
    try:
        import reportlab  # noqa: F401

        return _build_full_elaborat_pdf_reportlab(
            spatial_bundle,
            mcda_result=mcda_result,
            opn_result=opn_result,
            model_3d_gen=model_3d_gen,
            model_3d_eval=model_3d_eval,
            permissibility_result=permissibility_result,
            sensitivity_result=sensitivity_result,
            topology_report=topology_report,
            benchmark_result=benchmark_result,
            cityjson_validation=cityjson_validation,
            compliance_audit=compliance_audit,
            parcel_comparison_result=parcel_comparison_result,
            app_mode=app_mode,
            lod_level=lod_level,
        )
    except ImportError:
        pass

    from matplotlib.backends.backend_pdf import PdfPages

    mg = spatial_bundle["master_grid"]
    stats = spatial_bundle.get("stats") or {}
    prov = spatial_bundle.get("data_provenance") or {}
    rasters = spatial_bundle.get("rasters") or {}
    eff_perm = permissibility_result or (mcda_result or {}).get("permissibility_result")
    eff_mode = app_mode or ((model_3d_gen or {}).get("app_mode")) or "compliant"
    is_mode2 = eff_mode == "evaluate_opn"
    mode_lbl = (
        "Način 2 — Vrednotenje smiselnosti OPN (raziskovalni scenarij)"
        if is_mode2
        else "Način 1 — Načrtovanje v skladu s prostorskimi akti"
    )
    muni_lbl = str(mg.get("municipality_label") or "Slovenija")
    res_m = float(mg.get("resolution_m") or 20.0)
    today_s = date.today().strftime("%d. %m. %Y")
    hdr_sub = f"{muni_lbl}  ·  {mode_lbl}  ·  D96/TM (EPSG:3794, {res_m:.0f} m)  ·  {today_s}"

    opn_prov_rep = (
        (opn_result or {}).get("opn_provenance")
        or (eff_perm or {}).get("opn_provenance")
        or spatial_bundle.get("opn_source_meta")
        or {}
    )
    has_off_opn = bool(
        (opn_result and opn_result.get("is_actual_opn_evaluation"))
        or (eff_perm and eff_perm.get("has_official_opn"))
        or spatial_bundle.get("opn_source_mode") == "official"
    )
    opn_src_txt = (
        f"Uradni OPN: {opn_prov_rep.get('source_name') or 'PIS / GURS NRP'} "
        f"(datum: {opn_prov_rep.get('downloaded_date') or today_s})"
        if has_off_opn
        else "Manjkajoči podatki (uradni OPN ni naložen)"
    )

    bbox_3794 = mg.get("bbox_3794") or (0.0, 0.0, 1000.0, 1000.0)
    extent_km = [
        float(bbox_3794[0]) / 1000.0,
        float(bbox_3794[2]) / 1000.0,
        float(bbox_3794[1]) / 1000.0,
        float(bbox_3794[3]) / 1000.0,
    ]

    has_p2 = bool(eff_perm or mcda_result)
    has_p3 = bool(opn_result)
    has_p4 = bool(model_3d_gen and model_3d_eval)
    has_p5 = bool(compliance_audit and compliance_audit.get("rows"))
    total_pages = 1 + int(has_p2) + int(has_p3) + int(has_p4) + int(has_p5)
    cur_page = 0

    buf = io.BytesIO()
    a4_size = (8.27, 11.69)

    with plt.rc_context({"font.family": "DejaVu Sans"}):
        with PdfPages(buf) as pdf:
            cur_page += 1
            fig1 = plt.figure(figsize=a4_size, facecolor="#FFFFFF")
            try:
                _pdf_add_header_footer(
                    fig1,
                    title="GeoNaselje 3D — Prostorsko-urbanistični elaborat",
                    subtitle=hdr_sub,
                    page_num=cur_page,
                    total_pages=total_pages,
                )
                y_top = 0.895
                if is_mode2:
                    warn_ax = fig1.add_axes([0.045, 0.855, 0.91, 0.052])
                    warn_ax.axis("off")
                    warn_ax.add_patch(
                        mpatches.FancyBboxPatch(
                            (0, 0), 1, 1, boxstyle="round,pad=0.02",
                            facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=1.0,
                        )
                    )
                    warn_txt = textwrap.fill(
                        "OPOZORILO (Način 2): Raziskovalni scenarij. Prikazana pozidava je hipotetična in ne "
                        "predstavlja potrditve dopustnosti gradnje po veljavnih prostorskih aktih.",
                        width=96,
                    )
                    warn_ax.text(
                        0.02, 0.5, warn_txt,
                        fontsize=7.3, color="#92400E", fontweight="bold", va="center", ha="left",
                    )
                    y_top = 0.838

                prov_rows: list[list[str]] = [
                    ["Občina / območje", f"{muni_lbl} ({mg.get('mode_label_sl', 'D96/TM')})"],
                    ["Koordinatni sistem / mreža", f"D96/TM (EPSG:3794) · ločljivost {res_m:.0f} m · površina {float(stats.get('area_ha', 0.0)):.1f} ha"],
                    ["Model reliefa (DMR)", str(spatial_bundle.get("dem_source") or "Copernicus DEM GLO-30")],
                    ["Poplave / Plazljivost", f"{spatial_bundle.get('flood_provenance', '—')} / {spatial_bundle.get('landslide_provenance', '—')}"],
                    ["Občinski prostorski načrt (OPN)", opn_src_txt],
                ]
                for pk, pv in prov.items():
                    if isinstance(pv, dict):
                        st_lbl = "Uradni podatek" if pv.get("status") == "official" else "Približek (odprti vir)"
                        prov_rows.append([f"Sloj {pk.upper()}", f"{st_lbl} — {pv.get('source_label', '')}"])
                ax_t1 = fig1.add_axes([0.045, y_top - 0.25, 0.91, 0.24])
                _pdf_draw_styled_table(
                    ax_t1,
                    ["Podatkovni sloj / parameter", "Izvor in status zanesljivosti"],
                    prov_rows[:9],
                    col_widths=[0.32, 0.68],
                    font_size=7.4,
                    title="1. Območje analize in izvor prostorskih podatkov",
                )

                roads_lbl_fb, svc_lbl_fb = _pdf_format_osm_distance_labels(spatial_bundle, stats)
                stat_rows = [
                    ["Nadmorska višina [m n.m.]", f"{float(stats.get('elev_min_m', 0)):.0f} – {float(stats.get('elev_max_m', 0)):.0f} m", f"Povprečje: {float(stats.get('elev_mean_m', 0)):.0f} m"],
                    ["Naklon terena [°]", f"Povprečje: {float(stats.get('slope_mean_deg', 0)):.1f}°", "Izračun iz DMR (D96/TM)"],
                    ["Indeks osončenosti [0–100]", f"Povprečje: {float(stats.get('solar_mean', 0)):.1f} / 100", "Prilagojeno za ~46° N (J/JV/JZ)"],
                    ["Vegetacija (NDVI) in raba tal", f"NDVI: {float(stats.get('ndvi_mean', 0)):.2f}", f"Gozd: {float(stats.get('forest_pct', 0)):.1f} % · Pozidano: {float(stats.get('builtup_pct', 0)):.1f} %"],
                    ["Prometna in storitvena dostopnost", roads_lbl_fb, svc_lbl_fb],
                ]
                ax_t2 = fig1.add_axes([0.045, y_top - 0.44, 0.91, 0.17])
                _pdf_draw_styled_table(
                    ax_t2,
                    ["Prostorski dejavnik", "Glavna metrika", "Dodatni kazalnik"],
                    stat_rows,
                    col_widths=[0.34, 0.30, 0.36],
                    font_size=7.4,
                    title="2. Povzetek izračunanih prostorskih dejavnikov",
                )

                ax_m1 = fig1.add_axes([0.08, 0.075, 0.80, 0.30])
                dem_da = rasters.get("elevation_m")
                if dem_da is not None:
                    arr_dem = _pdf_downsample_2d(np.asarray(dem_da.values, dtype=np.float32))
                    im = ax_m1.imshow(arr_dem, extent=extent_km, cmap="terrain", origin="upper", aspect="equal")
                    cbar = fig1.colorbar(im, ax=ax_m1, fraction=0.036, pad=0.02)
                    cbar.set_label("Nadmorska višina [m n.m.]", fontsize=7.5)
                    cbar.ax.tick_params(labelsize=7.0)
                    ax_m1.set_title("Karta 1: Digitalni model reliefa (DMR) v D96/TM", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                    ax_m1.set_xlabel("D96/TM E [km]", fontsize=7.5)
                    ax_m1.set_ylabel("D96/TM N [km]", fontsize=7.5)
                    ax_m1.tick_params(labelsize=7.0)
                    ax_m1.grid(True, linestyle="--", alpha=0.35, color="#475569")
                else:
                    ax_m1.axis("off")
                    ax_m1.text(0.5, 0.5, "Rasterski sloj DMR ni na voljo.", ha="center", va="center", color="#64748B")

                pdf.savefig(fig1, dpi=180)
            finally:
                plt.close(fig1)

            if has_p2:
                cur_page += 1
                fig2 = plt.figure(figsize=a4_size, facecolor="#FFFFFF")
                try:
                    _pdf_add_header_footer(
                        fig2,
                        title="Presoja dopustnosti gradnje in večkriterijska analiza (MCDA)",
                        subtitle=hdr_sub,
                        page_num=cur_page,
                        total_pages=total_pages,
                    )
                    if isinstance(eff_perm, dict):
                        pm = eff_perm.get("metrics") or {}
                        reg_rows: list[list[str]] = [
                            ["ZELENA (Dopustno)", f"{float(pm.get('zelena_ha', 0)):.1f} ha ({float(pm.get('zelena_pct', 0)):.1f} %)", "Vstopa v MCDA", f"Tip {eff_perm.get('building_typology', 'A')}"],
                            ["RUMENA (Pogojno / soglasja)", f"{float(pm.get('rumena_ha', 0)):.1f} ha ({float(pm.get('rumena_pct', 0)):.1f} %)", "Potrebne preveritve", "Izključeno v Načinu 1"],
                            ["RDEČA (Prepoved / nedopustno)", f"{float(pm.get('rdeca_ha', 0)):.1f} ha ({float(pm.get('rdeca_pct', 0)):.1f} %)", "Pravno/prostorsko izklj.", "OPN / nevarnosti"],
                            ["SIVA (Manjkajoči podatki)", f"{float(pm.get('siva_ha', 0)):.1f} ha ({float(pm.get('siva_pct', 0)):.1f} %)", "Ni mogoče presoditi", "Manjkajoči sloji"],
                        ]
                        for r in (eff_perm.get("regime_summary") or [])[:6]:
                            reg_rows.append([
                                str(r.get("regime_sl", "—")),
                                f"{float(r.get('area_ha', 0.0)):.1f} ha",
                                str(r.get("legal_status", "missing_data")),
                                str(r.get("source", "—")),
                            ])
                        ax_reg = fig2.add_axes([0.045, 0.65, 0.91, 0.25])
                        _pdf_draw_styled_table(
                            ax_reg,
                            ["Kategorija / pravni režim", "Površina", "Status", "Vir / opomba"],
                            reg_rows[:10],
                            col_widths=[0.30, 0.22, 0.23, 0.25],
                            font_size=6.9,
                            title="3. Presoja dopustnosti gradnje in preverjeni pravni režimi",
                        )

                    if mcda_result:
                        s_mc = mcda_result.get("summary") or {}
                        wpct = mcda_result.get("weights_pct") or {}
                        w_txt = ", ".join(f"{k}: {v:.0f}%" for k, v in wpct.items())
                        sens_txt = ""
                        if isinstance(sensitivity_result, dict) and sensitivity_result.get("n_scenarios"):
                            sens_txt = (
                                f" · Občutljivost ({sensitivity_result.get('n_scenarios')} scen.): "
                                f"stabilnost #1 = {float(sensitivity_result.get('top1_stability_pct', 0)):.1f} %"
                            )
                        fig2.text(
                            0.045, 0.625,
                            f"MCDA povzetek: Razred 5 = {s_mc.get('class5_ha', 0):.1f} ha ({s_mc.get('class5_pct', 0):.1f} %) · "
                            f"Razred 4 = {s_mc.get('class4_ha', 0):.1f} ha · Izključeno = {s_mc.get('excluded_ha', 0):.1f} ha{sens_txt}",
                            fontsize=7.3, color="#0F172A", fontweight="bold",
                        )
                        if w_txt:
                            fig2.text(0.045, 0.607, f"Uteži: {w_txt}", fontsize=7.0, color="#475569")

                        c_rows = []
                        for c in (mcda_result.get("candidate_sites") or [])[:5]:
                            c_rows.append([
                                f"#{c['rank']}",
                                str(c.get("location_hint") or c.get("label") or "—"),
                                f"{float(c.get('area_ha', 0)):.2f} ha",
                                f"{float(c.get('mean_score', 0)):.1f}/100",
                                f"{c.get('mean_slope_deg', '—')}°",
                                f"{c.get('mean_solar_index', '—')}/100",
                            ])
                        ax_cand = fig2.add_axes([0.045, 0.425, 0.91, 0.17])
                        _pdf_draw_styled_table(
                            ax_cand,
                            ["Rang", "Lokacija", "Površina", "Ocena", "Naklon", "Sonce"],
                            c_rows if c_rows else [["—", "Ni ustreznih kandidatnih območij za izbrane pogoje", "0.00 ha", "—", "—", "—"]],
                            col_widths=[0.08, 0.36, 0.14, 0.14, 0.14, 0.14],
                            font_size=7.2,
                            title="4. Najboljša kandidatna območja (Top 5 MCDA)",
                        )

                    ax_m2 = fig2.add_axes([0.08, 0.065, 0.80, 0.32])
                    plotted_m2 = False
                    if mcda_result and mcda_result.get("suitability_score") is not None:
                        arr_sc = _pdf_downsample_2d(np.asarray(mcda_result["suitability_score"], dtype=np.float32))
                        im2 = ax_m2.imshow(arr_sc, extent=extent_km, cmap="YlGn", vmin=0.0, vmax=100.0, origin="upper", aspect="equal")
                        cb2 = fig2.colorbar(im2, ax=ax_m2, fraction=0.036, pad=0.02)
                        cb2.set_label("Ocena primernosti MCDA [0–100]", fontsize=7.5)
                        cb2.ax.tick_params(labelsize=7.0)
                        for c in (mcda_result.get("candidate_sites") or [])[:5]:
                            ce, cn = c.get("centroid_d96", (None, None))
                            if ce is not None and cn is not None:
                                ax_m2.scatter([ce / 1000.0], [cn / 1000.0], s=65, facecolor="#0F766E", edgecolor="#FFFFFF", linewidth=1.2, zorder=5)
                                ax_m2.text(ce / 1000.0, cn / 1000.0, str(c["rank"]), color="#FFFFFF", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=6)
                        ax_m2.set_title("Karta 2: Večkriterijska primernost prostora (MCDA) in Top 5 lokacij", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                        plotted_m2 = True
                    elif isinstance(eff_perm, dict) and eff_perm.get("permissibility_class") is not None:
                        pgrid = _pdf_downsample_2d(np.asarray(eff_perm["permissibility_class"], dtype=np.uint8))
                        cmap_p = mcolors.ListedColormap(["#FFFFFF", "#16A34A", "#EAB308", "#DC2626", "#94A3B8"])
                        ax_m2.imshow(pgrid, extent=extent_km, cmap=cmap_p, vmin=0, vmax=4, origin="upper", aspect="equal")
                        ax_m2.set_title("Karta 2: Dopustnost stanovanjske gradnje (ZELENA/RUMENA/RDEČA/SIVA)", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                        plotted_m2 = True

                    if plotted_m2:
                        ax_m2.set_xlabel("D96/TM E [km]", fontsize=7.5)
                        ax_m2.set_ylabel("D96/TM N [km]", fontsize=7.5)
                        ax_m2.tick_params(labelsize=7.0)
                        ax_m2.grid(True, linestyle="--", alpha=0.35, color="#475569")
                    else:
                        ax_m2.axis("off")

                    pdf.savefig(fig2, dpi=180)
                finally:
                    plt.close(fig2)

            if has_p3 and opn_result is not None:
                cur_page += 1
                fig3 = plt.figure(figsize=a4_size, facecolor="#FFFFFF")
                try:
                    _pdf_add_header_footer(
                        fig3,
                        title="Primerjava z občinskim prostorskim načrtom (OPN)",
                        subtitle=hdr_sub,
                        page_num=cur_page,
                        total_pages=total_pages,
                    )
                    m_opn = opn_result.get("metrics") or {}
                    opn_rows = [
                        ["Vir OPN", str(opn_result.get("opn_source_label", "—")), f"Stolpec: {opn_result.get('nrp_column', '—')}"],
                        ["Skladno (OPN + Model)", f"{float(m_opn.get('concordant_ha', 0)):.1f} ha", f"Potrjenost OPN: {float(m_opn.get('opn_validated_pct', 0)):.1f} %"],
                        ["Neizkoriščen potencial (zunaj OPN)", f"{float(m_opn.get('potential_ha', 0)):.1f} ha", "Primerna zemljišča izven stan. OPN"],
                        ["Konflikt / odstopanje (v OPN)", f"{float(m_opn.get('conflict_ha', 0)):.1f} ha", "Omejitve ali nizka primernost"],
                        ["Indeks prekrivanja (IoU / Jaccard)", f"{float(m_opn.get('jaccard_iou_pct', 0)):.1f} %", "Usklajenost modela in OPN"],
                    ]
                    ax_ot = fig3.add_axes([0.045, 0.70, 0.91, 0.20])
                    _pdf_draw_styled_table(
                        ax_ot,
                        ["Kazalnik skladnosti z OPN", "Vrednost", "Pojasnilo"],
                        opn_rows,
                        col_widths=[0.36, 0.26, 0.38],
                        font_size=7.4,
                        title="5. Matrika skladnosti z OPN in indeks IoU",
                    )

                    ax_om = fig3.add_axes([0.08, 0.30, 0.80, 0.35])
                    cgrid = opn_result.get("concordance_grid")
                    if cgrid is not None:
                        c_ds = _pdf_downsample_2d(np.asarray(cgrid, dtype=np.uint8))
                        cmap_c = mcolors.ListedColormap(["#F8FAFC", "#16A34A", "#2563EB", "#DC2626", "#E2E8F0"])
                        ax_om.imshow(c_ds, extent=extent_km, cmap=cmap_c, vmin=0, vmax=4, origin="upper", aspect="equal")
                        patches_c = [
                            mpatches.Patch(color="#16A34A", label="Skladno (OPN + Model)"),
                            mpatches.Patch(color="#2563EB", label="Neizkoriščen potencial"),
                            mpatches.Patch(color="#DC2626", label="Konflikt / odstopanje"),
                            mpatches.Patch(color="#E2E8F0", label="Ostalo"),
                        ]
                        ax_om.legend(handles=patches_c, loc="lower right", fontsize=6.8, framealpha=0.92)
                        ax_om.set_title("Karta 3: Prostorska skladnost modela z OPN (D96/TM)", fontsize=9.0, fontweight="bold", color="#0F172A", loc="left")
                        ax_om.set_xlabel("D96/TM E [km]", fontsize=7.5)
                        ax_om.set_ylabel("D96/TM N [km]", fontsize=7.5)
                        ax_om.tick_params(labelsize=7.0)
                        ax_om.grid(True, linestyle="--", alpha=0.35, color="#475569")
                    else:
                        ax_om.axis("off")

                    causes = [c for c in (opn_result.get("conflict_causes") or []) if float(c.get("area_ha", 0)) > 0][:6]
                    ax_cb = fig3.add_axes([0.24, 0.075, 0.70, 0.16])
                    if causes:
                        lbls = [textwrap.fill(str(c.get("vzrok", "—")), width=26) for c in causes][::-1]
                        vals = [float(c.get("area_ha", 0.0)) for c in causes][::-1]
                        ax_cb.barh(lbls, vals, color="#DC2626", alpha=0.82)
                        ax_cb.set_xlabel("Površina konflikta [ha]", fontsize=7.5)
                        ax_cb.set_title("Glavni vzroki konfliktov znotraj stanovanjskih površin OPN", fontsize=8.5, fontweight="bold", loc="left")
                        ax_cb.tick_params(labelsize=7.0)
                        ax_cb.grid(True, axis="x", linestyle="--", alpha=0.35)
                    else:
                        ax_cb.axis("off")
                        ax_cb.text(0.0, 0.5, "Ni zaznanih izrazitih konfliktov znotraj stanovanjskih površin OPN.", fontsize=8.0, color="#475569")

                    pdf.savefig(fig3, dpi=180)
                finally:
                    plt.close(fig3)

            if has_p4 and model_3d_gen is not None and model_3d_eval is not None:
                cur_page += 1
                fig4 = plt.figure(figsize=a4_size, facecolor="#FFFFFF")
                try:
                    _pdf_add_header_footer(
                        fig4,
                        title=f"3D zasnova stanovanjskega naselja ({lod_level}) in interoperabilnost",
                        subtitle=hdr_sub,
                        page_num=cur_page,
                        total_pages=total_pages,
                    )
                    m3_rows: list[list[str]] = []
                    for ck in ("A", "B", "C"):
                        ev = (model_3d_eval.get("evaluations") or {}).get(ck)
                        if not ev:
                            continue
                        m3_rows.append([
                            str(ev.get("name_sl", ck)),
                            f"{ev.get('n_units', 0)} ({ev.get('target_units', 0)})",
                            str(ev.get("total_parking_spaces", 0)),
                            f"{float(ev.get('fz', 0)):.2f} / {float(ev.get('fi', 0)):.2f}",
                            f"{float(ev.get('fzp_pct', 0)):.0f} %",
                            f"{float(ev.get('cut_m3', 0)):.0f} / {float(ev.get('fill_m3', 0)):.0f}",
                            f"{float(ev.get('daily_sun_hours', 0)):.1f} h",
                            f"{float(ev.get('composite_score', 0)):.1f}",
                        ])
                    ax_m3t = fig4.add_axes([0.045, 0.72, 0.91, 0.18])
                    _pdf_draw_styled_table(
                        ax_m3t,
                        ["Zasnova", "Stan. (cilj)", "PM", "FZ / FI", "FZP", "Izkop/Nasip [m³]", "Sonce", "Ocena"],
                        m3_rows,
                        col_widths=[0.22, 0.11, 0.06, 0.12, 0.08, 0.21, 0.10, 0.10],
                        font_size=7.0,
                        title=f"6. Primerjava 3D urbanističnih zasnov ({model_3d_gen.get('site_label', '—')}, {float(model_3d_gen.get('site_area_ha', 0)):.2f} ha)",
                    )

                    tc_rows: list[list[str]] = []
                    if topology_report:
                        tc_rows.append([
                            "Topološka kontrola (5 pravil)",
                            f"{topology_report.get('valid_count', 0)} / {topology_report.get('total_buildings', 0)} stavb ({float(topology_report.get('pass_rate_pct', 0)):.1f} %)",
                        ])
                        for rinfo in (topology_report.get("rule_summary") or {}).values():
                            st_t = "Skladno" if rinfo.get("passed") else f"Napake: {rinfo.get('fail_count', 0)}"
                            tc_rows.append([str(rinfo.get("label_sl", "—")), st_t])
                    if cityjson_validation:
                        cj_st = "Veljaven CityJSON v2.0" if cityjson_validation.get("is_valid") else "Opozorila pri validaciji"
                        tc_rows.append([
                            "CityJSON v2.0 (EPSG:3794)",
                            f"{cj_st} · {cityjson_validation.get('n_buildings', 0)} stavb · {cityjson_validation.get('n_vertices', 0)} oglišč · {cityjson_validation.get('n_semantic_surfaces', 0)} ploskev (LoD {cityjson_validation.get('lod', lod_level)})",
                        ])
                    ax_tct = fig4.add_axes([0.045, 0.47, 0.91, 0.22])
                    _pdf_draw_styled_table(
                        ax_tct,
                        ["Kontrola / standard", "Rezultat preverjanja"],
                        tc_rows if tc_rows else [["Topologija / CityJSON", "Ni bilo pognano v tej seji."]],
                        col_widths=[0.36, 0.64],
                        font_size=7.1,
                        title="7. Topološka kontrola (5 pravil) in standard CityJSON v2.0",
                    )

                    ax_ch1 = fig4.add_axes([0.08, 0.085, 0.39, 0.32])
                    ax_ch2 = fig4.add_axes([0.55, 0.085, 0.40, 0.32])
                    rec_key = model_3d_eval.get("recommended_key") or "A"
                    rec_ev = (model_3d_eval.get("evaluations") or {}).get(rec_key) or next(iter((model_3d_eval.get("evaluations") or {}).values()), {})
                    hourly = rec_ev.get("hourly_solar_curve") or []
                    if hourly:
                        hrs = [float(h.get("hour", 0)) for h in hourly]
                        pcts = [float(h.get("unshaded_pct", 0)) for h in hourly]
                        ax_ch1.fill_between(hrs, pcts, color="#F59E0B", alpha=0.28)
                        ax_ch1.plot(hrs, pcts, color="#D97706", linewidth=2.0, marker="o", markersize=3.5)
                        ax_ch1.set_ylim(0, 105)
                        ax_ch1.set_xlabel("Ura dneva", fontsize=7.5)
                        ax_ch1.set_ylabel("Neosenčenost [%]", fontsize=7.5)
                        ax_ch1.set_title(f"Urna osončenost (Zasnova {rec_key})", fontsize=8.5, fontweight="bold", loc="left")
                        ax_ch1.tick_params(labelsize=7.0)
                        ax_ch1.grid(True, linestyle="--", alpha=0.35)
                    else:
                        ax_ch1.axis("off")

                    if benchmark_result and benchmark_result.get("records"):
                        recs = benchmark_result["records"]
                        x_lbls = [f"#{r['rank_2d']}" for r in recs]
                        x_pos = np.arange(len(recs))
                        s2d = [float(r.get("mcda_score_2d", 0)) for r in recs]
                        s3d = [float(r.get("score_3d", 0)) for r in recs]
                        ax_ch2.bar(x_pos - 0.18, s2d, width=0.34, label="2D MCDA", color="#64748B")
                        ax_ch2.bar(x_pos + 0.18, s3d, width=0.34, label="3D Ocena", color="#0F766E")
                        ax_ch2.set_xticks(x_pos)
                        ax_ch2.set_xticklabels(x_lbls, fontsize=7.5)
                        ax_ch2.set_ylim(0, 105)
                        ax_ch2.set_ylabel("Ocena [0–100]", fontsize=7.5)
                        ax_ch2.set_title("2D MCDA vs. 3D ocena (Top 5)", fontsize=8.5, fontweight="bold", loc="left")
                        ax_ch2.legend(fontsize=7.0)
                        ax_ch2.grid(True, axis="y", linestyle="--", alpha=0.35)
                    else:
                        cks = [k for k in ("A", "B", "C") if k in (model_3d_eval.get("evaluations") or {})]
                        x_pos = np.arange(len(cks))
                        cuts = [float(model_3d_eval["evaluations"][k].get("cut_m3", 0)) for k in cks]
                        fills = [float(model_3d_eval["evaluations"][k].get("fill_m3", 0)) for k in cks]
                        ax_ch2.bar(x_pos - 0.18, cuts, width=0.34, label="Izkop [m³]", color="#DC2626", alpha=0.82)
                        ax_ch2.bar(x_pos + 0.18, fills, width=0.34, label="Nasip [m³]", color="#2563EB", alpha=0.82)
                        ax_ch2.set_xticks(x_pos)
                        ax_ch2.set_xticklabels([f"Zasnova {k}" for k in cks], fontsize=7.5)
                        ax_ch2.set_ylabel("Volumen [m³]", fontsize=7.5)
                        ax_ch2.set_title("Bilanca zemeljskih del (Izkop vs. Nasip)", fontsize=8.5, fontweight="bold", loc="left")
                        ax_ch2.legend(fontsize=7.0)
                        ax_ch2.grid(True, axis="y", linestyle="--", alpha=0.35)

                    pdf.savefig(fig4, dpi=180)
                finally:
                    plt.close(fig4)

            if has_p5 and compliance_audit is not None:
                cur_page += 1
                fig5 = plt.figure(figsize=a4_size, facecolor="#FFFFFF")
                try:
                    _pdf_add_header_footer(
                        fig5,
                        title="Preveritev skladnosti 3D zasnove s prostorskimi pogoji (PIP)",
                        subtitle=hdr_sub,
                        page_num=cur_page,
                        total_pages=total_pages,
                    )
                    fig5.text(
                        0.045, 0.89,
                        f"Skupna presoja: {compliance_audit.get('overall_status', '—')}  ·  "
                        f"Izpolnjeno: {compliance_audit.get('pass_count', 0)}  ·  "
                        f"Pogojno: {compliance_audit.get('conditional_count', 0)}  ·  "
                        f"Neizpolnjeno: {compliance_audit.get('fail_count', 0)}  ·  "
                        f"Ni bilo mogoče preveriti: {compliance_audit.get('unverified_count', 0)}",
                        fontsize=8.0, fontweight="bold", color="#0F172A",
                    )
                    ca_rows = [
                        [
                            str(r.get("Preverjeni pogoj", "—")),
                            str(r.get("Predpisana vrednost", "—")),
                            str(r.get("Modelirana vrednost", "—")),
                            str(r.get("Rezultat preverjanja", "—")),
                            str(r.get("Pravni vir", "—")),
                            str(r.get("Morebitno odstopanje", "—")),
                        ]
                        for r in (compliance_audit.get("rows") or [])[:18]
                    ]
                    ax_ca = fig5.add_axes([0.045, 0.14, 0.91, 0.72])
                    _pdf_draw_styled_table(
                        ax_ca,
                        ["Preverjeni pogoj", "Predpisano", "Modelirano", "Rezultat", "Pravni vir", "Odstopanje"],
                        ca_rows,
                        col_widths=[0.20, 0.15, 0.15, 0.15, 0.17, 0.18],
                        font_size=6.7,
                        title="8. Tabela preveritve skladnosti 3D zasnove s PIP",
                    )
                    disc = str(compliance_audit.get("disclaimer_sl") or "")
                    if disc:
                        fig5.text(0.045, 0.06, disc, fontsize=7.0, color="#64748B", wrap=True)

                    pdf.savefig(fig5, dpi=180)
                finally:
                    plt.close(fig5)

    pdf_bytes = buf.getvalue()
    buf.close()
    gc.collect()
    return pdf_bytes


# ---------------------------------------------------------------------------
# 1-Page Printable Field Parcel Card PDF (A4 Portrait, UTF-8 Slovenian)
# ---------------------------------------------------------------------------
def _render_field_card_minimap_fig(
    parcel_record: dict[str, Any],
    spatial_bundle: dict[str, Any],
) -> plt.Figure:
    """Render a crisp DEM/hillshade mini-map of the parcel, placed house footprint, and driveway route."""
    poly = parcel_record["polygon_d96"]
    p3 = parcel_record.get("placement_3d") or {}
    drv = parcel_record.get("driveway_route") or {}

    minx, miny, maxx, maxy = poly.bounds
    if drv.get("status") == "ok" and drv.get("route_coords_d96"):
        rx = [p[0] for p in drv["route_coords_d96"]]
        ry = [p[1] for p in drv["route_coords_d96"]]
        minx, maxx = min(minx, min(rx)), max(maxx, max(rx))
        miny, maxy = min(miny, min(ry)), max(maxy, max(ry))

    span = max(40.0, maxx - minx, maxy - miny)
    pad = max(18.0, 0.25 * span)
    vx0, vx1 = minx - pad, maxx + pad
    vy0, vy1 = miny - pad, maxy + pad

    fig, ax = plt.subplots(figsize=(6.8, 2.55), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    # Background DEM elevation + hillshade cropped to parcel neighborhood
    mg = spatial_bundle.get("master_grid") or {}
    rasters = spatial_bundle.get("rasters") or {}
    if rasters.get("elevation_m") is not None and mg.get("bbox_3794"):
        elev_arr = np.asarray(rasters["elevation_m"].values, dtype=np.float32)
        bx0, by0, bx1, by1 = [float(v) for v in mg["bbox_3794"]]
        ax.imshow(
            elev_arr,
            extent=[bx0, bx1, by0, by1],
            origin="upper",
            cmap="terrain",
            alpha=0.55,
            interpolation="bilinear",
            zorder=1,
        )

    # Parcel polygon
    geoms = list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]
    for g in geoms:
        gx, gy = g.exterior.xy
        ax.fill(gx, gy, facecolor="#10B981", alpha=0.28, edgecolor="#065F46", linewidth=2.0, zorder=3, label="Meja parcele")

    # Placed 3D house footprint
    if p3.get("fits") and p3.get("house_poly_d96") is not None:
        hx, hy = p3["house_poly_d96"].exterior.xy
        ax.fill(hx, hy, facecolor="#F59E0B", alpha=0.88, edgecolor="#0F172A", linewidth=1.6, zorder=4, label="Predvidena hiša")

    # Least-cost driveway polyline
    if drv.get("status") == "ok" and drv.get("route_coords_d96"):
        dx = [p[0] for p in drv["route_coords_d96"]]
        dy = [p[1] for p in drv["route_coords_d96"]]
        ax.plot(dx, dy, color="#DC2626", linewidth=2.2, linestyle="--", zorder=5, label=f"Dovoz ({drv['route_length_m']:.0f} m)")
        ax.scatter([dx[0]], [dy[0]], color="#DC2626", s=26, zorder=6)

    ax.set_xlim(vx0, vx1)
    ax.set_ylim(vy0, vy1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Pregledna situacija parcele, tlorisa hiše in dovoza (D96/TM · EPSG:3794)", fontsize=8.0, fontweight="bold", color="#0F172A", pad=6)
    ax.set_xlabel("D96/TM Vzhod (E) [m]", fontsize=6.8)
    ax.set_ylabel("D96/TM Sever (N) [m]", fontsize=6.8)
    ax.tick_params(labelsize=6.2)
    ax.grid(True, linestyle=":", alpha=0.45, zorder=2)

    # Compact North Arrow (top-right)
    ax.annotate(
        "S",
        xy=(0.95, 0.92),
        xytext=(0.95, 0.72),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#0F172A",
        arrowprops={"arrowstyle": "-|>", "color": "#0F172A", "lw": 1.3},
    )

    # Deduplicated legend
    handles, labels = ax.get_legend_handles_labels()
    by_lbl = dict(zip(labels, handles))
    if by_lbl:
        ax.legend(by_lbl.values(), by_lbl.keys(), loc="lower left", fontsize=6.4, framealpha=0.9)

    fig.tight_layout(pad=0.6)
    return fig


def render_field_parcel_card_pdf(
    parcel_record: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    municipality_label: str | None = None,
) -> bytes:
    """Generate a crisp, strictly 1-page printable A4 Field Parcel Card PDF (UTF-8 Slovenian)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Flowable,
        Image as RLImage,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    from parcelna_analiza import INFORMATIVE_DISCLAIMER_SL, fmt_eur

    font_name, font_bold = _register_rl_dejavu_fonts()
    page_w, _page_h = A4
    margin_x = 13 * mm
    avail_w = page_w - 2 * margin_x

    poly = parcel_record["polygon_d96"]
    c_d96 = poly.representative_point()
    e_coord, n_coord = float(c_d96.x), float(c_d96.y)
    to_wgs = Transformer.from_crs(EPSG_D96TM, CRS_WGS84, always_xy=True).transform
    lon, lat = to_wgs(e_coord, n_coord)
    gmaps_url = f"https://maps.google.com/?q={lat:.6f},{lon:.6f}"

    muni = str(municipality_label or (spatial_bundle.get("master_grid") or {}).get("municipality_label") or "Slovenija")
    p_name = str(parcel_record.get("name") or "Izbrana parcela")
    today_s = date.today().strftime("%d. %m. %Y")

    # Styles
    title_st = ParagraphStyle("fc_title", fontName=font_bold, fontSize=12.5, leading=15, textColor=colors.HexColor("#FFFFFF"))
    sub_st = ParagraphStyle("fc_sub", fontName=font_name, fontSize=7.8, leading=10.5, textColor=colors.HexColor("#E2E8F0"))
    sec_st = ParagraphStyle("fc_sec", fontName=font_bold, fontSize=9.0, leading=11.5, textColor=colors.HexColor("#0F766E"), spaceBefore=4, spaceAfter=2)
    cell_st = ParagraphStyle("fc_cell", fontName=font_name, fontSize=7.4, leading=9.6, textColor=colors.HexColor("#0F172A"))
    cell_b_st = ParagraphStyle("fc_cell_b", fontName=font_bold, fontSize=7.4, leading=9.6, textColor=colors.HexColor("#0F172A"))
    chk_st = ParagraphStyle("fc_chk", fontName=font_name, fontSize=7.5, leading=10.2, textColor=colors.HexColor("#1E293B"))
    foot_st = ParagraphStyle("fc_foot", fontName=font_name, fontSize=6.4, leading=8.4, textColor=colors.HexColor("#64748B"))

    story: list[Any] = []

    # 1. Header Banner (with optional QR code if qrcode package is installed)
    hdr_left = Paragraph(
        f"<b>TERENSKA KARTICA PARCELE: {html.escape(p_name)}</b><br/>"
        f"<font size='8'>Občina: {html.escape(muni)}  ·  Datum: {today_s}</font><br/>"
        f"<font size='7.6'>D96/TM (EPSG:3794): E = {e_coord:,.1f} m, N = {n_coord:,.1f} m  |  "
        f"WGS84: φ = {lat:.5f}° N, λ = {lon:.5f}° E</font><br/>"
        f"<font size='7.2'>Google Maps: {html.escape(gmaps_url)}</font>",
        title_st,
    )
    qr_flowable: Any = None
    try:
        import qrcode  # type: ignore[import-untyped]

        qr_img = qrcode.make(gmaps_url)
        qbuf = io.BytesIO()
        qr_img.save(qbuf, format="PNG")
        qbuf.seek(0)
        qr_flowable = RLImage(qbuf, width=18 * mm, height=18 * mm)
    except Exception:
        qr_flowable = Paragraph(f"<b>Navigacija</b><br/>{lat:.5f}<br/>{lon:.5f}", sub_st)

    hdr_tbl = Table([[hdr_left, qr_flowable]], colWidths=[avail_w - 22 * mm, 22 * mm])
    hdr_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F766E")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 0), (1, 0), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(hdr_tbl)
    story.append(Spacer(1, 5))

    # 2. Compact Mini-Map
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        fig_mm = _render_field_card_minimap_fig(parcel_record, spatial_bundle)
        try:
            story.append(_fig_to_rl_image(fig_mm, width_pt=avail_w * 0.98, dpi=180))
        finally:
            plt.close(fig_mm)
    story.append(Spacer(1, 5))

    # 3. Key Metrics Strip (2-row wrapped table)
    p3 = parcel_record.get("placement_3d") or {}
    c3_b = (parcel_record.get("cost_3d") or {}).get("base") or {}
    sol_st = p3.get("solstice") or {}
    vw = p3.get("viewshed") or {}
    drv = parcel_record.get("driveway_route") or {}

    area_s = f"{float(parcel_record.get('total_area_m2', 0)):,.0f} m²".replace(",", ".")
    usab_s = f"{float(parcel_record.get('usable_area_m2', 0)):,.0f} m²".replace(",", ".")
    slope_s = f"{parcel_record['mean_slope_deg']:.1f}°" if parcel_record.get("mean_slope_deg") is not None else "Neznano"
    sol_s = (
        f"{sol_st['winter_sun_hours']:.1f} h / {sol_st['summer_sun_hours']:.1f} h"
        if (sol_st.get("winter_sun_hours") is not None and sol_st.get("summer_sun_hours") is not None)
        else "Neznano"
    )
    vw_s = (
        f"{vw['odprt_razgled_pct']:.0f} % ({vw.get('dominant_vista_sl', '—')})"
        if vw.get("odprt_razgled_pct") is not None
        else "Neznano"
    )
    opn_s = str(parcel_record.get("permissibility_label_sl") or "Neznano")
    cost_s = fmt_eur(c3_b.get("total_cost_eur"))
    drv_s = f"{drv['route_length_m']:.0f} m (maks. {drv['max_slope_pct']:.1f} %)" if drv.get("status") == "ok" else "Neznano"

    story.append(Paragraph("Ključni prostorski in finančni kazalniki", sec_st))
    m_rows = [
        [
            Paragraph("<b>Površina</b>", cell_b_st),
            Paragraph("<b>Uporabna povr.</b>", cell_b_st),
            Paragraph("<b>Povp. naklon</b>", cell_b_st),
            Paragraph("<b>Zimsko / Poletno sonce</b>", cell_b_st),
        ],
        [
            Paragraph(html.escape(area_s), cell_st),
            Paragraph(html.escape(usab_s), cell_st),
            Paragraph(html.escape(slope_s), cell_st),
            Paragraph(html.escape(sol_s), cell_st),
        ],
        [
            Paragraph("<b>Odprt razgled (>150 m)</b>", cell_b_st),
            Paragraph("<b>Dopustnost OPN</b>", cell_b_st),
            Paragraph("<b>Dovozna pot (DMR)</b>", cell_b_st),
            Paragraph("<b>Skupni ocenjeni stroški</b>", cell_b_st),
        ],
        [
            Paragraph(html.escape(vw_s), cell_st),
            Paragraph(html.escape(opn_s), cell_st),
            Paragraph(html.escape(drv_s), cell_st),
            Paragraph(html.escape(cost_s), cell_st),
        ],
    ]
    m_tbl = Table(m_rows, colWidths=[avail_w * 0.25] * 4)
    m_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(m_tbl)
    story.append(Spacer(1, 5))

    # 4. Field Visit Checklist with checkboxes ☐
    story.append(Paragraph("Seznam za ogled na terenu (označite pri ogledu)", sec_st))
    chk_left = [
        "☐ Dostop do javne ceste: širina, preglednost, dejanska služnost v ZK",
        "☐ Mejaški znaki: vidni mejniki na terenu, ujemanje s katastrom (GURS KN)",
        "☐ Komunalni priključki: oddaljenost vodovoda, elektrike, kanalizacije, optike",
        "☐ Sonce in lokalne ovire: visoka drevesa, sosednji zidovi, daljnovodi",
    ]
    chk_right = [
        "☐ Sosednje stavbe in hrup: prometnica, obrt/kmetija, dejanska zasebnost",
        "☐ Vlažnost in odvodnjavanje: stoječa voda, hudourniki, znaki plazenja",
        "☐ Vprašanja za prodajalca: lastništvo, plombe/bremena, cena, rok prevzema",
        "☐ Vprašanja za občino: lokacijska informacija, tekstualni PIP, komunalni prisp.",
    ]
    chk_rows = [[Paragraph(html.escape(l_t), chk_st), Paragraph(html.escape(r_t), chk_st)] for l_t, r_t in zip(chk_left, chk_right)]
    chk_tbl = Table(chk_rows, colWidths=[avail_w * 0.50, avail_w * 0.50])
    chk_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                ("LINEBEFORE", (1, 0), (1, -1), 0.4, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(chk_tbl)
    story.append(Spacer(1, 6))

    # 5. Lined Handwriting Box: "Zapiski z ogleda"
    story.append(Paragraph("Zapiski z ogleda (papir / tablica S-Pen)", sec_st))

    class _LinedNotesBox(Flowable):
        def __init__(self, width: float, height: float, n_lines: int = 7) -> None:
            super().__init__()
            self.width = width
            self.height = height
            self.n_lines = n_lines

        def draw(self) -> None:
            c = self.canv
            c.saveState()
            c.setStrokeColor(colors.HexColor("#94A3B8"))
            c.setFillColor(colors.HexColor("#FFFFFF"))
            c.setLineWidth(0.7)
            c.roundRect(0, 0, self.width, self.height, 4, stroke=1, fill=1)
            c.setStrokeColor(colors.HexColor("#CBD5E1"))
            c.setLineWidth(0.45)
            step_y = self.height / float(self.n_lines + 1)
            for i in range(1, self.n_lines + 1):
                y = self.height - i * step_y
                c.line(8, y, self.width - 8, y)
            c.restoreState()

    story.append(_LinedNotesBox(avail_w, 132.0, n_lines=7))
    story.append(Spacer(1, 5))

    # 6. Compact Disclaimer Footer
    story.append(Paragraph(f"<b>Omejitev odgovornosti:</b> {html.escape(INFORMATIVE_DISCLAIMER_SL)}", foot_st))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=11 * mm,
        bottomMargin=10 * mm,
        title=f"GeoNaselje 3D — Terenska kartica parcele ({p_name})",
        author="GeoNaselje 3D",
    )
    doc.build(story)
    pdf_out = buf.getvalue()
    buf.close()
    gc.collect()
    return pdf_out


def render_cadastral_top5_pdf(
    final_report: dict[str, Any],
    spatial_bundle: dict[str, Any],
    *,
    cadastral_analysis: dict[str, Any] | None = None,
    cluster_res: dict[str, Any] | None = None,
    municipality_label: str | None = None,
) -> bytes:
    """Generate a crisp A4-landscape PDF report of the Top-5 real cadastral parcels (UTF-8 Slovenian, wrapped tables)."""
    import pandas as pd
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font_name, font_bold = _register_rl_dejavu_fonts()
    page_w, _page_h = landscape(A4)
    margin_x = 11 * mm
    avail_w = page_w - 2 * margin_x

    muni = str(municipality_label or (spatial_bundle.get("master_grid") or {}).get("municipality_label") or "Slovenija")
    today_s = date.today().strftime("%d. %m. %Y")
    disclaimer = str(final_report.get("disclaimer_sl") or "")

    title_st = ParagraphStyle("ct5_title", fontName=font_bold, fontSize=12.5, leading=15.5, textColor=colors.HexColor("#FFFFFF"))
    sec_st = ParagraphStyle("ct5_sec", fontName=font_bold, fontSize=9.5, leading=12, textColor=colors.HexColor("#0F766E"), spaceBefore=6, spaceAfter=3)
    body_st = ParagraphStyle("ct5_body", fontName=font_name, fontSize=7.8, leading=10.5, textColor=colors.HexColor("#0F172A"))
    warn_st = ParagraphStyle("ct5_warn", fontName=font_name, fontSize=7.4, leading=10.0, textColor=colors.HexColor("#7C2D12"))
    th_st = ParagraphStyle("ct5_th", fontName=font_bold, fontSize=6.7, leading=8.5, textColor=colors.HexColor("#FFFFFF"))
    td_st = ParagraphStyle("ct5_td", fontName=font_name, fontSize=6.6, leading=8.4, textColor=colors.HexColor("#0F172A"))

    story: list[Any] = []

    # 1. Banner Header
    hdr_p = Paragraph(
        f"<b>GEONASELJE 3D — POROČILO DEJANSKIH KATASTRSKIH PARCEL (TOP 5)</b><br/>"
        f"<font size='8'>Občina: {html.escape(muni)}  ·  Datum: {today_s}  ·  Koordinatni sistem: D96/TM (EPSG:3794)</font>",
        title_st,
    )
    hdr_tbl = Table([[hdr_p]], colWidths=[avail_w])
    hdr_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F766E")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(hdr_tbl)
    story.append(Spacer(1, 6))

    # 2. Top-5 Comparison Table (13 wrapped columns)
    story.append(Paragraph("1. Primerjalna tabela najprimernejših dejanskih parcel (do Top 5)", sec_st))
    if final_report.get("fewer_than_5_note_sl"):
        clean_note = str(final_report["fewer_than_5_note_sl"]).replace("**", "")
        story.append(Paragraph(html.escape(clean_note), warn_st))
        story.append(Spacer(1, 3))

    tdf = final_report.get("table_df")
    if tdf is not None and not tdf.empty:
        cols = list(tdf.columns)
        # Proportional widths summing to 1.0 for the 13 columns
        weights_map = {
            "Uvrstitev": 0.045,
            "Parcelna št. in K.O.": 0.115,
            "Površina": 0.062,
            "Uporabna površina": 0.082,
            "Skladnost z OPN": 0.085,
            "Naklon": 0.048,
            "Osončenost": 0.085,
            "Dostopnost": 0.105,
            "Možnost umestitve hiše": 0.105,
            "Ocenjeni stroški": 0.108,
            "2D-ocena": 0.050,
            "3D-ocena": 0.050,
            "Sprememba uvrstitve": 0.060,
        }
        raw_w = [weights_map.get(c, 1.0 / max(1, len(cols))) for c in cols]
        sum_w = sum(raw_w) or 1.0
        col_widths = [avail_w * (w / sum_w) for w in raw_w]

        tbl_data = [[Paragraph(html.escape(str(c)), th_st) for c in cols]]
        for _, row in tdf.iterrows():
            tbl_data.append(
                [
                    Paragraph(
                        html.escape("—" if (pd.isna(row[c]) or row[c] is None) else str(row[c])),
                        td_st,
                    )
                    for c in cols
                ]
            )
        tbl = Table(tbl_data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(tbl)
    else:
        story.append(Paragraph("Nobena parcela ne izpolnjuje vseh pogojev za uvrstitev v tabelo primernih parcel.", body_st))

    # 3. Slovenian Justifications
    justs = final_report.get("justifications") or []
    if justs:
        story.append(Spacer(1, 5))
        story.append(Paragraph("2. Strokovna utemeljitev izbranih parcel", sec_st))
        for j in justs:
            txt = str(j.get("text_sl") or "").replace("**", "")
            story.append(Paragraph(f"<b>#{j.get('rank')}</b> — {html.escape(txt)}", body_st))
            story.append(Spacer(1, 2))

    # 4. Excluded Parcels Summary
    excl = final_report.get("excluded_summary") or []
    if excl:
        story.append(Spacer(1, 4))
        story.append(Paragraph("3. Razlogi izključitve preostalih analiziranih parcel", sec_st))
        for e in excl[:10]:
            story.append(
                Paragraph(
                    f"• <b>{html.escape(str(e.get('parcel_label') or '—'))}</b> "
                    f"[{html.escape(str(e.get('legal_class') or '—'))}]: {html.escape(str(e.get('reason_sl') or '—'))}",
                    body_st,
                )
            )

    # 5. Optional Settlement Clustering Summary
    if cluster_res and cluster_res.get("status") == "ok" and cluster_res.get("summary_df") is not None and not cluster_res["summary_df"].empty:
        story.append(Spacer(1, 5))
        story.append(Paragraph("4. Razvojni sklopi sosednjih parcel (stanovanjsko naselje — Zasnova A / B / C)", sec_st))
        cdf = cluster_res["summary_df"]
        ccols = list(cdf.columns)[:9]
        cw = [avail_w / len(ccols)] * len(ccols)
        cdata = [[Paragraph(html.escape(str(c)), th_st) for c in ccols]]
        for _, crow in cdf.iterrows():
            cdata.append([Paragraph(html.escape("—" if pd.isna(crow[c]) else str(crow[c])), td_st) for c in ccols])
        ctbl = Table(cdata, colWidths=cw, repeatRows=1)
        ctbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F0FDFA")]),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(ctbl)
        if cluster_res.get("legal_note_sl"):
            story.append(Spacer(1, 2))
            story.append(Paragraph(html.escape(str(cluster_res["legal_note_sl"])), warn_st))

    # 6. Missing regimes & Mandatory Disclaimer Box
    if cadastral_analysis and cadastral_analysis.get("missing_regimes_sl"):
        story.append(Spacer(1, 4))
        story.append(
            Paragraph(
                "<b>Manjkajoči uradni podatkovni sloji (NE pomenijo odsotnosti omejitev):</b> "
                + html.escape(", ".join(cadastral_analysis["missing_regimes_sl"])),
                body_st,
            )
        )
    story.append(Spacer(1, 6))
    disc_tbl = Table([[Paragraph(f"<b>{html.escape(disclaimer)}</b>", warn_st)]], colWidths=[avail_w])
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7ED")),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#EA580C")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(disc_tbl)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
        title=f"GeoNaselje 3D — Top 5 katastrskih parcel ({muni})",
        author="GeoNaselje 3D",
    )
    doc.build(story)
    pdf_out = buf.getvalue()
    buf.close()
    gc.collect()
    return pdf_out



