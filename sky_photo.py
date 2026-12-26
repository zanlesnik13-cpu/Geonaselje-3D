"""
sky_photo.py — Lightweight On-Site Sky & Horizon Obstacle Photo Analyzer.

Uses only NumPy, SciPy (ndimage), and Pillow (no PyTorch/TensorFlow) so it stays
fast and memory-safe on Streamlit Community Cloud (1 GB RAM limit).

Supports both standard phone photos pointed toward the southern horizon and upward
360-degree fisheye photos. Segments open sky vs. local obstacles (trees, eaves,
neighbor walls invisible to 30 m satellite DEMs) with an overcast-robust algorithm
and produces a verification overlay image + obstacle elevation profile.
"""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_opening,
    label as ndimage_label,
    sobel,
    uniform_filter,
)


def _compass_label_sl(az_deg: float) -> str:
    az = float(az_deg) % 360.0
    dirs = [
        (22.5, "Sever (S)"),
        (67.5, "Severovzhod (SV)"),
        (112.5, "Vzhod (V)"),
        (157.5, "Jugovzhod (JV)"),
        (202.5, "Jug (J)"),
        (247.5, "Jugozahod (JZ)"),
        (292.5, "Zahod (Z)"),
        (337.5, "Severozahod (SZ)"),
        (360.1, "Sever (S)"),
    ]
    for lim, lbl in dirs:
        if az < lim:
            return lbl
    return "Jug (J)"


def analyze_sky_photo(
    image_bytes: bytes,
    *,
    sensitivity: float = 0.0,
    view_azimuth_deg: float = 180.0,
    photo_mode: str = "horizon",
    max_dim: int = 640,
) -> dict[str, Any]:
    """Segment open sky vs. local obstacles on an on-site photo and extract horizon elevation profile.

    Parameters
    ----------
    image_bytes:
        Raw bytes of a ``.jpg`` / ``.jpeg`` / ``.png`` / ``.webp`` photo.
    sensitivity:
        Adjustable threshold offset in ``[-1.0, +1.0]``.
        Positive values classify more bright pixels as open sky; negative values are stricter (more obstacles).
    view_azimuth_deg:
        Compass direction of the camera center in degrees (default ``180.0`` = South).
    photo_mode:
        ``"horizon"`` (standard phone photo looking toward horizon) or ``"fisheye"`` (upward 360° zenith photo).
    max_dim:
        Maximum image width/height for lightweight processing (default ``640`` px).
    """
    sens = max(-1.0, min(1.0, float(sensitivity)))
    az_center = float(view_azimuth_deg) % 360.0
    mode = "fisheye" if str(photo_mode).lower().strip() == "fisheye" else "horizon"

    with Image.open(io.BytesIO(image_bytes)) as im_raw:
        im = im_raw.convert("RGB")
        w0, h0 = im.size
        if max(w0, h0) > max_dim:
            scale = float(max_dim) / float(max(w0, h0))
            im = im.resize((max(32, int(round(w0 * scale))), max(32, int(round(h0 * scale)))), Image.Resampling.LANCZOS)
        rgb = np.asarray(im, dtype=np.float32) / 255.0

    h, w, _ = rgb.shape
    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch

    # Local gradient magnitude (trees/foliage/buildings have high texture; sky is smooth)
    gx = sobel(lum, axis=1)
    gy = sobel(lum, axis=0)
    grad = np.hypot(gx, gy)
    grad_smooth = uniform_filter(grad, size=5)

    # Region of interest mask (circular for fisheye, full frame for horizon photo)
    yy, xx = np.mgrid[0:h, 0:w]
    if mode == "fisheye":
        cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)
        rad = 0.48 * min(h, w)
        dist_r = np.hypot(xx - cx, yy - cy)
        roi_mask = dist_r <= rad
        seed_region = dist_r <= (0.28 * rad)
    else:
        roi_mask = np.ones((h, w), dtype=bool)
        seed_region = yy < max(8, int(0.22 * h))

    # Overcast-robust sky seed: brightest & smoothest pixels inside zenith / top strip
    seed_lum = lum[seed_region]
    seed_grad = grad_smooth[seed_region]
    lum_thr = float(np.percentile(seed_lum, 55)) if seed_lum.size else 0.6
    grad_thr = float(np.percentile(seed_grad, 55)) if seed_grad.size else 0.12
    seed_mask = seed_region & (lum >= lum_thr) & (grad_smooth <= max(grad_thr, 0.08))
    if int(np.sum(seed_mask)) < 20:
        seed_mask = seed_region & (lum >= float(np.percentile(seed_lum, 40)))
    if int(np.sum(seed_mask)) < 5:
        seed_mask = seed_region

    sky_r = float(np.median(r_ch[seed_mask]))
    sky_g = float(np.median(g_ch[seed_mask]))
    sky_b = float(np.median(b_ch[seed_mask]))
    sky_lum_med = float(np.median(lum[seed_mask]))

    # Color distance to zenith sky seed + texture penalty + brightness/blue-ratio support
    col_dist = np.sqrt((r_ch - sky_r) ** 2 + (g_ch - sky_g) ** 2 + (b_ch - sky_b) ** 2)
    blue_excess = b_ch - 0.5 * (r_ch + g_ch)
    # Dark green/brown foliage & dark buildings have low luminance & higher texture
    lum_drop = np.maximum(0.0, sky_lum_med - lum)

    # Combined obstacle dissimilarity score (lower = more likely sky)
    dissim = 1.0 * col_dist + 0.65 * lum_drop + 0.55 * grad_smooth - 0.25 * np.maximum(0.0, blue_excess)
    base_thr = 0.28 + 0.16 * sens  # sens > 0 -> more permissive sky; sens < 0 -> stricter
    sky_raw = roi_mask & (dissim <= base_thr) & (lum >= max(0.18, 0.38 * sky_lum_med - 0.12 * sens))

    # Morphological cleanup (remove isolated speckles & tiny leaf pinholes)
    struct = np.ones((3, 3), dtype=bool)
    sky_clean = binary_closing(sky_raw, structure=struct, iterations=2)
    sky_clean = binary_opening(sky_clean, structure=struct, iterations=1)

    # Keep sky connected components touching top border (horizon mode) or zenith circle (fisheye mode)
    labeled, n_lbl = ndimage_label(sky_clean)
    if n_lbl > 0:
        anchor_mask = (yy <= 3) if mode == "horizon" else seed_region
        keep_ids = set(np.unique(labeled[anchor_mask & (labeled > 0)]))
        if keep_ids:
            sky_mask = np.isin(labeled, list(keep_ids)) & roi_mask
        else:
            sky_mask = sky_clean & roi_mask
    else:
        sky_mask = sky_clean & roi_mask

    obs_mask = roi_mask & (~sky_mask)
    roi_px = max(1, int(np.sum(roi_mask)))
    open_sky_pct = round(100.0 * float(np.sum(sky_mask)) / float(roi_px), 1)
    obstacle_pct = round(100.0 - open_sky_pct, 1)

    # Extract obstacle elevation profile across photographed azimuth sector
    az_list: list[float] = []
    elev_list: list[float] = []
    horizon_row_per_col = np.full(w, h - 1, dtype=np.int32)

    if mode == "horizon":
        # Assume typical smartphone horizontal FOV ~70° and vertical FOV ~55° (bottom ~0°, top ~55°)
        fov_h = 70.0
        fov_v = 55.0
        for col in range(w):
            obs_rows = np.where(obs_mask[:, col])[0]
            sky_rows = np.where(sky_mask[:, col])[0]
            if sky_rows.size == 0:
                horizon_row_per_col[col] = 0
            elif obs_rows.size == 0:
                horizon_row_per_col[col] = h - 1
            else:
                # Lowest sky pixel above main obstacle mass
                horizon_row_per_col[col] = int(np.max(sky_rows))

        n_bins = 36
        col_edges = np.linspace(0, w, n_bins + 1, dtype=np.int32)
        for bi in range(n_bins):
            c0, c1 = int(col_edges[bi]), max(int(col_edges[bi]) + 1, int(col_edges[bi + 1]))
            mid_frac = ((c0 + c1) * 0.5) / float(w)
            az_b = (az_center - 0.5 * fov_h + mid_frac * fov_h) % 360.0
            h_row = float(np.median(horizon_row_per_col[c0:c1]))
            # Top row (0) -> fov_v°, bottom row (h-1) -> 0°
            elev_deg = max(0.0, min(fov_v, (1.0 - h_row / max(1.0, float(h - 1))) * fov_v))
            az_list.append(round(az_b, 1))
            elev_list.append(round(elev_deg, 1))
    else:
        # Fisheye 360° upward photo: sample 72 azimuths radially from center (90° zenith) to rim (0° horizon)
        cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)
        rad = 0.48 * min(h, w)
        for az_i in range(0, 360, 5):
            a_rad = math.radians(float(az_i))
            rs = np.linspace(0.0, rad, 80)
            px = np.clip(np.round(cx + rs * math.sin(a_rad)).astype(np.int32), 0, w - 1)
            py = np.clip(np.round(cy - rs * math.cos(a_rad)).astype(np.int32), 0, h - 1)
            obs_hits = np.where(obs_mask[py, px])[0]
            if obs_hits.size > 0:
                r_hit = float(rs[int(obs_hits[0])])
                elev_deg = max(0.0, min(90.0, (1.0 - r_hit / max(1.0, rad)) * 90.0))
            else:
                elev_deg = 0.0
            az_list.append(round((az_center + az_i) % 360.0, 1))
            elev_list.append(round(elev_deg, 1))

    mean_hor_deg = round(float(np.mean(elev_list)), 1) if elev_list else 0.0
    max_obs_deg = round(float(np.max(elev_list)), 1) if elev_list else 0.0

    # Render crisp verification overlay (red tint on obstacles, subtle green on open sky, amber boundary)
    overlay = rgb.copy()
    sky_tint = np.array([16.0 / 255.0, 185.0 / 255.0, 129.0 / 255.0], dtype=np.float32)
    obs_tint = np.array([220.0 / 255.0, 38.0 / 255.0, 38.0 / 255.0], dtype=np.float32)
    amber_col = np.array([245.0 / 255.0, 158.0 / 255.0, 11.0 / 255.0], dtype=np.float32)

    overlay[sky_mask] = 0.78 * overlay[sky_mask] + 0.22 * sky_tint
    overlay[obs_mask] = 0.65 * overlay[obs_mask] + 0.35 * obs_tint

    # Boundary line between sky and obstacles (amber, thickened 2 px)
    boundary = binary_dilation(sky_mask, structure=struct, iterations=2) & obs_mask
    overlay[boundary] = amber_col

    out_img = Image.fromarray(np.clip(overlay * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    overlay_png = buf.getvalue()

    compass_sl = _compass_label_sl(az_center)
    interp_sl = (
        f"V kadru ({compass_sl}, azimut {az_center:.0f}°) je zaznanih **{open_sky_pct:.1f} % odprtega neba** "
        f"in **{obstacle_pct:.1f} % lokalnih ovir** (povprečna višina obzorja ovir **{mean_hor_deg:.1f}°**, "
        f"najvišja ovira **{max_obs_deg:.1f}°**). "
        "Ta terenska preveritev neposredno dopolnjuje satelitski model DMR (30 m), saj zazna lokalna drevesa, "
        "napušče, žive meje in sosednje zidove, ki jih globalni DMR ne vidi."
    )

    return {
        "open_sky_pct": open_sky_pct,
        "obstacle_pct": obstacle_pct,
        "mean_horizon_elev_deg": mean_hor_deg,
        "max_obstacle_elev_deg": max_obs_deg,
        "view_azimuth_deg": round(az_center, 1),
        "compass_label_sl": compass_sl,
        "photo_mode": mode,
        "sensitivity": round(sens, 2),
        "azimuth_deg_list": az_list,
        "obstacle_elev_deg_list": elev_list,
        "overlay_png_bytes": overlay_png,
        "image_size": (w, h),
        "interpretation_sl": interp_sl,
    }


def build_sky_horizon_profile_figure(sky_res: dict[str, Any]) -> Any:
    """Build a compact Plotly horizon obstacle profile chart from ``analyze_sky_photo`` output."""
    import plotly.graph_objects as go

    azs = sky_res.get("azimuth_deg_list") or []
    elevs = sky_res.get("obstacle_elev_deg_list") or []
    fig = go.Figure()
    if azs and elevs:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(azs))),
                y=elevs,
                mode="lines+markers",
                name="Višina ovir na obzorju [°]",
                line={"color": "#DC2626", "width": 2.4},
                fill="tozeroy",
                fillcolor="rgba(220, 38, 38, 0.18)",
                customdata=azs,
                hovertemplate="Azimut %{customdata:.0f}°<br>Višina ovire: %{y:.1f}°<extra></extra>",
            )
        )
        # Reference line for winter solstice noon sun altitude in Slovenia (~20.5°)
        fig.add_hline(
            y=20.5,
            line_dash="dash",
            line_color="#2563EB",
            annotation_text="Zimski solsticij opoldne (~20,5°)",
            annotation_position="top right",
            annotation_font_size=10,
        )
        tick_idx = list(range(0, len(azs), max(1, len(azs) // 6)))
        fig.update_xaxes(tickmode="array", tickvals=tick_idx, ticktext=[f"{azs[i]:.0f}°" for i in tick_idx])

    fig.update_layout(
        title=f"Profil lokalnih ovir iz fotografije ({sky_res.get('compass_label_sl', 'Jug')})",
        xaxis_title="Azimut [°]",
        yaxis_title="Višinski kot ovire [°]",
        yaxis={"range": [0, max(35.0, float(sky_res.get("max_obstacle_elev_deg", 30.0)) + 8.0)]},
        height=290,
        margin={"l": 16, "r": 16, "t": 42, "b": 38},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
    )
    return fig
