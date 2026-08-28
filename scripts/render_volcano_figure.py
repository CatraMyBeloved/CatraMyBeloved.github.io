"""Render the La Palma vegetation-loss figure for the portfolio.

Reads the period composites produced by the volcano-recover-analysis project
(scripts/build_composites.py there) and draws a before-and-after pair over the
2021 Cumbre Vieja lava flow.

The flow extent is derived here rather than taken from a published polygon: a
pixel counts as flow if it was vegetated before the eruption and bare after,
keeping only the largest connected body, since a lava flow is one contiguous
mass. Four independent definitions of that condition land between 9.5 and
12.3 km², which is the reason to trust the number rather than any single
threshold.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
from scipy import ndimage

# PROJ resolves its search path once at GDAL initialisation, so a system
# PROJ_LIB left by a PostGIS install has to be overridden before rasterio is
# imported or every CRS lookup fails. Same fix as in the analysis project.
_spec = importlib.util.find_spec('rasterio')
if _spec and _spec.origin:
    _bundled = Path(_spec.origin).parent / 'proj_data'
    if (_bundled / 'proj.db').exists():
        os.environ['PROJ_DATA'] = os.environ['PROJ_LIB'] = str(_bundled)

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import rasterio
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

# Map furniture sits over whatever the imagery happens to be, from dark forest
# to pale lava, so every mark carries a white halo to stay legible.
HALO = [patheffects.withStroke(linewidth=2.6, foreground='white')]

PORTFOLIO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = PORTFOLIO_ROOT.parent / 'volcano-recover-analysis' / 'results' / 'analysis_results'
OUTPUT_DIR = PORTFOLIO_ROOT / 'assets' / 'portfolio'

BG = '#ffffff'
INK = '#2d2a26'
MUTED = '#5f5a54'
ACCENT = '#d9480f'
LINE = '#c9bbae'
WATER = '#c3ced6'
GAP = '#e4e0da'

# Bare ground through sparse cover to dense vegetation. The low end is a warm
# grey rather than white so fresh lava reads as a surface instead of sinking
# into the page.
NDVI_CMAP = LinearSegmentedColormap.from_list(
    'ndvi_portfolio', ['#a89372', '#e3d9ae', '#8fbb63', '#245c34']
)
NDVI_MIN, NDVI_MAX = -0.05, 0.85

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'text.color': INK,
})


def read(name: str) -> np.ndarray:
    path = ANALYSIS / name
    if not path.exists():
        raise SystemExit(
            f'Missing {path}.\nRun `uv run scripts/build_composites.py '
            f'--index ndvi --bounds lavaflow_lapalma` in volcano-recover-analysis.'
        )
    with rasterio.open(path) as src:
        return src.read(1)


def largest_body(mask: np.ndarray) -> np.ndarray:
    """Despeckle, close small gaps, and keep only the largest connected body."""
    cleaned = ndimage.binary_opening(mask, np.ones((5, 5)))
    cleaned = ndimage.binary_closing(cleaned, np.ones((9, 9)))
    labels, count = ndimage.label(cleaned)
    if not count:
        return cleaned
    sizes = ndimage.sum(cleaned, labels, range(1, count + 1))
    return ndimage.binary_fill_holes(labels == (np.argmax(sizes) + 1))


def ocean_mask(baseline: np.ndarray) -> np.ndarray:
    """Persistently negative NDVI connected to the frame edge.

    Requiring a connection to the edge keeps dark inland pixels, of which a
    volcanic island has plenty, from being painted as sea.
    """
    candidate = ndimage.binary_opening(
        np.nan_to_num(baseline, nan=0.0) < -0.02, np.ones((5, 5))
    )
    labels, count = ndimage.label(candidate)
    if not count:
        return candidate
    edge = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    edge.discard(0)
    return np.isin(labels, list(edge))


def draw_panel(ax, data, ocean, title, subtitle):
    palette = NDVI_CMAP.copy()
    palette.set_bad(GAP)
    canvas = np.ma.masked_invalid(data)

    ax.imshow(canvas, cmap=palette, vmin=NDVI_MIN, vmax=NDVI_MAX,
              interpolation='nearest')
    # Sea painted flat, so it cannot be mistaken for bare ground.
    ax.imshow(np.ma.masked_where(~ocean, ocean.astype(float)),
              cmap=LinearSegmentedColormap.from_list('sea', [WATER, WATER]),
              vmin=0, vmax=1, interpolation='nearest')

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(LINE)
        spine.set_linewidth(0.8)

    ax.text(0.5, 1.10, title, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=15, fontweight='bold', color=INK)
    ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=11, color=MUTED)


def add_scale_bar(ax, width_px, kilometres=2, pixel_metres=10):
    """Scale bar placed in axes fractions, so it cannot fall outside the panel."""
    fraction = (kilometres * 1000 / pixel_metres) / width_px
    x0, y0, height = 0.045, 0.055, 0.022
    bar = Rectangle((x0, y0), fraction, height, facecolor=INK,
                    edgecolor='white', linewidth=1.4,
                    transform=ax.transAxes, zorder=6)
    ax.add_patch(bar)
    ax.text(x0 + fraction / 2, y0 + height + 0.02, f'{kilometres} km',
            transform=ax.transAxes, ha='center', va='bottom',
            fontsize=9.5, fontweight='bold', color=INK, zorder=6,
            path_effects=HALO)


def add_north(ax):
    """North indicator, also in axes fractions and inside the frame."""
    x = 0.955
    ax.annotate(
        '', xy=(x, 0.95), xytext=(x, 0.80), xycoords=ax.transAxes,
        textcoords=ax.transAxes, zorder=6,
        arrowprops=dict(arrowstyle='-|>', color=INK, linewidth=1.6,
                        shrinkA=0, shrinkB=0,
                        path_effects=[patheffects.withStroke(
                            linewidth=3.4, foreground='white')]),
    )
    ax.text(x, 0.765, 'N', transform=ax.transAxes, ha='center', va='top',
            fontsize=10, fontweight='bold', color=INK, zorder=6,
            path_effects=HALO)


def render() -> None:
    baseline = read('baseline_ndvi_median.tif')
    impact = read('impact_ndvi_median.tif')
    recovery = read('recovery_ndvi_median.tif')

    flow = largest_body(
        np.isfinite(baseline) & np.isfinite(impact)
        & (baseline > 0.15) & (impact < 0.15)
    )
    area_km2 = flow.sum() / 1e4
    before = float(np.nanmedian(baseline[flow]))
    after = float(np.nanmedian(impact[flow]))
    latest = float(np.nanmedian(recovery[flow]))

    rows, cols = np.where(flow)
    pad = 110
    r0, r1 = max(0, rows.min() - pad), min(baseline.shape[0], rows.max() + pad)
    c0, c1 = max(0, cols.min() - pad), min(baseline.shape[1], cols.max() + pad)
    crop = (slice(r0, r1), slice(c0, c1))

    sea = ocean_mask(baseline)[crop]
    panels = [
        (baseline[crop], 'Before', '2018 and 2019'),
        (impact[crop], 'After', '2022'),
    ]

    height_px, width_px = r1 - r0, c1 - c0
    aspect = width_px / height_px

    panel_w = 523
    panel_h = panel_w / aspect
    fig_w, fig_h = 1200, 640
    fig = plt.figure(figsize=(fig_w / 100, fig_h / 100), dpi=100, facecolor=BG)

    # Driven by the computed area, so the headline cannot drift from the data.
    fig.text(0.05, 0.945,
             f'The 2021 Cumbre Vieja eruption left {area_km2:.1f} km² bare',
             fontsize=27, fontweight='bold', color=INK, va='top')
    fig.text(0.05, 0.878,
             'Sentinel-2 NDVI · per-pixel median of cloud-masked scenes, February to April',
             fontsize=14, color=MUTED, va='top')

    left = 60 / fig_w
    gap = 34 / fig_w
    bottom = 175 / fig_h
    for index, (data, title, subtitle) in enumerate(panels):
        ax = fig.add_axes([
            left + index * (panel_w / fig_w + gap), bottom,
            panel_w / fig_w, panel_h / fig_h,
        ])
        draw_panel(ax, data, sea, title, subtitle)
        if index == 0:
            add_scale_bar(ax, width_px)
            add_north(ax)

    # Colour key, drawn as a gradient strip rather than a full colorbar so it
    # carries no ticks or frame.
    key = fig.add_axes([left, 108 / fig_h, 300 / fig_w, 11 / fig_h])
    key.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto', cmap=NDVI_CMAP)
    key.set_xticks([])
    key.set_yticks([])
    for spine in key.spines.values():
        spine.set_visible(False)
    fig.text(left, 92 / fig_h, 'bare', fontsize=11, color=MUTED, va='top')
    fig.text(left + 300 / fig_w, 92 / fig_h, 'dense vegetation', fontsize=11,
             color=MUTED, va='top', ha='right')
    fig.text(left + 316 / fig_w, 118 / fig_h,
             f'NDVI {before:.2f} → {after:.2f} inside the flow',
             fontsize=14, fontweight='bold', color=ACCENT, va='center')
    fig.text(left + 316 / fig_w, 92 / fig_h,
             f'still {latest:.2f} in 2025, so the lava itself has not revegetated',
             fontsize=11.5, color=MUTED, va='top')

    fig.text(left, 40 / fig_h,
             'Flow extent derived as the largest connected area that was vegetated before and bare after, '
             f'giving {area_km2:.1f} km²; published estimates put the flow near 12 km².',
             fontsize=10, color=MUTED, va='top')
    fig.text(left, 22 / fig_h,
             'Grey is where no scene was cloud-free; blue is sea. Baseline rests on a median of 7 clear '
             'observations per pixel, the 2022 panel on 3.',
             fontsize=10, color=MUTED, va='top')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / 'lapalma-vegetation-loss.png'
    fig.savefig(png_path, dpi=100, facecolor=BG)
    plt.close(fig)

    # WebP alongside the PNG, matching the other portfolio figures.
    from PIL import Image

    with Image.open(png_path) as image:
        image.convert('RGB').save(
            OUTPUT_DIR / 'lapalma-vegetation-loss.webp',
            format='WEBP', quality=90, method=6,
        )

    print(f'flow area {area_km2:.2f} km2, NDVI {before:.3f} -> {after:.3f} -> {latest:.3f}')
    print(png_path)
    print(OUTPUT_DIR / 'lapalma-vegetation-loss.webp')


if __name__ == '__main__':
    render()
