"""Render the portfolio cube-flow animation from the raw simulation output.

Stage one reads the 40 VTK timesteps from the learningFortran run, extracts the
single slice the portfolio uses, and caches it. Stage two renders that cache in
the portfolio's own styling. Delete the cache to re-extract.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from PIL import Image


PORTFOLIO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_ROOT = PORTFOLIO_ROOT.parent / "learningFortran"
RUN_DIR = FORTRAN_ROOT / "output" / "navier3d_cube_obstacle" / "2026-03-19_1536"
CACHE = PORTFOLIO_ROOT / "scripts" / ".cache" / "cube-perp-slice.npz"
DESTINATION = PORTFOLIO_ROOT / "assets" / "portfolio" / "cube-streamlines-perpendicular.gif"
# Served instead of the GIF to visitors who ask for reduced motion.
STILL = PORTFOLIO_ROOT / "assets" / "portfolio" / "cube-streamlines-still.png"

# The slice the portfolio shows: the plane through the cube centre, normal to
# the lid's 45-degree motion. On this plane the lid moves into the page, so the
# visible pattern is the secondary flow it drags around the obstacle.
PLANE_TYPE = "perp_to_flow"
SLICE_FRACTION = 0.50

# White to match the portfolio's bordered plate (.figure), which is the pattern
# the page already uses for inset cards. The page background is a cream
# gradient, so the plate supplies the seam, not the figure.
BG = "#ffffff"
INK = "#2d2a26"
MUTED = "#5f5a54"
LINE = "#c9bbae"
SOLID = "#b3a79b"

# Slow to fast, drawn from the portfolio accent rather than a stock colormap.
# The fast end stops at a deep orange; going darker turns the busy region muddy.
FLOW_CMAP = LinearSegmentedColormap.from_list(
    "portfolio_flow",
    ["#c4b8ab", "#e9a44f", "#dd6a1c", "#b03407"],
)

FRAME_MS = 110
HOLD_MS = 1200
PALETTE_COLORS = 96


def extract() -> None:
    """Parse the VTK series and cache the one slice we render."""
    sys.path.insert(0, str(FORTRAN_ROOT / "visualization"))
    import visualize_cavity as vc

    files = sorted(RUN_DIR.glob("navier3d_cube_obstacle_*.vtk"))
    if not files:
        raise SystemExit(f"No VTK files in {RUN_DIR}")

    half_range = 1.0 / vc.SQRT2
    offset = -half_range + SLICE_FRACTION * 2 * half_range

    vel_h, vel_v, speed, steps = [], [], [], []
    s_arr = y_arr = mask = None

    for index, path in enumerate(files, 1):
        velocity, pressure, solid_mask, step = vc.load_vtk(str(path))
        interps = vc._build_interpolators(velocity, pressure, solid_mask=solid_mask)
        s_arr, y_arr, v_h, v_v, spd, _, _, _, mask_2d = vc.extract_diagonal_slice(
            interps, PLANE_TYPE, offset
        )
        vel_h.append(v_h)
        vel_v.append(v_v)
        speed.append(spd)
        steps.append(step)
        mask = mask_2d
        print(f"  [{index}/{len(files)}] step {step}")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE,
        s=s_arr,
        y=y_arr,
        vel_h=np.array(vel_h),
        vel_v=np.array(vel_v),
        speed=np.array(speed),
        mask=mask,
        steps=np.array(steps),
        dt=vc.DT,
    )
    print(f"Cached {len(files)} frames to {CACHE}")


def render_frame(data: dict, index: int, speed_scale: float) -> np.ndarray:
    """Draw one frame and return it as an RGB array."""
    s, y = data["s"], data["y"]
    vel_h = data["vel_h"][index].copy()
    vel_v = data["vel_v"][index].copy()
    speed = data["speed"][index].copy()
    mask = data["mask"]
    elapsed = data["steps"][index] * data["dt"]

    span_h = float(s[-1] - s[0])
    span_v = float(y[-1] - y[0])

    # Size the axes to the data aspect so nothing is letterboxed, then add
    # room above for the lid label and below for the caption.
    plot_w = 566
    plot_h = round(plot_w * span_v / span_h)
    margin_l, margin_r = 34, 40
    margin_b, margin_t = 54, 34
    width = plot_w + margin_l + margin_r
    height = plot_h + margin_b + margin_t

    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes(
        [margin_l / width, margin_b / height, plot_w / width, plot_h / height]
    )
    ax.set_facecolor(BG)

    solid = mask > 0.5
    if solid.any():
        vel_h[solid] = np.nan
        vel_v[solid] = np.nan
        speed[solid] = np.nan

    ax.streamplot(
        s,
        y,
        vel_h,
        vel_v,
        color=speed,
        cmap=FLOW_CMAP,
        norm=Normalize(vmin=0.0, vmax=speed_scale),
        linewidth=0.5 + 1.7 * np.clip(speed / speed_scale, 0, 1),
        density=1.5,
        arrowsize=0.7,
        arrowstyle="->",
    )

    # The plane contains the y-axis, so an axis-aligned box cuts it in an exact
    # rectangle. Drawing that beats contouring the sampled mask, which rounds
    # the corners. Bounds come from the mask, half a sample out to the 0.5
    # crossing that marks the real wall.
    if solid.any():
        rows, cols = np.where(solid)
        ds, dy = (s[1] - s[0]) / 2, (y[1] - y[0]) / 2
        s_lo, s_hi = s[cols.min()] - ds, s[cols.max()] + ds
        y_lo, y_hi = y[rows.min()] - dy, y[rows.max()] + dy
        ax.add_patch(
            Rectangle(
                (s_lo, y_lo),
                s_hi - s_lo,
                y_hi - y_lo,
                facecolor=SOLID,
                edgecolor=BG,
                linewidth=1.0,
                zorder=4,
            )
        )

    ax.set_xlim(s[0], s[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_axis_off()

    # The slice boundary is the cavity wall; the top edge is the driving lid.
    ax.add_patch(
        Rectangle(
            (s[0], y[0]),
            span_h,
            span_v,
            fill=False,
            edgecolor=LINE,
            linewidth=1.2,
            zorder=5,
        )
    )
    ax.plot([s[0], s[-1]], [y[-1], y[-1]], color=INK, linewidth=2.4, zorder=6)
    ax.text(
        0.0,
        y[-1] + 0.035 * span_v,
        "moving lid ⊗ into plane",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=MUTED,
    )

    fig.text(
        margin_l / width,
        20 / height,
        "Lid-driven cavity flow past a cube · slice through the centre, normal to lid motion",
        fontsize=8.5,
        color=MUTED,
        va="center",
    )
    fig.text(
        1 - margin_r / width,
        20 / height,
        f"t = {elapsed:.2f}",
        fontsize=8.5,
        color=MUTED,
        va="center",
        ha="right",
    )

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    frame = rgba[:, :, :3].copy()
    plt.close(fig)
    return frame


def render() -> None:
    with np.load(CACHE) as handle:
        data = {key: handle[key] for key in handle.files}

    # One fixed colour and width scale for the whole animation, so a change on
    # screen is a change in the flow rather than a change in the normalisation.
    finite = data["speed"][np.isfinite(data["speed"])]
    speed_scale = float(np.percentile(finite, 99.5))
    print(f"Fixed speed scale: {speed_scale:.4f}")

    frames = []
    for index in range(len(data["steps"])):
        frames.append(Image.fromarray(render_frame(data, index, speed_scale)))
        print(f"  rendered frame {index + 1}/{len(data['steps'])}")

    # One global palette for every frame keeps the GIF small; per-frame local
    # palettes would roughly double it.
    # Dithering a smooth ramp over flat cream buys nothing visible and costs
    # roughly a third of the file size in noise.
    palette = frames[-1].quantize(colors=PALETTE_COLORS, method=Image.MEDIANCUT)
    quantized = [frame.quantize(palette=palette, dither=Image.NONE) for frame in frames]

    durations = [FRAME_MS] * (len(quantized) - 1) + [HOLD_MS]
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        DESTINATION,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=True,
    )
    size_kb = DESTINATION.stat().st_size / 1024
    loop_s = sum(durations) / 1000
    print(
        f"{DESTINATION} ({len(quantized)} frames, {quantized[0].size[0]}×"
        f"{quantized[0].size[1]}, {loop_s:.1f}s loop, {size_kb:.0f} KB)"
    )

    # The settled state, for prefers-reduced-motion.
    frames[-1].save(STILL, optimize=True)
    print(f"{STILL} ({STILL.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    if not CACHE.exists():
        print("No slice cache; extracting from VTK output...")
        extract()
    render()
