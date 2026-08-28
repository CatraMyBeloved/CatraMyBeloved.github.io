from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PORTFOLIO_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = PORTFOLIO_ROOT.parent
ARCTIC_ROOT = PROJECTS_ROOT / "arctic-ice-extent"
RESULTS_CSV = ARCTIC_ROOT / "results" / "model_comparison.csv"
COMPARISON_NOTEBOOK = ARCTIC_ROOT / "notebooks" / "07_model_comparison.ipynb"
OUTPUT_DIR = PORTFOLIO_ROOT / "assets" / "portfolio"

# White to match the portfolio's bordered plate (.figure); the plate, not the
# figure, supplies the seam against the page's cream gradient.
BG = "#ffffff"
INK = "#2d2a26"
MUTED = "#5f5a54"
ACCENT = "#d9480f"
BASELINE = "#91877d"


def latest_daily_rmse(model_name: str) -> float:
    matches: list[float] = []
    with RESULTS_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model_name"] == model_name and row["scale"] == "daily":
                matches.append(float(row["rmse"]))
    if not matches:
        raise RuntimeError(f"No daily result found for {model_name}")
    return matches[-1]


def basic_lstm_dm_p_value() -> float:
    notebook = json.loads(COMPARISON_NOTEBOOK.read_text(encoding="utf-8"))
    output_text: list[str] = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            text = output.get("text", [])
            output_text.extend(text if isinstance(text, list) else [text])
    match = re.search(
        r"04_basic_univariate vs persistence\s+([0-9.eE+-]+)",
        "".join(output_text),
    )
    if not match:
        raise RuntimeError("Could not locate the corrected DM-test result")
    return float(match.group(1))


def scientific_label(value: float) -> str:
    exponent = int(f"{value:.1e}".split("e")[1])
    coefficient = value / (10**exponent)
    sign = "−" if exponent < 0 else "+"
    return f"{coefficient:.1f}e{sign}{abs(exponent)}"


def font(size: int, *, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    if bold and italic:
        filename = "arialbi.ttf"
    elif bold:
        filename = "arialbd.ttf"
    elif italic:
        filename = "ariali.ttf"
    else:
        filename = "arial.ttf"
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / filename), size)


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int, *,
         fill: str = INK, bold: bool = False, italic: bool = False,
         anchor: str | None = None, spacing: int = 8) -> None:
    draw.multiline_text(
        xy,
        value,
        font=font(size, bold=bold, italic=italic),
        fill=fill,
        anchor=anchor,
        spacing=spacing,
    )


def render() -> None:
    persistence = latest_daily_rmse("persistence")
    basic_lstm = latest_daily_rmse("LSTM_Basic_Univariate")
    improvement = 1 - basic_lstm / persistence
    p_value = basic_lstm_dm_p_value()

    image = Image.new("RGB", (1200, 400), BG)
    draw = ImageDraw.Draw(image)

    text(draw, (60, 36), "A simple LSTM beat persistence", 34, bold=True)
    text(
        draw,
        (62, 86),
        "One-day Arctic sea-ice extent · held-out test period 2020–2023",
        19,
        fill=MUTED,
    )

    bar_left = 330
    bar_span = 530
    bar_height = 60
    scale = max(persistence, basic_lstm)
    value_x = bar_left + bar_span + 18

    rows = [
        ("Persistence", persistence, BASELINE, 156),
        ("Simple LSTM", basic_lstm, ACCENT, 240),
    ]
    for label, value, color, top in rows:
        middle = top + bar_height // 2
        text(draw, (bar_left - 30, middle), label, 24, anchor="rm")
        bar_end = round(bar_left + (value / scale) * bar_span)
        draw.rounded_rectangle((bar_left, top, bar_end, top + bar_height), radius=6, fill=color)
        text(draw, (bar_end + 18, middle), f"{value:.3f}", 24, bold=True, anchor="lm")

    text(
        draw,
        (value_x, rows[1][3] + bar_height // 2),
        f"{improvement:.1%} lower",
        22,
        fill=ACCENT,
        bold=True,
        anchor="lm",
    )

    text(
        draw,
        (62, 340),
        "Root mean squared error in million km², lower is better  ·  "
        f"Diebold–Mariano p = {scientific_label(p_value)}",
        17,
        fill=MUTED,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / "arctic-simple-lstm.png"
    webp_path = OUTPUT_DIR / "arctic-simple-lstm.webp"
    image.save(png_path, optimize=True)
    image.save(webp_path, format="WEBP", quality=88, method=6)
    print(png_path)
    print(webp_path)


if __name__ == "__main__":
    render()
