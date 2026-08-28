"""Render the Arctic sea-ice forecasting figure for the portfolio.

Three panels, read as a chain of questions, because any one of them alone
would flatter the result:

  1  Does it beat the baseline, and not just on one lucky split? An
     expanding-window backtest over five sequential folds.
  2  Does its uncertainty cover what it claims? Observed coverage of the
     nominal 90% prediction interval.
  3  Is that interval any use? Coverage alone can be bought by widening the
     interval until it contains almost anything, so the width is compared
     against what each model's own accuracy would justify. MC dropout does
     reach 90%, but only by being far wider than it has earned.

Every number is read from the analysis project rather than transcribed: point
metrics and interval statistics from results/model_comparison.csv, per-fold
results and error correlations parsed from the notebook outputs that produced
them.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

PORTFOLIO_ROOT = Path(__file__).resolve().parents[1]
ARCTIC_ROOT = PORTFOLIO_ROOT.parent / 'arctic-ice-extent'
RESULTS_CSV = ARCTIC_ROOT / 'results' / 'model_comparison.csv'
BACKTEST_NOTEBOOK = ARCTIC_ROOT / 'notebooks' / '08_time_series_backtesting.ipynb'
DROPOUT_NOTEBOOK = ARCTIC_ROOT / 'notebooks' / '10_mc_dropout.ipynb'
OUTPUT_DIR = PORTFOLIO_ROOT / 'assets' / 'portfolio'

INK = '#2d2a26'
MUTED = '#5f5a54'
ACCENT = '#d9480f'
BASELINE = '#91877d'
SLATE = '#4a6fa5'
GRID = '#d8d2c9'

NOMINAL = 0.90

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 11,
    'text.color': INK,
    'axes.edgecolor': MUTED,
    'axes.labelcolor': INK,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.7,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})


def notebook_text(path: Path) -> str:
    """All stdout and text/plain output in a notebook, concatenated."""
    notebook = json.loads(path.read_text(encoding='utf-8'))
    chunks: list[str] = []
    for cell in notebook.get('cells', []):
        for output in cell.get('outputs', []):
            text = output.get('text') or (output.get('data') or {}).get('text/plain') or []
            chunks.append(''.join(text) if isinstance(text, list) else str(text))
    return '\n'.join(chunks)


def backtest_folds() -> list[dict]:
    """Per-fold results from the printed dataframe in notebook 08."""
    rows = re.findall(
        r'^\s*\d+\s+(\d{4})\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)',
        notebook_text(BACKTEST_NOTEBOOK), re.M,
    )
    if not rows:
        raise RuntimeError(f'No per-fold table found in {BACKTEST_NOTEBOOK}')
    return [
        {'year': int(y), 'lstm': float(l), 'persistence': float(p), 'skill': float(s)}
        for y, l, p, s in rows
    ]


def uncertainty_correlations() -> dict[str, float]:
    """corr(predicted uncertainty, absolute error) from notebook 10."""
    text = notebook_text(DROPOUT_NOTEBOOK)
    found = {}
    for label, key in (('MC Dropout', 'dropout'), ('Ensemble', 'ensemble')):
        match = re.search(
            rf'{label}:\s+corr\(std, \|error\|\) = ([0-9.]+)', text
        )
        if match:
            found[key] = float(match.group(1))
    return found


def latest_results() -> dict[str, dict]:
    """Most recent daily row per model, with its metadata parsed."""
    rows: dict[str, dict] = {}
    with RESULTS_CSV.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            if row['scale'] != 'daily':
                continue
            row['meta'] = json.loads(row['metadata']) if row['metadata'] else {}
            rows[row['model_name']] = row
    return rows


def render() -> None:
    folds = backtest_folds()
    results = latest_results()
    correlations = uncertainty_correlations()

    ensemble = results['LSTM_Ensemble10_Univariate']
    dropout = results['LSTM_MCDropout_Univariate']
    persistence_rmse = float(results['persistence']['rmse'])

    methods = [
        {
            'label': 'Deep ensemble\n10 seeds',
            'picp': float(ensemble['meta']['picp_90']),
            'mpiw': float(ensemble['meta']['mpiw_90']),
            'rmse': float(ensemble['rmse']),
            'colour': ACCENT,
            'corr': correlations.get('ensemble'),
        },
        {
            'label': 'MC dropout\n50 passes',
            'picp': float(dropout['meta']['picp_90']),
            'mpiw': float(dropout['meta']['mpiw_90']),
            'rmse': float(dropout['rmse']),
            'colour': SLATE,
            'corr': correlations.get('dropout'),
        },
    ]

    # A calibrated 90% interval for Gaussian errors of scale sigma spans
    # 2 * 1.6449 * sigma. Using each model's own RMSE as sigma gives the width
    # it would need to be honest about its own accuracy, which is the reality
    # check: MC dropout does reach 90% coverage, but only by being far wider
    # than its accuracy warrants.
    z90 = 1.6449
    for method in methods:
        method['implied'] = 2 * z90 * method['rmse']
        method['ratio'] = method['mpiw'] / method['implied']

    fig = plt.figure(figsize=(12.4, 5.8), dpi=100)
    grid = GridSpec(1, 3, width_ratios=[1.30, 0.78, 0.92], figure=fig,
                    left=0.052, right=0.988, top=0.775, bottom=0.235, wspace=0.30)

    def tidy(axis):
        axis.grid(axis='x', visible=False)
        axis.set_axisbelow(True)
        for spine in ('top', 'right'):
            axis.spines[spine].set_visible(False)

    # --- backtest ------------------------------------------------------------
    ax = fig.add_subplot(grid[0])
    positions = range(len(folds))
    width = 0.38
    ax.bar([p - width / 2 for p in positions], [f['lstm'] for f in folds],
           width, label='LSTM', color=ACCENT, zorder=3)
    ax.bar([p + width / 2 for p in positions], [f['persistence'] for f in folds],
           width, label='persistence', color=BASELINE, zorder=3)
    ax.set_ylim(0, max(f['persistence'] for f in folds) * 1.24)
    ax.set_xticks(list(positions))
    ax.set_xticklabels([str(f['year']) for f in folds])
    ax.set_xlabel('held-out test year')
    ax.set_ylabel('RMSE (million km²)')
    ax.set_title('Expanding-window backtest', fontsize=12.5, pad=8, loc='left')
    ax.legend(frameon=False, loc='upper right', fontsize=10.5)
    tidy(ax)

    lstm_values = [f['lstm'] for f in folds]
    persistence_values = [f['persistence'] for f in folds]
    wins = sum(1 for a, b in zip(lstm_values, persistence_values) if a < b)

    # --- coverage ------------------------------------------------------------
    ax2 = fig.add_subplot(grid[1])
    xs = list(range(len(methods)))
    ax2.bar(xs, [m['picp'] for m in methods], 0.5,
            color=[m['colour'] for m in methods], zorder=3)
    ax2.axhline(NOMINAL, color=INK, linestyle='--', linewidth=1.2, zorder=4)
    ax2.set_xlim(-0.62, len(methods) - 0.38)
    ax2.text(-0.55, NOMINAL + 0.03, 'nominal 90%', ha='left', fontsize=10.5,
             color=INK)
    for x, method in zip(xs, methods):
        ax2.text(x, method['picp'] + 0.03, f'{method["picp"]:.0%}', ha='center',
                 fontsize=13, fontweight='bold', color=method['colour'])
    ax2.set_xticks(xs)
    ax2.set_xticklabels([m['label'] for m in methods])
    ax2.set_ylim(0, 1.14)
    ax2.set_ylabel('observed coverage')
    ax2.set_title('Does it cover 90%?', fontsize=12.5, pad=8, loc='left')
    tidy(ax2)

    # --- width, the reality check -------------------------------------------
    ax3 = fig.add_subplot(grid[2])
    bar_w = 0.34
    ax3.bar([x - bar_w / 2 for x in xs], [m['mpiw'] for m in methods], bar_w,
            color=[m['colour'] for m in methods], zorder=3, label='actual')
    ax3.bar([x + bar_w / 2 for x in xs], [m['implied'] for m in methods], bar_w,
            facecolor='none', edgecolor=INK, linewidth=1.1, hatch='///',
            zorder=3, label='needed for its own RMSE')
    ax3.set_xlim(-0.62, len(methods) - 0.38)
    ax3.set_ylim(0, max(m['mpiw'] for m in methods) * 1.30)
    for x, method in zip(xs, methods):
        note = (f'{method["ratio"]:.1f}× too wide' if method['ratio'] > 1
                else f'{1 / method["ratio"]:.1f}× too narrow')
        ax3.text(x, max(method['mpiw'], method['implied']) + 0.035, note,
                 ha='center', fontsize=10.5, fontweight='bold',
                 color=method['colour'])
    ax3.set_xticks(xs)
    ax3.set_xticklabels([m['label'] for m in methods])
    ax3.set_ylabel('width of 90% interval (million km²)')
    ax3.set_title('Is that interval any use?', fontsize=12.5, pad=8, loc='left')
    ax3.legend(frameon=False, loc='upper left', fontsize=9.5)
    tidy(ax3)

    # --- framing -------------------------------------------------------------
    fig.text(0.052, 0.955,
             'One-day pan-Arctic sea-ice extent: the skill holds up, the uncertainty does not',
             fontsize=16, fontweight='bold', color=INK, va='top')
    fig.text(0.052, 0.090,
             f'LSTM lower than persistence in {wins}/{len(folds)} folds, each retrained from 1989 up '
             'to its held-out year. Coverage and width measured on 2020–2023.',
             fontsize=9.5, color=MUTED, va='top')
    fig.text(0.052, 0.042,
             'The needed width is what a 90% interval would span if errors were Gaussian at that '
             'model\'s own RMSE, so it is the width each method would need to be honest about its '
             'own accuracy.',
             fontsize=9.5, color=MUTED, va='top')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / 'arctic-forecast-skill.png'
    fig.savefig(png_path, dpi=100, facecolor='white')
    plt.close(fig)

    from PIL import Image

    with Image.open(png_path) as image:
        image.convert('RGB').save(
            OUTPUT_DIR / 'arctic-forecast-skill.webp',
            format='WEBP', quality=90, method=6,
        )

    print(f'folds: {[f["year"] for f in folds]}, LSTM lower in {wins}/{len(folds)}')
    for method in methods:
        print(f'{method["label"].splitlines()[0]}: PICP {method["picp"]:.3f}, '
              f'interval width {method["mpiw"]:.4f} Mkm2, RMSE {method["rmse"]:.4f}')
    print(f'persistence RMSE {persistence_rmse:.4f}')
    print(png_path)
    print(OUTPUT_DIR / 'arctic-forecast-skill.webp')


if __name__ == '__main__':
    render()
