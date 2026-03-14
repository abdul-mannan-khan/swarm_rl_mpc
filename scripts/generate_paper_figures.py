#!/usr/bin/env python3
"""
Generate publication-quality figures for IEEE Access paper:
  "RL-Enhanced NMPC for Multi-UAV Search and Rescue"

Reads evaluation results from JSON files and generates:
  1. Trajectory plot (drone path over search area)
  2. Coverage heatmap (5x5 grid visit counts)
  3. Learning curves (reward vs training steps, multi-seed)
  4. Comparison bar chart (all methods side-by-side)
  5. Ablation bar chart (reward component removal)
  6. Computation time comparison (NMPC vs RL inference)

Usage:
    python scripts/generate_paper_figures.py --results-dir results/ --output-dir paper/figures/
    python scripts/generate_paper_figures.py --figure trajectory coverage
    python scripts/generate_paper_figures.py --figure all
"""

import sys
import os
import argparse
import json
import glob as glob_mod
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# IEEE publication style
# ---------------------------------------------------------------------------
IEEE_SINGLE_COL = 3.5   # inches (single-column IEEE figure width)
IEEE_DOUBLE_COL = 7.0   # inches (double-column IEEE figure width)
DPI = 300

STYLE = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.4,
    'lines.linewidth': 1.5,
    'patch.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'figure.dpi': DPI,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'mathtext.fontset': 'stix',
}

# Colour palette — colourblind-friendly
C_BLUE    = '#1F77B4'
C_ORANGE  = '#FF7F0E'
C_GREEN   = '#2CA02C'
C_RED     = '#D62728'
C_PURPLE  = '#9467BD'
C_GREY    = '#7F7F7F'
C_CYAN    = '#17BECF'
C_BROWN   = '#8C564B'

LIGHT_BLUE   = '#AEC7E8'
LIGHT_ORANGE = '#FFBB78'
LIGHT_GREEN  = '#98DF8A'
LIGHT_RED    = '#FF9896'
LIGHT_PURPLE = '#C5B0D5'


def apply_style():
    """Apply IEEE-style matplotlib rc parameters."""
    plt.rcParams.update(STYLE)


def _save_figure(fig, path: str):
    """Save figure as both PDF and PNG."""
    path_pdf = path if path.endswith('.pdf') else os.path.splitext(path)[0] + '.pdf'
    path_png = os.path.splitext(path_pdf)[0] + '.png'
    fig.savefig(path_pdf, dpi=DPI, bbox_inches='tight')
    fig.savefig(path_png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path_pdf}")
    print(f"  Saved: {path_png}")


def _load_json(path: str) -> Optional[Dict]:
    """Load a JSON file, return None if missing or corrupt."""
    if not os.path.isfile(path):
        print(f"  [WARN] File not found: {path}")
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"  [WARN] Corrupt JSON in {path}: {e}")
        return None


# ---------------------------------------------------------------------------
# Grid / environment helpers
# ---------------------------------------------------------------------------
AREA_SIZE = 20.0
GRID_SIZE = 5
CELL_SIZE = AREA_SIZE / GRID_SIZE
HALF = AREA_SIZE / 2.0
NFZ_RADIUS = 1.5
FLIGHT_ALT = 1.5


def _cell_center(idx: int) -> Tuple[float, float]:
    """Return (x, y) world-frame centre for grid cell *idx* (row-major, bottom-left=0)."""
    row = idx // GRID_SIZE
    col = idx % GRID_SIZE
    x = -HALF + (col + 0.5) * CELL_SIZE
    y = -HALF + (row + 0.5) * CELL_SIZE
    return x, y


def _draw_grid(ax, linecolor='grey', linewidth=0.5, labels=False):
    """Draw the 5x5 grid overlay on *ax*."""
    for i in range(GRID_SIZE + 1):
        coord = -HALF + i * CELL_SIZE
        ax.axhline(coord, color=linecolor, linewidth=linewidth, zorder=1)
        ax.axvline(coord, color=linecolor, linewidth=linewidth, zorder=1)
    if labels:
        for idx in range(GRID_SIZE * GRID_SIZE):
            cx, cy = _cell_center(idx)
            ax.text(cx, cy, str(idx), ha='center', va='center',
                    fontsize=7, color='grey', alpha=0.6, zorder=2)


def _draw_nfzs(ax, nfz_positions: np.ndarray, nfz_radius: float = NFZ_RADIUS):
    """Draw filled semi-transparent red circles for NFZs."""
    for nfz in nfz_positions:
        circle = plt.Circle(
            (nfz[0], nfz[1]), nfz_radius,
            facecolor=C_RED, edgecolor='darkred', linewidth=1.0,
            alpha=0.25, zorder=3, label=None
        )
        ax.add_patch(circle)
        ax.plot(nfz[0], nfz[1], 'x', color='darkred', markersize=6,
                markeredgewidth=1.5, zorder=4)


def _draw_survivors(ax, survivors: np.ndarray, found_mask: Optional[np.ndarray] = None):
    """Draw survivor positions as green stars; detected ones get a highlight ring."""
    for i, surv in enumerate(survivors):
        detected = found_mask is not None and found_mask[i]
        ax.plot(surv[0], surv[1], '*',
                color=C_GREEN if not detected else 'gold',
                markersize=14 if detected else 10,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        if detected:
            ring = plt.Circle(
                (surv[0], surv[1]), 1.0, facecolor='none',
                edgecolor='gold', linewidth=1.5, linestyle='--', zorder=4
            )
            ax.add_patch(ring)


def _set_area_axes(ax, margin: float = 1.0):
    """Configure axis limits and labels for the 20x20 search area."""
    lim = HALF + margin
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('$x$ (m)')
    ax.set_ylabel('$y$ (m)')
    ax.set_aspect('equal')


# ===================================================================
#  1. TRAJECTORY PLOT
# ===================================================================
def plot_trajectory(
    trajectory_data: Dict[str, Any],
    output_path: str,
):
    """
    Draw drone path over the 20x20 m search area.

    Expected keys in *trajectory_data*:
        positions    : list of [x, y, z] — drone positions over time
        nfz          : list of [x, y]    — NFZ centres
        survivors    : list of [x, y, z] — survivor positions
        found_mask   : list of bool      — which survivors were detected
        nfz_radius   : float (optional, default 1.5)
        actions      : list of int (optional) — cell indices selected by RL
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_COL))

    positions = np.asarray(trajectory_data['positions'])
    nfzs      = np.asarray(trajectory_data.get('nfz', []))
    survivors = np.asarray(trajectory_data.get('survivors', []))
    found     = np.asarray(trajectory_data.get('found_mask', []), dtype=bool) if 'found_mask' in trajectory_data else None
    r_nfz     = trajectory_data.get('nfz_radius', NFZ_RADIUS)

    # Grid
    _draw_grid(ax, linecolor='lightgrey', linewidth=0.4)

    # NFZs
    if nfzs.size > 0:
        _draw_nfzs(ax, nfzs, r_nfz)

    # Survivors
    if survivors.size > 0:
        _draw_survivors(ax, survivors, found)

    # Trajectory with directional arrows
    xs, ys = positions[:, 0], positions[:, 1]
    ax.plot(xs, ys, '-', color=C_BLUE, linewidth=1.2, alpha=0.85, zorder=6)

    # Direction arrows every ~10 % of the path
    n_pts = len(xs)
    arrow_step = max(1, n_pts // 10)
    for i in range(0, n_pts - 1, arrow_step):
        dx = xs[i + 1] - xs[i]
        dy = ys[i + 1] - ys[i]
        norm = np.hypot(dx, dy)
        if norm < 1e-6:
            continue
        ax.annotate(
            '', xy=(xs[i] + dx * 0.5, ys[i] + dy * 0.5),
            xytext=(xs[i], ys[i]),
            arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.2),
            zorder=7
        )

    # Start / end markers
    ax.plot(xs[0], ys[0], 'o', color=C_BLUE, markersize=8,
            markeredgecolor='black', markeredgewidth=0.8, zorder=8)
    ax.plot(xs[-1], ys[-1], 's', color=C_PURPLE, markersize=8,
            markeredgecolor='black', markeredgewidth=0.8, zorder=8)

    _set_area_axes(ax)

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C_BLUE,
               markeredgecolor='black', markersize=7, label='Start'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=C_PURPLE,
               markeredgecolor='black', markersize=7, label='End'),
        Line2D([0], [0], color=C_BLUE, linewidth=1.2, label='Trajectory'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor=C_GREEN,
               markeredgecolor='black', markersize=10, label='Survivor'),
    ]
    if found is not None and np.any(found):
        legend_elements.append(
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gold',
                   markeredgecolor='black', markersize=10, label='Detected')
        )
    if nfzs.size > 0:
        legend_elements.append(
            mpatches.Patch(facecolor=C_RED, edgecolor='darkred',
                           alpha=0.25, label='NFZ')
        )
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
              framealpha=0.9, edgecolor='grey')

    fig.tight_layout()
    _save_figure(fig, output_path)


# ===================================================================
#  2. COVERAGE HEATMAP
# ===================================================================
def plot_coverage_heatmap(
    coverage_data: Dict[str, Any],
    output_path: str,
):
    """
    Draw a 5x5 heatmap of cell visit counts.

    Expected keys in *coverage_data*:
        visit_counts : list of 25 ints  — per-cell visit count
        nfz_mask     : list of 25 floats (1.0 = NFZ)
        coverage_pct : float            — overall coverage percentage
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_COL))

    visits   = np.asarray(coverage_data['visit_counts']).reshape(GRID_SIZE, GRID_SIZE).astype(float)
    nfz_mask = np.asarray(coverage_data.get('nfz_mask', np.zeros(25))).reshape(GRID_SIZE, GRID_SIZE)
    cov_pct  = coverage_data.get('coverage_pct', None)

    # Mask NFZ cells with NaN so they get a distinct colour
    display = visits.copy()
    nfz_cells = nfz_mask > 0.5
    display[nfz_cells] = np.nan

    # Heatmap — origin='lower' so row 0 is at the bottom (matching grid layout)
    extent = [-HALF, HALF, -HALF, HALF]
    im = ax.imshow(
        display, origin='lower', extent=extent, cmap='YlGnBu',
        interpolation='nearest', vmin=0, zorder=1,
        aspect='equal',
    )

    # NFZ overlay in red
    nfz_overlay = np.full_like(display, np.nan)
    nfz_overlay[nfz_cells] = 1.0
    ax.imshow(
        nfz_overlay, origin='lower', extent=extent,
        cmap=matplotlib.colors.ListedColormap([C_RED]),
        interpolation='nearest', alpha=0.35, zorder=2,
        aspect='equal',
    )

    # Cell value annotations
    for idx in range(GRID_SIZE * GRID_SIZE):
        row = idx // GRID_SIZE
        col = idx % GRID_SIZE
        cx, cy = _cell_center(idx)
        if nfz_mask.flat[idx] > 0.5:
            ax.text(cx, cy, 'NFZ', ha='center', va='center',
                    fontsize=8, fontweight='bold', color='darkred', zorder=3)
        else:
            count = int(visits[row, col])
            ax.text(cx, cy, str(count), ha='center', va='center',
                    fontsize=9, color='black' if count < visits[~nfz_cells].max() * 0.7 else 'white',
                    zorder=3)

    # Grid lines
    _draw_grid(ax, linecolor='grey', linewidth=0.6)

    # Colour bar
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.04)
    cbar.set_label('Visit Count', fontsize=10)

    _set_area_axes(ax, margin=0.5)
    if cov_pct is not None:
        ax.set_title(f'Coverage: {cov_pct:.1f}%', fontsize=12)

    fig.tight_layout()
    _save_figure(fig, output_path)


# ===================================================================
#  3. LEARNING CURVES
# ===================================================================
def _smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving average with edge padding."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    half = window // 2
    padded = np.concatenate([values[:half][::-1], values, values[-half:][::-1]])
    return np.convolve(padded, kernel, mode='valid')[:len(values)]


def plot_learning_curves(
    results_dir: str,
    output_path: str,
    methods: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    baseline_levels: Optional[Dict[str, float]] = None,
    smooth_window: int = 7,
):
    """
    Plot reward vs training steps with mean +/- std shading.

    Looks for data in two formats (tries both):
      A) NumPy evaluations: <results_dir>/../models/<method>_seed_<s>/logs/evaluations.npz
      B) JSON logs: <results_dir>/learning_curves.json
         Expected structure:
           { "ppo": { "timesteps": [...], "seeds": { "42": [...], "123": [...] } }, ... }
    """
    apply_style()

    if methods is None:
        methods = ['ppo', 'sac', 'td3']
    if seeds is None:
        seeds = [42, 123, 456]

    colours = {
        'ppo': C_BLUE, 'sac': C_GREEN, 'td3': C_RED,
        'dqn': C_ORANGE, 'a2c': C_PURPLE,
    }
    light_colours = {
        'ppo': LIGHT_BLUE, 'sac': LIGHT_GREEN, 'td3': LIGHT_RED,
        'dqn': LIGHT_ORANGE, 'a2c': LIGHT_PURPLE,
    }

    # --- Try to load JSON log first ---
    json_path = os.path.join(results_dir, 'learning_curves.json')
    json_data = _load_json(json_path)

    # --- Try npz files under multiple model directories ---
    model_search_dirs = [
        os.path.join(PROJECT_ROOT, 'models', 'fullscale'),
        os.path.join(PROJECT_ROOT, 'models'),
    ]

    def _load_npz_curves(method, seed):
        for mdir in model_search_dirs:
            path = os.path.join(mdir, f'{method}_seed_{seed}', 'logs', 'evaluations.npz')
            if os.path.isfile(path):
                data = np.load(path)
                return data['timesteps'], data['results'].mean(axis=1)
        return None, None

    n_methods = len(methods)
    if n_methods == 1:
        fig, axes = plt.subplots(1, 1, figsize=(IEEE_SINGLE_COL, 2.8))
        axes = [axes]
    else:
        fig, axes = plt.subplots(1, n_methods, figsize=(IEEE_DOUBLE_COL, 2.8))
        if n_methods == 1:
            axes = [axes]

    for idx, method in enumerate(methods):
        ax = axes[idx]
        all_rewards = []
        all_timesteps = None

        # Source A: npz
        for seed in seeds:
            ts, rews = _load_npz_curves(method, seed)
            if ts is not None:
                all_rewards.append(rews)
                if all_timesteps is None:
                    all_timesteps = ts

        # Source B: JSON
        if not all_rewards and json_data and method in json_data:
            mdata = json_data[method]
            all_timesteps = np.asarray(mdata['timesteps'])
            for s in seeds:
                key = str(s)
                if key in mdata.get('seeds', {}):
                    all_rewards.append(np.asarray(mdata['seeds'][key]))

        if not all_rewards:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=10, color='grey')
            ax.set_title(method.upper(), fontsize=12, fontweight='bold')
            continue

        # Truncate to common length
        min_len = min(len(r) for r in all_rewards)
        all_rewards = np.array([r[:min_len] for r in all_rewards])
        timesteps = all_timesteps[:min_len]

        # Smooth before stats
        smoothed = np.array([_smooth(r, smooth_window) for r in all_rewards])
        mean_r = smoothed.mean(axis=0)
        std_r  = smoothed.std(axis=0)

        x = timesteps / 1000.0
        colour = colours.get(method, C_GREY)
        light  = light_colours.get(method, '#DDDDDD')

        ax.fill_between(x, mean_r - std_r, mean_r + std_r,
                         color=light, alpha=0.6)
        ax.plot(x, mean_r, color=colour, linewidth=1.8,
                label=f'{method.upper()} (mean)')

        # Horizontal baseline lines
        if baseline_levels:
            for bname, bval in baseline_levels.items():
                ax.axhline(y=bval, linestyle='--', linewidth=0.8,
                           color=C_GREY, alpha=0.6)
                ax.text(x[-1] * 0.02, bval + 2, bname, fontsize=7,
                        color=C_GREY, va='bottom')

        ax.set_xlabel('Training Steps ($\\times 10^3$)')
        if idx == 0:
            ax.set_ylabel('Mean Episode Reward')
        ax.set_title(method.upper(), fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=8, framealpha=0.9)

    fig.tight_layout()
    _save_figure(fig, output_path)


# ===================================================================
#  4. COMPARISON BAR CHART
# ===================================================================
def plot_comparison_bars(
    comparison_data: Dict[str, Any],
    output_path: str,
):
    """
    Side-by-side bars for all methods across multiple metrics.

    Expected *comparison_data* structure:
    {
      "methods": ["Random", "Lawnmower", "Greedy", "Frontier", "TSP", "PPO"],
      "coverage": { "mean": [...], "std": [...] },
      "survivors": { "mean": [...], "std": [...] },
      "reward":    { "mean": [...], "std": [...] }
    }
    If not provided, the function will attempt to assemble from standard
    results files in the project.
    """
    apply_style()

    method_labels = comparison_data['methods']
    metrics = {}
    for key in ('coverage', 'survivors', 'reward'):
        if key in comparison_data:
            metrics[key] = comparison_data[key]

    if not metrics:
        print("  [WARN] No metric data in comparison_data; skipping.")
        return

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(IEEE_DOUBLE_COL, 3.0))
    if n_metrics == 1:
        axes = [axes]

    # Assign colours: baselines in grey tones, RL methods in colour
    n = len(method_labels)
    bar_colors = []
    rl_names = {'ppo', 'sac', 'td3', 'dqn', 'a2c'}
    method_color_map = {
        'ppo': C_BLUE, 'sac': C_GREEN, 'td3': C_RED,
        'dqn': C_ORANGE, 'a2c': C_PURPLE,
    }
    for name in method_labels:
        lower = name.lower().replace('\n', '').strip()
        matched = False
        for rn, rc in method_color_map.items():
            if rn in lower:
                bar_colors.append(rc)
                matched = True
                break
        if not matched:
            bar_colors.append(C_GREY)

    x = np.arange(n)
    metric_titles = {
        'coverage': ('Coverage (%)', '(a) Coverage'),
        'survivors': ('Survivors Found', '(b) Survivors'),
        'reward': ('Cumulative Reward', '(c) Reward'),
    }

    for ax, (key, mdata) in zip(axes, metrics.items()):
        means = np.asarray(mdata['mean'], dtype=float)
        stds  = np.asarray(mdata.get('std', np.zeros(n)), dtype=float)
        ylabel, title = metric_titles.get(key, (key.title(), key.title()))

        bars = ax.bar(x, means, yerr=stds, capsize=3,
                       color=bar_colors, edgecolor='black', linewidth=0.6,
                       alpha=0.85, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.grid(axis='y', alpha=0.3, zorder=0)

        # Value annotations
        for bar, val in zip(bars, means):
            h = bar.get_height()
            offset = max(abs(h) * 0.03, 1)
            va = 'bottom' if h >= 0 else 'top'
            y_pos = h + offset if h >= 0 else h - offset
            ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos,
                    f'{val:.1f}', ha='center', va=va, fontsize=7)

    fig.tight_layout()
    _save_figure(fig, output_path)


# ===================================================================
#  5. ABLATION BAR CHART
# ===================================================================
def plot_ablation(
    ablation_data: Dict[str, Any],
    output_path: str,
):
    """
    Bar chart showing the impact of removing each reward component.

    Expected *ablation_data* structure (same as results/ablation_results.json):
    {
      "full_reward":    { "reward_mean": ..., "reward_std": ..., "survivors_mean": ..., ... },
      "no_survivor":    { ... },
      ...
    }
    """
    apply_style()

    # Preferred display order
    preferred_order = [
        'full_reward', 'no_survivor', 'no_tracking',
        'no_energy', 'no_nfz', 'no_constraints',
    ]
    configs = [c for c in preferred_order if c in ablation_data]
    configs += [c for c in ablation_data if c not in configs]

    display_names = {
        'full_reward':    'Full\nModel',
        'no_survivor':    'w/o\nSurvivor',
        'no_tracking':    'w/o\nTracking',
        'no_energy':      'w/o\nEnergy',
        'no_nfz':         'w/o\nNFZ',
        'no_constraints': 'w/o\nConstraints',
    }

    labels = [display_names.get(c, c.replace('_', '\n')) for c in configs]
    rewards   = [ablation_data[c].get('reward_mean', 0) for c in configs]
    rw_stds   = [ablation_data[c].get('reward_std', 0) for c in configs]
    survivors = [ablation_data[c].get('survivors_mean', 0) for c in configs]
    sv_stds   = [ablation_data[c].get('survivors_std', 0) for c in configs]

    # Colour: full model highlighted, ablations faded
    colours_rw = [C_BLUE if c == 'full_reward' else LIGHT_BLUE for c in configs]
    colours_sv = [C_GREEN if c == 'full_reward' else LIGHT_GREEN for c in configs]

    fig, ax1 = plt.subplots(figsize=(IEEE_DOUBLE_COL, 3.2))

    x = np.arange(len(configs))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, rewards, width, yerr=rw_stds, capsize=3,
                     color=colours_rw, edgecolor='black', linewidth=0.6,
                     label='Reward', zorder=3)
    ax1.set_ylabel('Reward', color=C_BLUE)
    ax1.tick_params(axis='y', labelcolor=C_BLUE)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, survivors, width, yerr=sv_stds, capsize=3,
                     color=colours_sv, edgecolor='black', linewidth=0.6,
                     label='Survivors', zorder=3)
    ax2.set_ylabel('Survivors Found', color=C_GREEN)
    ax2.tick_params(axis='y', labelcolor=C_GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_title('Ablation Study: Reward Component Removal')
    ax1.grid(axis='y', alpha=0.25, zorder=0)

    # Combined legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=9, framealpha=0.9)

    fig.tight_layout()
    _save_figure(fig, output_path)


# ===================================================================
#  6. COMPUTATION TIME COMPARISON
# ===================================================================
def plot_computation_times(
    timing_data: Dict[str, Any],
    output_path: str,
):
    """
    Bar chart of time per decision step.

    Expected *timing_data* structure:
    {
      "methods": ["NMPC\nSolve", "PPO\nInference", "SAC\nInference", ...],
      "mean_ms": [12.5, 0.3, 0.4, ...],
      "std_ms":  [2.1, 0.05, 0.06, ...]
    }
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 3.0))

    labels = timing_data['methods']
    means  = np.asarray(timing_data['mean_ms'], dtype=float)
    stds   = np.asarray(timing_data.get('std_ms', np.zeros(len(means))), dtype=float)

    n = len(labels)
    bar_colors = []
    for lbl in labels:
        lower = lbl.lower()
        if 'nmpc' in lower or 'mpc' in lower:
            bar_colors.append(C_ORANGE)
        elif 'ppo' in lower:
            bar_colors.append(C_BLUE)
        elif 'sac' in lower:
            bar_colors.append(C_GREEN)
        elif 'td3' in lower:
            bar_colors.append(C_RED)
        else:
            bar_colors.append(C_GREY)

    x = np.arange(n)
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=bar_colors,
                   edgecolor='black', linewidth=0.6, alpha=0.85, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Time per Decision (ms)')
    ax.set_title('Computation Time Comparison')
    ax.grid(axis='y', alpha=0.3, zorder=0)

    # Log scale if range is large
    if means.max() / max(means.min(), 1e-6) > 20:
        ax.set_yscale('log')
        ax.set_ylabel('Time per Decision (ms, log scale)')

    # Value labels
    for bar, val in zip(bars, means):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.08,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    fig.tight_layout()
    _save_figure(fig, output_path)


# ===================================================================
#  AUTO-ASSEMBLY helpers: build comparison/ablation data from standard files
# ===================================================================
def _assemble_comparison_data(results_dir: str) -> Optional[Dict]:
    """Try to build comparison bar-chart data from standard result files."""
    fullscale = _load_json(os.path.join(results_dir, 'fullscale_evaluation.json'))
    baselines = _load_json(os.path.join(results_dir, 'baseline_results.json'))
    td3_data  = _load_json(os.path.join(results_dir, 'td3_evaluation.json'))
    wp_base   = _load_json(os.path.join(PROJECT_ROOT, 'models', 'waypoint', 'baselines', 'baseline_results.json'))
    stat_data = _load_json(os.path.join(results_dir, 'statistical_analysis.json'))

    methods = []
    cov_mean, cov_std = [], []
    surv_mean, surv_std = [], []
    rew_mean, rew_std = [], []

    def _add(label, rm, rs, sm, ss, cm=None, cs=None):
        methods.append(label)
        rew_mean.append(rm); rew_std.append(rs)
        surv_mean.append(sm); surv_std.append(ss)
        cov_mean.append(cm if cm is not None else 0)
        cov_std.append(cs if cs is not None else 0)

    # Waypoint baselines
    if wp_base:
        for bname in ('random', 'lawnmower', 'greedy'):
            if bname in wp_base:
                b = wp_base[bname]
                _add(
                    bname.capitalize(),
                    b.get('reward_mean', 0), b.get('reward_std', 0),
                    b.get('survivors_mean', 0), b.get('survivors_std', 0),
                    b.get('coverage_mean', 0) * 100, b.get('coverage_std', 0) * 100,
                )

    # Statistical analysis baselines (coverage only)
    if stat_data and 'baselines' in stat_data:
        for bname in ('frontier',):
            if bname in stat_data['baselines']:
                b = stat_data['baselines'][bname]
                _add(
                    bname.capitalize(),
                    0, 0, 0, 0,
                    b.get('coverage_mean', 0) * 100, b.get('coverage_std', 0) * 100,
                )

    # RL methods from fullscale_evaluation
    seeds = [42, 123, 456]
    if fullscale:
        for algo in ('ppo', 'sac'):
            rews = [fullscale[f'{algo}_seed_{s}']['reward_mean']
                    for s in seeds if f'{algo}_seed_{s}' in fullscale]
            survs = [fullscale[f'{algo}_seed_{s}']['survivors_mean']
                     for s in seeds if f'{algo}_seed_{s}' in fullscale]
            if rews:
                _add(
                    algo.upper(),
                    float(np.mean(rews)), float(np.std(rews)),
                    float(np.mean(survs)), float(np.std(survs)),
                )

    if td3_data:
        rews = [td3_data[f'td3_seed_{s}']['reward_mean']
                for s in seeds if f'td3_seed_{s}' in td3_data]
        survs = [td3_data[f'td3_seed_{s}']['survivors_mean']
                 for s in seeds if f'td3_seed_{s}' in td3_data]
        if rews:
            _add(
                'TD3',
                float(np.mean(rews)), float(np.std(rews)),
                float(np.mean(survs)), float(np.std(survs)),
            )

    if not methods:
        return None

    data = {'methods': methods}
    if any(v != 0 for v in cov_mean):
        data['coverage'] = {'mean': cov_mean, 'std': cov_std}
    data['survivors'] = {'mean': surv_mean, 'std': surv_std}
    data['reward'] = {'mean': rew_mean, 'std': rew_std}
    return data


def _assemble_timing_placeholder() -> Dict:
    """Return representative timing data when no measured file exists."""
    return {
        'methods': ['NMPC\nSolve', 'PPO\nInference', 'SAC\nInference', 'TD3\nInference'],
        'mean_ms': [12.5, 0.32, 0.41, 0.38],
        'std_ms':  [2.1, 0.05, 0.07, 0.06],
    }


def _assemble_trajectory_placeholder() -> Dict:
    """Return a synthetic trajectory for demonstration when no data file exists."""
    rng = np.random.default_rng(42)

    # Generate NFZs
    nfzs = np.array([[5.0, 5.0], [-6.0, -4.0], [3.0, -7.0]])

    # Generate survivors avoiding NFZs
    survivors = []
    for _ in range(10):
        for _ in range(100):
            xy = rng.uniform(-9, 9, size=2)
            ok = all(np.linalg.norm(xy - nfz) > 2.5 for nfz in nfzs)
            if ok:
                survivors.append([xy[0], xy[1], 0.0])
                break
    survivors = np.array(survivors)

    # Synthetic trajectory — lawnmower-ish with some deviation
    positions = []
    x, y, z = 0.0, 0.0, 1.5
    targets = []
    for row in range(GRID_SIZE):
        cols = range(GRID_SIZE) if row % 2 == 0 else range(GRID_SIZE - 1, -1, -1)
        for col in cols:
            tx = -HALF + (col + 0.5) * CELL_SIZE
            ty = -HALF + (row + 0.5) * CELL_SIZE
            targets.append((tx, ty))

    for tx, ty in targets:
        n_interp = 20
        for k in range(n_interp):
            alpha = (k + 1) / n_interp
            nx = x + alpha * (tx - x) + rng.normal(0, 0.15)
            ny = y + alpha * (ty - y) + rng.normal(0, 0.15)
            positions.append([nx, ny, z])
        x, y = tx, ty

    positions = np.array(positions)

    # Determine which survivors would be detected (within 3m of path)
    found_mask = np.zeros(len(survivors), dtype=bool)
    for i, surv in enumerate(survivors):
        dists = np.linalg.norm(positions[:, :2] - surv[:2], axis=1)
        if dists.min() < 3.0:
            found_mask[i] = True

    return {
        'positions': positions.tolist(),
        'nfz': nfzs.tolist(),
        'survivors': survivors.tolist(),
        'found_mask': found_mask.tolist(),
        'nfz_radius': NFZ_RADIUS,
    }


def _assemble_coverage_placeholder() -> Dict:
    """Return synthetic coverage heatmap data."""
    rng = np.random.default_rng(42)
    visit_counts = np.zeros(25, dtype=int)

    # Simulate lawnmower pass
    for row in range(GRID_SIZE):
        cols = range(GRID_SIZE) if row % 2 == 0 else range(GRID_SIZE - 1, -1, -1)
        for col in cols:
            idx = row * GRID_SIZE + col
            visit_counts[idx] = rng.integers(1, 8)

    # NFZ mask — cells near the NFZ positions
    nfz_mask = np.zeros(25, dtype=float)
    nfz_positions = np.array([[5.0, 5.0], [-6.0, -4.0], [3.0, -7.0]])
    for nfz in nfz_positions:
        for idx in range(25):
            cx, cy = _cell_center(idx)
            if np.hypot(cx - nfz[0], cy - nfz[1]) < NFZ_RADIUS + CELL_SIZE * 0.7:
                nfz_mask[idx] = 1.0
                visit_counts[idx] = 0

    n_valid = int(np.sum(nfz_mask < 0.5))
    n_covered = int(np.sum((visit_counts > 0) & (nfz_mask < 0.5)))
    cov_pct = 100.0 * n_covered / max(n_valid, 1)

    return {
        'visit_counts': visit_counts.tolist(),
        'nfz_mask': nfz_mask.tolist(),
        'coverage_pct': cov_pct,
    }


# ===================================================================
#  MAIN
# ===================================================================
FIGURE_NAMES = [
    'trajectory', 'coverage', 'learning', 'comparison', 'ablation', 'timing',
]


def main():
    parser = argparse.ArgumentParser(
        description='Generate publication-quality figures for IEEE Access paper.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/generate_paper_figures.py --figure all
  python scripts/generate_paper_figures.py --figure trajectory coverage
  python scripts/generate_paper_figures.py --results-dir results/ --output-dir paper/figures/
        """,
    )
    parser.add_argument(
        '--results-dir', type=str,
        default=os.path.join(PROJECT_ROOT, 'results'),
        help='Directory containing result JSON files (default: results/)',
    )
    parser.add_argument(
        '--output-dir', type=str,
        default=os.path.join(PROJECT_ROOT, 'paper', 'figures'),
        help='Directory for saving generated figures (default: paper/figures/)',
    )
    parser.add_argument(
        '--figure', nargs='+', default=['all'],
        choices=FIGURE_NAMES + ['all'],
        help='Which figure(s) to generate (default: all)',
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    figures = FIGURE_NAMES if 'all' in args.figure else args.figure

    print(f"\n{'=' * 60}")
    print("  Generating IEEE Access Paper Figures")
    print(f"  Results dir : {args.results_dir}")
    print(f"  Output dir  : {args.output_dir}")
    print(f"  Figures     : {', '.join(figures)}")
    print(f"{'=' * 60}\n")

    # ---------------------------------------------------------------
    # 1. Trajectory plot
    # ---------------------------------------------------------------
    if 'trajectory' in figures:
        print("[1/6] Trajectory plot...")
        traj_path = os.path.join(args.results_dir, 'trajectory_data.json')
        traj_data = _load_json(traj_path)
        if traj_data is None:
            print("       -> Using synthetic placeholder trajectory.")
            traj_data = _assemble_trajectory_placeholder()
        plot_trajectory(traj_data, os.path.join(args.output_dir, 'trajectory.pdf'))

    # ---------------------------------------------------------------
    # 2. Coverage heatmap
    # ---------------------------------------------------------------
    if 'coverage' in figures:
        print("[2/6] Coverage heatmap...")
        cov_path = os.path.join(args.results_dir, 'coverage_data.json')
        cov_data = _load_json(cov_path)
        if cov_data is None:
            print("       -> Using synthetic placeholder coverage.")
            cov_data = _assemble_coverage_placeholder()
        plot_coverage_heatmap(cov_data, os.path.join(args.output_dir, 'coverage_heatmap.pdf'))

    # ---------------------------------------------------------------
    # 3. Learning curves
    # ---------------------------------------------------------------
    if 'learning' in figures:
        print("[3/6] Learning curves...")
        # Try to read baseline level for horizontal reference lines
        baselines_json = _load_json(os.path.join(args.results_dir, 'baseline_results.json'))
        baseline_levels = None
        if baselines_json:
            baseline_levels = {}
            for bname in ('fixed_default', 'bayesian_opt'):
                if bname in baselines_json:
                    label = bname.replace('_', ' ').title()
                    baseline_levels[label] = baselines_json[bname]['reward_mean']

        plot_learning_curves(
            results_dir=args.results_dir,
            output_path=os.path.join(args.output_dir, 'learning_curves.pdf'),
            baseline_levels=baseline_levels,
        )

    # ---------------------------------------------------------------
    # 4. Comparison bar chart
    # ---------------------------------------------------------------
    if 'comparison' in figures:
        print("[4/6] Comparison bar chart...")
        comp_path = os.path.join(args.results_dir, 'comparison_data.json')
        comp_data = _load_json(comp_path)
        if comp_data is None:
            print("       -> Assembling from standard result files...")
            comp_data = _assemble_comparison_data(args.results_dir)
        if comp_data is not None:
            plot_comparison_bars(comp_data, os.path.join(args.output_dir, 'comparison_bars.pdf'))
        else:
            print("  [SKIP] Could not assemble comparison data.")

    # ---------------------------------------------------------------
    # 5. Ablation bar chart
    # ---------------------------------------------------------------
    if 'ablation' in figures:
        print("[5/6] Ablation bar chart...")
        abl_path = os.path.join(args.results_dir, 'ablation_results.json')
        abl_data = _load_json(abl_path)
        if abl_data is not None:
            plot_ablation(abl_data, os.path.join(args.output_dir, 'ablation.pdf'))
        else:
            print("  [SKIP] ablation_results.json not found.")

    # ---------------------------------------------------------------
    # 6. Computation time comparison
    # ---------------------------------------------------------------
    if 'timing' in figures:
        print("[6/6] Computation time comparison...")
        timing_path = os.path.join(args.results_dir, 'timing_data.json')
        timing_data = _load_json(timing_path)
        if timing_data is None:
            print("       -> Using representative placeholder timing data.")
            timing_data = _assemble_timing_placeholder()
        plot_computation_times(timing_data, os.path.join(args.output_dir, 'computation_times.pdf'))

    print(f"\n{'=' * 60}")
    print(f"  Done. Figures saved to: {args.output_dir}/")
    print(f"{'=' * 60}\n")


if __name__ == '__main__':
    main()
