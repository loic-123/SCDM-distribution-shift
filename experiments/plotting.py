"""Shared plotting functions for MSSD experiments."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


FIGURES_DIR = Path(__file__).parent / "figures"


def ensure_figures_dir():
    """Create figures directory if it doesn't exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_e_value_trajectories(results_list: list, probe_names: list,
                              title: str = "", ax=None, threshold: float = 20.0):
    """Plot e-value accumulation (wealth) over time for multiple probes.

    Parameters
    ----------
    results_list : list of list of dict
        One list of result dicts per probe.
    probe_names : list of str
    title : str
    ax : matplotlib Axes or None
    threshold : float
        Detection threshold (1/alpha).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    for results, name in zip(results_list, probe_names):
        if not results:
            continue
        ts = [r['t'] for r in results]
        log_wealth = [r['log_wealth'] for r in results]
        ax.plot(ts, log_wealth, label=name, linewidth=1.5)

    ax.axhline(y=np.log(threshold), color='red', linestyle='--',
               label=f'Threshold (log(1/α)={np.log(threshold):.1f})', alpha=0.7)
    ax.set_xlabel('Window index')
    ax.set_ylabel('Log-wealth')
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_wealth_trajectory(results: list, threshold: float = 20.0,
                           probe_names: list = None, ax=None):
    """Plot combined and per-probe wealth over time.

    Parameters
    ----------
    results : list of dict
        Results from MultiScaleShiftMonitor.run_offline().
    threshold : float
    probe_names : list of str or None
    ax : matplotlib Axes or None
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    ts = [r['t'] for r in results]
    log_wealth = [r['log_wealth'] for r in results]
    ax.plot(ts, log_wealth, 'k-', linewidth=2, label='Combined')

    ax.axhline(y=np.log(threshold), color='red', linestyle='--',
               label='Threshold', alpha=0.7)

    # Mark alarm
    alarm_ts = [r['t'] for r in results if r['alarm']]
    if alarm_ts:
        ax.axvline(x=alarm_ts[0], color='red', linestyle=':', alpha=0.5,
                   label=f'Alarm at t={alarm_ts[0]}')

    ax.set_xlabel('Window index')
    ax.set_ylabel('Log-wealth')
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_detection_delay_heatmap(delay_matrix: np.ndarray,
                                 shift_types: list, probe_names: list,
                                 title: str = "Detection Delay (mean windows)",
                                 save_path: str = None):
    """3x3 heatmap of detection delays.

    Parameters
    ----------
    delay_matrix : np.ndarray, shape (n_shifts, n_probes)
        Mean detection delay for each (shift_type, probe) pair.
        NaN means no detection.
    shift_types : list of str
        Row labels.
    probe_names : list of str
        Column labels.
    title : str
    save_path : str or None
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Replace NaN with a large value for display
    display_matrix = delay_matrix.copy()
    mask = np.isnan(display_matrix)

    sns.heatmap(display_matrix, annot=True, fmt='.0f', cmap='YlOrRd_r',
                xticklabels=probe_names, yticklabels=shift_types,
                mask=mask, ax=ax, cbar_kws={'label': 'Detection delay (windows)'},
                linewidths=0.5)

    # Mark NaN cells
    for i in range(len(shift_types)):
        for j in range(len(probe_names)):
            if mask[i, j]:
                ax.text(j + 0.5, i + 0.5, 'N/D', ha='center', va='center',
                        fontsize=12, color='gray')

    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        ensure_figures_dir()
        fig.savefig(FIGURES_DIR / save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_detection_delay_bars(delays_dict: dict, title: str = "",
                              save_path: str = None):
    """Grouped bar chart comparing detection delays across methods.

    Parameters
    ----------
    delays_dict : dict
        Keys = method names, values = dict with keys = shift types,
        values = (mean_delay, std_delay) tuples.
    title : str
    save_path : str or None
    """
    methods = list(delays_dict.keys())
    shift_types = list(delays_dict[methods[0]].keys())
    n_methods = len(methods)
    n_shifts = len(shift_types)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(n_shifts)
    width = 0.8 / n_methods

    for i, method in enumerate(methods):
        means = [delays_dict[method][st][0] for st in shift_types]
        stds = [delays_dict[method][st][1] for st in shift_types]
        ax.bar(x + i * width, means, width, yerr=stds,
               label=method, capsize=3)

    ax.set_xlabel('Shift Type')
    ax.set_ylabel('Average Detection Delay (windows)')
    ax.set_title(title or 'Detection Delay Comparison')
    ax.set_xticks(x + width * (n_methods - 1) / 2)
    ax.set_xticklabels(shift_types)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if save_path:
        ensure_figures_dir()
        fig.savefig(FIGURES_DIR / save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_probe_trajectories_grid(all_results: dict, shift_types: list,
                                 probe_names: list, threshold: float = 20.0,
                                 save_path: str = None):
    """3x3 grid of e-value trajectory plots.

    Rows = shift types, Columns = probes.

    Parameters
    ----------
    all_results : dict
        Keys = (shift_type, probe_name), values = list of result dicts
        from a single representative run.
    shift_types : list of str
    probe_names : list of str
    threshold : float
    save_path : str or None
    """
    n_rows = len(shift_types)
    n_cols = len(probe_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows),
                             sharex=True, sharey=True)

    for i, st in enumerate(shift_types):
        for j, pn in enumerate(probe_names):
            ax = axes[i, j]
            results = all_results.get((st, pn), [])
            if results:
                ts = [r['t'] for r in results]
                lw = [r['log_wealth'] for r in results]
                ax.plot(ts, lw, linewidth=1.5)

            ax.axhline(y=np.log(threshold), color='red', linestyle='--',
                       alpha=0.5, linewidth=1)
            ax.grid(True, alpha=0.2)

            if i == 0:
                ax.set_title(pn, fontsize=10)
            if j == 0:
                ax.set_ylabel(st, fontsize=10)

    fig.suptitle('E-value Accumulation: Shift Type vs Probe', fontsize=13, y=1.02)
    plt.tight_layout()

    if save_path:
        ensure_figures_dir()
        fig.savefig(FIGURES_DIR / save_path, dpi=150, bbox_inches='tight')

    return fig


def save_results_csv(results: list, filename: str):
    """Save experiment results to CSV.

    Parameters
    ----------
    results : list of dict
    filename : str
    """
    ensure_figures_dir()
    df = pd.DataFrame(results)
    path = FIGURES_DIR / filename
    df.to_csv(path, index=False)
    print(f"Results saved to {path}")
    return path
