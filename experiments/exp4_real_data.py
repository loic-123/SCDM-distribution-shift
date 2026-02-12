"""Experiment 4: Real Data Validation.

Goal: Validate on natural distribution shift.

Protocol with Folktables:
1. Reference: ACS Income, California, 2014.
2. Stream: California 2015-2018 (concatenated chronologically).
3. Run the full monitor. Report alarms and diagnostics.

Protocol with Gas Sensor (alternative):
1. Reference: Batch 1.
2. Stream: Batches 2-10 in sequence.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from mssd.monitor import MultiScaleShiftMonitor
from experiments.plotting import (
    plot_wealth_trajectory, ensure_figures_dir, save_results_csv,
)
import matplotlib.pyplot as plt


WINDOW_SIZE = 200
STRIDE = 50
ALPHA = 0.05
N_PERMUTATIONS = 500
BET_FRACTION = 0.5


def run_folktables_experiment():
    """Run MSSD on Folktables ACS Income data."""
    print("=" * 60)
    print("Experiment 4a: Folktables ACS Income")
    print("=" * 60)

    try:
        from mssd.data.folktables import (
            load_folktables_income, prepare_folktables_stream,
        )
    except ImportError:
        print("folktables not installed. Skipping.")
        print("Install with: pip install folktables")
        return None

    print("Loading Folktables data...")
    data = load_folktables_income(states=['CA'],
                                  years=[2014, 2015, 2016, 2017, 2018])
    x_ref, x_stream, boundaries = prepare_folktables_stream(data, ref_year=2014)

    print(f"Reference: {x_ref.shape[0]} samples, {x_ref.shape[1]} features")
    print(f"Stream: {x_stream.shape[0]} samples")
    print(f"Year boundaries: {boundaries}")

    # Standardize (important for real data with varying scales)
    ref_mean = x_ref.mean(axis=0)
    ref_std = x_ref.std(axis=0) + 1e-10
    x_ref_std = (x_ref - ref_mean) / ref_std
    x_stream_std = (x_stream - ref_mean) / ref_std

    # Run monitor
    print("\nFitting monitor (this may take a few minutes)...")
    monitor = MultiScaleShiftMonitor(
        window_size=WINDOW_SIZE, stride=STRIDE,
        alpha=ALPHA, n_permutations=N_PERMUTATIONS,
        bet_fraction=BET_FRACTION,
    )
    monitor.fit(x_ref_std)

    print("Running on stream...")
    results = monitor.run_offline(x_stream_std, chunk_size=STRIDE)

    # Report results
    alarms = [r for r in results if r['alarm']]
    print(f"\nTotal windows: {len(results)}")
    print(f"Alarms raised: {len(alarms)}")

    if alarms:
        first_alarm = alarms[0]
        print(f"First alarm at window t={first_alarm['t']}")
        print(f"Probe e-values: {first_alarm['individual_e_values']}")
        print(f"Probe names: {first_alarm['probe_names']}")
        if 'diagnostic' in first_alarm:
            diag = first_alarm['diagnostic']
            probe_names = first_alarm['probe_names']
            print(f"Dominant probe: {probe_names[diag['dominant_probe']]}")
            print(f"Per-probe log-wealth: {diag['per_probe_log_wealth']}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    plot_wealth_trajectory(results, threshold=1.0 / ALPHA, ax=ax)
    ax.set_title('Exp 4a: MSSD on Folktables ACS Income (CA, 2014→2018)')

    # Mark year boundaries
    for b in boundaries[1:]:
        window_idx = b // STRIDE
        ax.axvline(x=window_idx, color='green', linestyle=':', alpha=0.5)

    ensure_figures_dir()
    fig.savefig(Path(__file__).parent / "figures" / "exp4_folktables.png",
                dpi=150, bbox_inches='tight')

    save_results_csv(results, "exp4_folktables_results.csv")
    print("Folktables experiment complete!")
    return results


def run_gas_sensor_experiment():
    """Run MSSD on Gas Sensor Array Drift data."""
    print("\n" + "=" * 60)
    print("Experiment 4b: Gas Sensor Array Drift")
    print("=" * 60)

    try:
        from mssd.data.gas_sensor import (
            load_gas_sensor_drift, prepare_gas_sensor_stream,
        )
    except ImportError as e:
        print(f"Error: {e}")
        return None

    try:
        data = load_gas_sensor_drift()
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Skipping Gas Sensor experiment.")
        return None

    x_ref, x_stream, boundaries = prepare_gas_sensor_stream(data, ref_batch=1)

    print(f"Reference (Batch 1): {x_ref.shape[0]} samples, {x_ref.shape[1]} features")
    print(f"Stream (Batches 2-10): {x_stream.shape[0]} samples")
    print(f"Batch boundaries: {boundaries}")

    # Standardize
    ref_mean = x_ref.mean(axis=0)
    ref_std = x_ref.std(axis=0) + 1e-10
    x_ref_std = (x_ref - ref_mean) / ref_std
    x_stream_std = (x_stream - ref_mean) / ref_std

    # Run monitor
    print("\nFitting monitor...")
    monitor = MultiScaleShiftMonitor(
        window_size=WINDOW_SIZE, stride=STRIDE,
        alpha=ALPHA, n_permutations=N_PERMUTATIONS,
        bet_fraction=BET_FRACTION,
    )
    monitor.fit(x_ref_std)

    print("Running on stream...")
    results = monitor.run_offline(x_stream_std, chunk_size=STRIDE)

    # Report
    alarms = [r for r in results if r['alarm']]
    print(f"\nTotal windows: {len(results)}")
    print(f"Alarms raised: {len(alarms)}")

    if alarms:
        first_alarm = alarms[0]
        print(f"First alarm at window t={first_alarm['t']}")
        if 'diagnostic' in first_alarm:
            diag = first_alarm['diagnostic']
            probe_names = first_alarm['probe_names']
            print(f"Dominant probe: {probe_names[diag['dominant_probe']]}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    plot_wealth_trajectory(results, threshold=1.0 / ALPHA, ax=ax)
    ax.set_title('Exp 4b: MSSD on Gas Sensor Array Drift')

    for b in boundaries[1:]:
        window_idx = b // STRIDE
        ax.axvline(x=window_idx, color='green', linestyle=':', alpha=0.5)

    ensure_figures_dir()
    fig.savefig(Path(__file__).parent / "figures" / "exp4_gas_sensor.png",
                dpi=150, bbox_inches='tight')

    save_results_csv(results, "exp4_gas_sensor_results.csv")
    print("Gas Sensor experiment complete!")
    return results


if __name__ == '__main__':
    run_folktables_experiment()
    run_gas_sensor_experiment()
