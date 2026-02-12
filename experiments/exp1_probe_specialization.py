"""Experiment 1: Probe Specialization.

Goal: Demonstrate that each probe detects the shift type it's designed for,
while other probes are blind or slow.

Protocol:
1. Generate reference: 1000 samples, 10 features, moderate correlation (0.3).
2. For each shift type (mean, tail, correlation):
   a. Generate stream: 2000 samples, shift at t=500.
   b. Run each probe individually.
   c. Record detection delay (windows from shift onset to alarm).
3. Repeat 50 times. Report mean +/- std detection delay.
"""

import sys
import copy
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mssd.probes.body_probe import BodyProbeKS
from mssd.probes.tail_probe import TailProbeCVaR
from mssd.probes.structure_probe import StructureProbe
from mssd.sequential.e_value import EValueCalibrator
from mssd.sequential.detector import SingleProbeDetector
from mssd.windowing import SlidingWindowManager
from mssd.data.synthetic import (
    generate_reference, generate_mean_shift,
    generate_tail_shift, generate_correlation_shift,
)
from experiments.plotting import (
    plot_detection_delay_heatmap, plot_probe_trajectories_grid,
    save_results_csv,
)


# Experiment parameters
N_REF = 1000
N_FEATURES = 10
N_STREAM = 2000
T_SHIFT = 500
CORRELATION = 0.3
WINDOW_SIZE = 200
STRIDE = 50
N_RUNS = 50
N_PERMUTATIONS = 500
ALPHA = 0.05
BET_FRACTION = 0.5


def make_probes():
    """Create fresh probe instances."""
    return {
        'Body (KS)': BodyProbeKS(),
        'Tails (CVaR)': TailProbeCVaR(alpha=0.05),
        'Structure': StructureProbe(method='frobenius'),
    }


SHIFT_GENERATORS = {
    'Mean shift': lambda seed: generate_mean_shift(
        N_STREAM, N_FEATURES, T_SHIFT, delta=1.0,
        correlation=CORRELATION, seed=seed
    ),
    'Tail shift': lambda seed: generate_tail_shift(
        N_STREAM, N_FEATURES, T_SHIFT, contamination_frac=0.05,
        tail_multiplier=5.0, correlation=CORRELATION, seed=seed
    ),
    'Correlation shift': lambda seed: generate_correlation_shift(
        N_STREAM, N_FEATURES, T_SHIFT, new_correlation=0.7,
        correlation=CORRELATION, seed=seed
    ),
}


def run_single_probe_on_stream(probe, calibrator, x_stream,
                               window_size, stride, t_shift):
    """Run a single probe on a stream and return detection delay.

    Returns
    -------
    delay : float or np.nan
        Number of windows from shift onset to first alarm.
        np.nan if no alarm was raised.
    history : list of dict
        Full detection history.
    """
    windower = SlidingWindowManager(window_size, stride)
    detector = SingleProbeDetector(probe, calibrator, alpha=ALPHA)

    # Compute the window index at which shift samples first appear
    # Shift starts at sample t_shift, first window containing shift data
    # is approximately t_shift / stride
    shift_window_idx = t_shift // stride

    history = []
    window_idx = 0

    for i in range(0, len(x_stream), stride):
        chunk = x_stream[i:i + stride]
        window = windower.update(chunk)
        if window is not None:
            window_idx += 1
            result = detector.update(window)
            result['window_idx'] = window_idx
            history.append(result)

            if result['alarm'] and window_idx >= shift_window_idx:
                delay = window_idx - shift_window_idx
                return delay, history

    return np.nan, history


def run_experiment():
    """Run the full Experiment 1."""
    shift_types = list(SHIFT_GENERATORS.keys())
    probe_names = list(make_probes().keys())

    # Results storage
    delays = np.full((len(shift_types), len(probe_names), N_RUNS), np.nan)
    trajectory_examples = {}

    print("=" * 60)
    print("Experiment 1: Probe Specialization")
    print("=" * 60)

    for si, shift_type in enumerate(shift_types):
        print(f"\n--- {shift_type} ---")

        for run_id in tqdm(range(N_RUNS), desc=shift_type):
            seed_ref = 1000 + run_id
            seed_stream = 2000 + run_id

            # Generate fresh reference and stream
            x_ref = generate_reference(N_REF, N_FEATURES,
                                       correlation=CORRELATION, seed=seed_ref)
            x_stream = SHIFT_GENERATORS[shift_type](seed_stream)

            for pi, (probe_name, probe) in enumerate(make_probes().items()):
                # Fit probe and calibrate
                probe.fit(x_ref)
                calibrator = EValueCalibrator(N_PERMUTATIONS, BET_FRACTION)
                calibrator.calibrate(probe, x_ref, WINDOW_SIZE)

                # Run
                delay, history = run_single_probe_on_stream(
                    probe, calibrator, x_stream, WINDOW_SIZE, STRIDE, T_SHIFT
                )
                delays[si, pi, run_id] = delay

                # Save one example trajectory for plotting
                if run_id == 0:
                    trajectory_examples[(shift_type, probe_name)] = history

    # Compute summary statistics
    mean_delays = np.nanmean(delays, axis=2)
    std_delays = np.nanstd(delays, axis=2)
    detection_rate = np.mean(~np.isnan(delays), axis=2)

    # Print results table
    print("\n" + "=" * 60)
    print("RESULTS: Mean Detection Delay (windows)")
    print("=" * 60)
    header = f"{'Shift Type':<20}" + "".join(f"{pn:<15}" for pn in probe_names)
    print(header)
    print("-" * len(header))
    for si, st in enumerate(shift_types):
        row = f"{st:<20}"
        for pi in range(len(probe_names)):
            m = mean_delays[si, pi]
            s = std_delays[si, pi]
            r = detection_rate[si, pi]
            if np.isnan(m):
                row += f"{'N/D':<15}"
            else:
                row += f"{m:.1f}+/-{s:.1f} ({r:.0%})"
                row += " " * max(0, 15 - len(f"{m:.1f}+/-{s:.1f} ({r:.0%})"))
        print(row)

    # Generate plots
    print("\nGenerating plots...")

    # 3x3 heatmap
    fig_heatmap = plot_detection_delay_heatmap(
        mean_delays, shift_types, probe_names,
        title="Exp 1: Mean Detection Delay (windows)",
        save_path="exp1_heatmap.png"
    )

    # 3x3 trajectory grid
    fig_grid = plot_probe_trajectories_grid(
        trajectory_examples, shift_types, probe_names,
        threshold=1.0 / ALPHA,
        save_path="exp1_trajectories.png"
    )

    # Save detailed results
    results_rows = []
    for si, st in enumerate(shift_types):
        for pi, pn in enumerate(probe_names):
            for run_id in range(N_RUNS):
                results_rows.append({
                    'shift_type': st,
                    'probe_name': pn,
                    'run_id': run_id,
                    'detection_delay': delays[si, pi, run_id],
                })
    save_results_csv(results_rows, "exp1_results.csv")

    print("\nExperiment 1 complete!")
    return mean_delays, std_delays, detection_rate


if __name__ == '__main__':
    run_experiment()
