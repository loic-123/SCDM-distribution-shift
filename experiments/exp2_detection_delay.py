"""Experiment 2: Detection Delay Comparison.

Goal: Show that the multi-probe combined detector is at least as fast as
the best individual probe, and strictly faster for mixed shifts.

Protocol:
1. Same setup as Exp 1, plus a mixed shift.
2. Compare detection delays:
   - Each individual probe alone
   - The combined 3-probe monitor
   - Baselines: global KS, global MMD (if alibi-detect available)
3. Report Average Detection Delay (ADD) over 50 runs.
"""

import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from mssd.monitor import MultiScaleShiftMonitor
from mssd.probes.body_probe import BodyProbeKS
from mssd.probes.tail_probe import TailProbeCVaR
from mssd.probes.structure_probe import StructureProbe
from mssd.sequential.e_value import EValueCalibrator
from mssd.sequential.detector import SingleProbeDetector
from mssd.windowing import SlidingWindowManager
from mssd.data.synthetic import (
    generate_reference, generate_mean_shift, generate_tail_shift,
    generate_correlation_shift, generate_mixed_shift,
)
from experiments.plotting import (
    plot_detection_delay_bars, save_results_csv,
)


# Parameters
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


SHIFT_GENERATORS = {
    'Mean': lambda seed: generate_mean_shift(
        N_STREAM, N_FEATURES, T_SHIFT, delta=1.0,
        correlation=CORRELATION, seed=seed),
    'Tail': lambda seed: generate_tail_shift(
        N_STREAM, N_FEATURES, T_SHIFT, contamination_frac=0.05,
        tail_multiplier=5.0, correlation=CORRELATION, seed=seed),
    'Correlation': lambda seed: generate_correlation_shift(
        N_STREAM, N_FEATURES, T_SHIFT, new_correlation=0.7,
        correlation=CORRELATION, seed=seed),
    'Mixed': lambda seed: generate_mixed_shift(
        N_STREAM, N_FEATURES, T_SHIFT, mean_delta=0.5,
        contamination_frac=0.03, tail_multiplier=4.0,
        new_correlation=0.5, correlation=CORRELATION, seed=seed),
}


def run_combined_monitor(x_ref, x_stream, t_shift):
    """Run the combined 3-probe monitor and return detection delay."""
    monitor = MultiScaleShiftMonitor(
        window_size=WINDOW_SIZE, stride=STRIDE,
        alpha=ALPHA, n_permutations=N_PERMUTATIONS,
        bet_fraction=BET_FRACTION,
    )
    monitor.fit(x_ref)
    results = monitor.run_offline(x_stream, chunk_size=STRIDE)

    shift_window_idx = t_shift // STRIDE
    for r in results:
        if r['alarm'] and r['t'] >= shift_window_idx:
            return r['t'] - shift_window_idx
    return np.nan


def run_single_probe(probe_class, probe_kwargs, x_ref, x_stream, t_shift):
    """Run a single probe and return detection delay."""
    probe = probe_class(**probe_kwargs) if probe_kwargs else probe_class()
    probe.fit(x_ref)

    calibrator = EValueCalibrator(N_PERMUTATIONS, BET_FRACTION)
    calibrator.calibrate(probe, x_ref, WINDOW_SIZE)

    windower = SlidingWindowManager(WINDOW_SIZE, STRIDE)
    detector = SingleProbeDetector(probe, calibrator, alpha=ALPHA)

    shift_window_idx = t_shift // STRIDE
    window_idx = 0

    for i in range(0, len(x_stream), STRIDE):
        chunk = x_stream[i:i + STRIDE]
        window = windower.update(chunk)
        if window is not None:
            window_idx += 1
            result = detector.update(window)
            if result['alarm'] and window_idx >= shift_window_idx:
                return window_idx - shift_window_idx

    return np.nan


def run_experiment():
    """Run the full Experiment 2."""
    shift_types = list(SHIFT_GENERATORS.keys())

    methods = {
        'Body (KS) alone': (BodyProbeKS, {}),
        'Tails (CVaR) alone': (TailProbeCVaR, {'alpha': 0.05}),
        'Structure alone': (StructureProbe, {'method': 'frobenius'}),
        'MSSD Combined': None,  # special case
    }

    method_names = list(methods.keys())
    delays = {mn: {st: [] for st in shift_types} for mn in method_names}

    print("=" * 60)
    print("Experiment 2: Detection Delay Comparison")
    print("=" * 60)

    for shift_type in shift_types:
        print(f"\n--- {shift_type} shift ---")

        for run_id in tqdm(range(N_RUNS), desc=shift_type):
            seed_ref = 3000 + run_id
            seed_stream = 4000 + run_id

            x_ref = generate_reference(N_REF, N_FEATURES,
                                       correlation=CORRELATION, seed=seed_ref)
            x_stream = SHIFT_GENERATORS[shift_type](seed_stream)

            # Combined monitor
            delay_combined = run_combined_monitor(x_ref, x_stream, T_SHIFT)
            delays['MSSD Combined'][shift_type].append(delay_combined)

            # Individual probes
            for mn, probe_info in methods.items():
                if probe_info is None:
                    continue
                probe_class, probe_kwargs = probe_info
                delay = run_single_probe(
                    probe_class, probe_kwargs, x_ref, x_stream, T_SHIFT
                )
                delays[mn][shift_type].append(delay)

    # Compute summary
    delays_summary = {}
    for mn in method_names:
        delays_summary[mn] = {}
        for st in shift_types:
            arr = np.array(delays[mn][st])
            mean_d = np.nanmean(arr)
            std_d = np.nanstd(arr)
            rate = np.mean(~np.isnan(arr))
            delays_summary[mn][st] = (mean_d, std_d, rate)

    # Print table
    print("\n" + "=" * 60)
    print("RESULTS: Average Detection Delay (windows)")
    print("=" * 60)
    header = f"{'Method':<25}" + "".join(f"{st:<18}" for st in shift_types)
    print(header)
    print("-" * len(header))
    for mn in method_names:
        row = f"{mn:<25}"
        for st in shift_types:
            m, s, r = delays_summary[mn][st]
            if np.isnan(m):
                row += f"{'N/D':<18}"
            else:
                row += f"{m:.1f}+/-{s:.1f} ({r:.0%})  "
        print(row)

    # Generate bar chart
    print("\nGenerating plots...")
    bar_data = {
        mn: {st: (delays_summary[mn][st][0], delays_summary[mn][st][1])
             for st in shift_types}
        for mn in method_names
    }
    plot_detection_delay_bars(
        bar_data,
        title="Exp 2: Detection Delay Comparison",
        save_path="exp2_delay_bars.png"
    )

    # Save detailed results
    results_rows = []
    for mn in method_names:
        for st in shift_types:
            for run_id, d in enumerate(delays[mn][st]):
                results_rows.append({
                    'method': mn,
                    'shift_type': st,
                    'run_id': run_id,
                    'detection_delay': d,
                })
    save_results_csv(results_rows, "exp2_results.csv")

    print("\nExperiment 2 complete!")
    return delays_summary


if __name__ == '__main__':
    run_experiment()
