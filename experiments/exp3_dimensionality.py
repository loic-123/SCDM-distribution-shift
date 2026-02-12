"""Experiment 3: Dimensionality Effect.

Goal: How does performance scale with the number of features?

Protocol:
1. Fix shift type (tail shift, the hardest case).
2. Vary n_features in {10, 50, 100, 200}.
3. Run all probes. Record detection delay.
"""

import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from mssd.probes.body_probe import BodyProbeKS, BodyProbeMMD
from mssd.probes.tail_probe import TailProbeCVaR
from mssd.probes.structure_probe import StructureProbe
from mssd.sequential.e_value import EValueCalibrator
from mssd.sequential.detector import SingleProbeDetector
from mssd.windowing import SlidingWindowManager
from mssd.data.synthetic import generate_reference, generate_tail_shift
from experiments.plotting import save_results_csv, ensure_figures_dir

import matplotlib.pyplot as plt


# Parameters
N_REF = 1000
N_STREAM = 2000
T_SHIFT = 500
CORRELATION = 0.3
WINDOW_SIZE = 200
STRIDE = 50
N_RUNS = 20  # fewer runs due to computational cost at high d
N_PERMUTATIONS = 300
ALPHA = 0.05
BET_FRACTION = 0.5

DIMENSIONS = [10, 50, 100, 200]


def make_probes(n_features):
    """Create probes appropriate for the dimensionality."""
    probes = {
        'Body (KS)': BodyProbeKS(),
        'Tails (CVaR)': TailProbeCVaR(alpha=0.05),
    }

    # Use Frobenius for d <= 50, spectral for d > 50
    if n_features <= 50:
        probes['Structure (Frob)'] = StructureProbe(method='frobenius')
    else:
        probes['Structure (Spectral)'] = StructureProbe(
            method='spectral', n_eigenvalues=min(10, n_features)
        )

    # Add MMD for d > 20
    if n_features > 20:
        probes['Body (MMD)'] = BodyProbeMMD(subsample_ref=500)

    return probes


def run_single(probe, calibrator, x_stream, t_shift):
    """Run single probe on stream, return detection delay."""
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
    """Run the full Experiment 3."""
    print("=" * 60)
    print("Experiment 3: Dimensionality Effect")
    print("=" * 60)

    all_results = []

    for n_features in DIMENSIONS:
        print(f"\n--- d = {n_features} ---")
        probes = make_probes(n_features)

        for run_id in tqdm(range(N_RUNS), desc=f"d={n_features}"):
            seed_ref = 5000 + run_id
            seed_stream = 6000 + run_id

            x_ref = generate_reference(N_REF, n_features,
                                       correlation=CORRELATION, seed=seed_ref)
            x_stream = generate_tail_shift(
                N_STREAM, n_features, T_SHIFT,
                contamination_frac=0.05, tail_multiplier=5.0,
                correlation=CORRELATION, seed=seed_stream,
            )

            for probe_name, probe in probes.items():
                probe.fit(x_ref)
                calibrator = EValueCalibrator(N_PERMUTATIONS, BET_FRACTION)
                calibrator.calibrate(probe, x_ref, WINDOW_SIZE)

                delay = run_single(probe, calibrator, x_stream, T_SHIFT)
                all_results.append({
                    'n_features': n_features,
                    'probe_name': probe_name,
                    'run_id': run_id,
                    'detection_delay': delay,
                })

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS: Mean Detection Delay by Dimensionality")
    print("=" * 60)

    probe_names_all = sorted(set(r['probe_name'] for r in all_results))
    for pn in probe_names_all:
        print(f"\n{pn}:")
        for d in DIMENSIONS:
            delays = [r['detection_delay'] for r in all_results
                      if r['n_features'] == d and r['probe_name'] == pn]
            if delays:
                arr = np.array(delays)
                m = np.nanmean(arr)
                s = np.nanstd(arr)
                rate = np.mean(~np.isnan(arr))
                print(f"  d={d:>4}: {m:.1f} +/- {s:.1f} (rate={rate:.0%})")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    for pn in probe_names_all:
        dims_present = []
        means = []
        stds = []
        for d in DIMENSIONS:
            delays = [r['detection_delay'] for r in all_results
                      if r['n_features'] == d and r['probe_name'] == pn]
            if delays:
                arr = np.array(delays)
                dims_present.append(d)
                means.append(np.nanmean(arr))
                stds.append(np.nanstd(arr))
        if dims_present:
            ax.errorbar(dims_present, means, yerr=stds, marker='o',
                        label=pn, capsize=4)

    ax.set_xlabel('Number of features (d)')
    ax.set_ylabel('Detection delay (windows)')
    ax.set_title('Exp 3: Dimensionality Effect on Tail Shift Detection')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    ensure_figures_dir()
    fig.savefig(Path(__file__).parent / "figures" / "exp3_dimensionality.png",
                dpi=150, bbox_inches='tight')

    save_results_csv(all_results, "exp3_results.csv")
    print("\nExperiment 3 complete!")
    return all_results


if __name__ == '__main__':
    run_experiment()
