"""Main orchestrator: combines probes, calibration, windowing, and sequential testing."""

from typing import Optional
import numpy as np

from mssd.windowing import SlidingWindowManager
from mssd.probes.body_probe import BodyProbeKS
from mssd.probes.tail_probe import TailProbeCVaR
from mssd.probes.structure_probe import StructureProbe
from mssd.sequential.e_value import EValueCalibrator
from mssd.sequential.merger import EValueMerger


class MultiScaleShiftMonitor:
    """Main orchestrator for multi-scale sequential shift detection.

    Combines three probes (body, tails, structure), each producing e-values
    that are merged into a single sequential test with false alarm control.

    Parameters
    ----------
    probes : list of BaseProbe or None
        Default: [BodyProbeKS(), TailProbeCVaR(), StructureProbe()]
    window_size : int
        Default: 200
    stride : int
        Default: 50
    alpha : float
        False alarm rate. Default: 0.05
    weights : list of float or None
        Probe weights for merging. Default: equal.
    n_permutations : int
        For e-value calibration. Default: 500.
    bet_fraction : float
        Betting fraction for e-values. Default: 0.5.
    """

    def __init__(self, probes=None, window_size=200, stride=50,
                 alpha=0.05, weights=None, n_permutations=500,
                 bet_fraction=0.5):
        if probes is None:
            probes = [BodyProbeKS(), TailProbeCVaR(), StructureProbe()]

        self.probes = probes
        self.window_size = window_size
        self.windower = SlidingWindowManager(window_size, stride)
        self.calibrators = [
            EValueCalibrator(n_permutations, bet_fraction)
            for _ in probes
        ]
        self.merger = EValueMerger(
            weights=weights, n_probes=len(probes), alpha=alpha
        )
        self.alpha = alpha

    def fit(self, x_ref: np.ndarray) -> 'MultiScaleShiftMonitor':
        """Fit on reference data.

        1. Fit each probe on x_ref.
        2. Calibrate each probe's e-value via permutation.

        Parameters
        ----------
        x_ref : np.ndarray, shape (n_ref, n_features)
            Reference data. Should have at least 2 * window_size samples.

        Returns
        -------
        self
        """
        if len(x_ref) < 2 * self.window_size:
            raise ValueError(
                f"Reference data ({len(x_ref)} samples) should have at least "
                f"2 * window_size ({2 * self.window_size}) samples."
            )

        for probe in self.probes:
            probe.fit(x_ref)

        for probe, calibrator in zip(self.probes, self.calibrators):
            calibrator.calibrate(probe, x_ref, self.window_size)

        return self

    def update(self, x_new: np.ndarray) -> Optional[dict]:
        """Feed new data point(s). Returns result dict if window completed.

        Parameters
        ----------
        x_new : np.ndarray
            Shape (n_features,) or (n_samples, n_features)

        Returns
        -------
        result : dict or None
            If a full window was completed, returns detection result.
            Keys: 'alarm', 'e_combined', 'log_wealth', 'individual_e_values',
                  'probe_names', 'raw_scores', 'diagnostic', 't'
        """
        window = self.windower.update(x_new)
        if window is None:
            return None

        # Score each probe
        scores = [probe.score(window) for probe in self.probes]

        # Convert to e-values
        e_values = [
            cal.compute_e_value(s)
            for cal, s in zip(self.calibrators, scores)
        ]

        # Merge and test
        result = self.merger.update(e_values)
        result['probe_names'] = [p.name() for p in self.probes]
        result['raw_scores'] = scores

        if result['alarm']:
            result['diagnostic'] = self.merger.get_diagnostic()

        return result

    def run_offline(self, x_stream: np.ndarray,
                    chunk_size: int = 1) -> list:
        """Run on a full dataset in offline mode (simulating streaming).

        Parameters
        ----------
        x_stream : np.ndarray, shape (T, n_features)
        chunk_size : int
            Samples fed per step. Default: 1.

        Returns
        -------
        results : list of dict
            One result per completed window.
        """
        results = []
        for i in range(0, len(x_stream), chunk_size):
            chunk = x_stream[i:i + chunk_size]
            r = self.update(chunk)
            if r is not None:
                results.append(r)
        return results

    def reset(self):
        """Reset the monitor for a new stream (keeps fitted probes)."""
        self.windower.reset()
        self.merger.reset()
