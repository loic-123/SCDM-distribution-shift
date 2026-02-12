"""Sequential detector for single-probe experiments."""

import numpy as np

from mssd.probes.base import BaseProbe
from mssd.sequential.e_value import EValueCalibrator


class SingleProbeDetector:
    """Run a single probe as a sequential detector.

    Used for ablation studies and Experiment 1, where each probe
    is evaluated individually.

    Parameters
    ----------
    probe : BaseProbe
        A fitted probe.
    calibrator : EValueCalibrator
        A calibrated e-value converter.
    alpha : float
        False alarm rate. Default: 0.05.
    """

    def __init__(self, probe: BaseProbe, calibrator: EValueCalibrator,
                 alpha: float = 0.05):
        self.probe = probe
        self.calibrator = calibrator
        self.alpha = alpha
        self.threshold = np.log(1.0 / alpha)
        self.reset()

    def reset(self):
        """Reset accumulated evidence."""
        self.log_wealth = 0.0
        self.history = []
        self.t = 0

    def update(self, x_window: np.ndarray) -> dict:
        """Score a window and accumulate evidence.

        Parameters
        ----------
        x_window : np.ndarray, shape (window_size, n_features)

        Returns
        -------
        result : dict
            Keys: 'alarm', 'e_value', 'log_wealth', 'wealth', 'score', 't'
        """
        self.t += 1
        score = self.probe.score(x_window)
        e = self.calibrator.compute_e_value(score)

        self.log_wealth += np.log(max(e, 1e-300))
        alarm = self.log_wealth >= self.threshold

        result = {
            'alarm': bool(alarm),
            'e_value': e,
            'log_wealth': self.log_wealth,
            'wealth': np.exp(min(self.log_wealth, 700)),
            'score': score,
            't': self.t,
        }
        self.history.append(result)
        return result
