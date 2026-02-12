"""E-value computation from test statistics via permutation calibration."""

import copy
import numpy as np

from mssd.probes.base import BaseProbe


class EValueCalibrator:
    """Convert a probe's test statistic into an e-value using permutation calibration.

    At fit time, estimates the null distribution of the probe's statistic via
    random splits of the reference data. At test time, uses the null CDF to
    transform the observed statistic into a betting e-value.

    Parameters
    ----------
    n_permutations : int
        Number of permutations for null distribution estimation. Default: 500.
    bet_fraction : float
        Lambda parameter for the betting e-value. Default: 0.5.
        Must be in (0, 2) for the e-value to remain non-negative.
    """

    def __init__(self, n_permutations: int = 500, bet_fraction: float = 0.5):
        self.n_permutations = n_permutations
        self.bet_fraction = bet_fraction
        assert 0 < bet_fraction < 2, "bet_fraction must be in (0, 2)"
        self.null_scores = None

    def calibrate(self, probe: BaseProbe, x_ref: np.ndarray,
                  window_size: int) -> None:
        """Estimate null distribution of the probe's statistic via permutation.

        Splits x_ref randomly into (pseudo-ref, pseudo-window) pairs and
        computes the statistic each time.

        Parameters
        ----------
        probe : BaseProbe
            A fitted probe instance to use as template.
        x_ref : np.ndarray, shape (n_ref, n_features)
            Reference data.
        window_size : int
            Size of the pseudo-window for each permutation.
        """
        null_scores = []
        n = len(x_ref)

        for _ in range(self.n_permutations):
            perm = np.random.permutation(n)
            split = max(n - window_size, n // 2)
            pseudo_ref = x_ref[perm[:split]]
            pseudo_window = x_ref[perm[split:split + window_size]]

            temp_probe = copy.deepcopy(probe)
            temp_probe.fit(pseudo_ref)
            s = temp_probe.score(pseudo_window)
            null_scores.append(s)

        self.null_scores = np.sort(null_scores)

    def compute_e_value(self, observed_score: float) -> float:
        """Convert observed statistic to e-value.

        Uses the empirical null CDF to transform the score to [0, 1],
        then applies the betting formula: e = 1 + lambda * (cdf - 0.5).

        Under H0: cdf_value ~ U[0,1], so E[e] = 1 (valid e-variable).
        Under H1: cdf_value biased toward 1, so E[e] > 1 (evidence grows).

        Parameters
        ----------
        observed_score : float
            Raw test statistic from a probe.

        Returns
        -------
        e_value : float
            Non-negative e-value.
        """
        if self.null_scores is None:
            raise RuntimeError("Must call calibrate() before compute_e_value()")

        # Empirical CDF: fraction of null scores <= observed
        cdf_value = np.searchsorted(self.null_scores, observed_score) / len(self.null_scores)

        # Betting e-value
        e = 1.0 + self.bet_fraction * (cdf_value - 0.5)

        return max(e, 0.0)
