"""E-value merging strategies for combining multiple probe streams."""

import numpy as np
import pandas as pd


class EValueMerger:
    """Merge multiple e-value streams into a single sequential test.

    Uses the weighted arithmetic mean of e-values (valid by Vovk & Wang 2021)
    and accumulates evidence as a product (martingale) in log-space.

    Parameters
    ----------
    weights : list of float or None
        Weights for each probe. Must sum to 1. Default: equal weights.
    n_probes : int
        Number of probes. Default: 3.
    alpha : float
        False alarm rate. Default: 0.05. Rejection threshold = 1/alpha.
    """

    def __init__(self, weights: list = None, n_probes: int = 3,
                 alpha: float = 0.05):
        if weights is None:
            self.weights = np.ones(n_probes) / n_probes
        else:
            self.weights = np.array(weights)
            assert np.isclose(self.weights.sum(), 1.0), "Weights must sum to 1"

        self.alpha = alpha
        self.threshold = 1.0 / alpha
        self.reset()

    def reset(self):
        """Reset the accumulated evidence."""
        self.log_wealth = 0.0
        self.history = []
        self.t = 0

    def update(self, e_values: list) -> dict:
        """Process one time step.

        Parameters
        ----------
        e_values : list of float
            One e-value per probe.

        Returns
        -------
        result : dict
            Keys: 'alarm', 'e_combined', 'log_wealth', 'wealth',
                  'individual_e_values', 't'
        """
        self.t += 1
        e_values = np.array(e_values)
        e_combined = float(np.dot(self.weights, e_values))

        # Accumulate in log-space for numerical stability
        self.log_wealth += np.log(max(e_combined, 1e-300))

        alarm = self.log_wealth >= np.log(self.threshold)

        result = {
            'alarm': bool(alarm),
            'e_combined': e_combined,
            'log_wealth': self.log_wealth,
            'wealth': np.exp(min(self.log_wealth, 700)),  # prevent overflow
            'individual_e_values': e_values.tolist(),
            't': self.t,
        }
        self.history.append(result)
        return result

    def get_diagnostic(self) -> dict:
        """Return which probe(s) contributed most to the alarm.

        Analyzes the individual e-value history to identify
        which probe accumulated the most evidence.
        """
        if not self.history:
            return {}

        n_probes = len(self.history[0]['individual_e_values'])
        per_probe_log_wealth = np.zeros(n_probes)

        for record in self.history:
            for i, e in enumerate(record['individual_e_values']):
                per_probe_log_wealth[i] += np.log(max(e, 1e-300))

        return {
            'per_probe_log_wealth': per_probe_log_wealth.tolist(),
            'dominant_probe': int(np.argmax(per_probe_log_wealth)),
        }

    def get_history_df(self) -> pd.DataFrame:
        """Return history as a pandas DataFrame."""
        return pd.DataFrame(self.history)
