"""Tail probe: detects changes in distribution tails via CVaR gap.

This is the NOVEL CONTRIBUTION of MSSD. No prior ML paper uses CVaR
as a two-sample test statistic for distribution shift detection.
"""

import numpy as np

from mssd.probes.base import BaseProbe


class TailProbeCVaR(BaseProbe):
    """Tail shift detection via CVaR gap.

    Computes CVaR (Conditional Value at Risk) on both tails for each feature,
    then measures the gap between reference and window CVaR values.

    Parameters
    ----------
    alpha : float
        Tail probability. Default 0.05 (5% tails on each side).
    aggregation : str
        'max' or 'mean'. How to combine feature-wise CVaR gaps.
    """

    def __init__(self, alpha: float = 0.05, aggregation: str = 'max'):
        self.alpha = alpha
        self.aggregation = aggregation

    def fit(self, x_ref: np.ndarray) -> None:
        self.n_features = x_ref.shape[1]

        # Standardize reference
        self.ref_mean = x_ref.mean(axis=0)
        self.ref_std = x_ref.std(axis=0) + 1e-10
        x_ref_std = (x_ref - self.ref_mean) / self.ref_std

        # Precompute reference CVaR for each feature
        self.ref_cvar_left = np.array([
            self._cvar_left(x_ref_std[:, j]) for j in range(self.n_features)
        ])
        self.ref_cvar_right = np.array([
            self._cvar_right(x_ref_std[:, j]) for j in range(self.n_features)
        ])

    def score(self, x_window: np.ndarray) -> float:
        # Apply same standardization using reference statistics
        x_std = (x_window - self.ref_mean) / self.ref_std

        gaps = []
        for j in range(self.n_features):
            left_gap = abs(self._cvar_left(x_std[:, j]) - self.ref_cvar_left[j])
            right_gap = abs(self._cvar_right(x_std[:, j]) - self.ref_cvar_right[j])
            gaps.append(max(left_gap, right_gap))

        if self.aggregation == 'max':
            return float(np.max(gaps))
        elif self.aggregation == 'mean':
            return float(np.mean(gaps))
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

    def _cvar_left(self, x: np.ndarray) -> float:
        """Left-tail CVaR: mean of values below the alpha-quantile."""
        threshold = np.quantile(x, self.alpha)
        tail = x[x <= threshold]
        return float(np.mean(tail)) if len(tail) > 0 else float(threshold)

    def _cvar_right(self, x: np.ndarray) -> float:
        """Right-tail CVaR: mean of values above the (1-alpha)-quantile."""
        threshold = np.quantile(x, 1 - self.alpha)
        tail = x[x >= threshold]
        return float(np.mean(tail)) if len(tail) > 0 else float(threshold)

    def name(self) -> str:
        return f"Tails (CVaR alpha={self.alpha})"
