"""Body probe: detects global distributional changes (mean shift, variance shift)."""

import numpy as np
from scipy.stats import ks_2samp
from scipy.spatial.distance import pdist, cdist

from mssd.probes.base import BaseProbe


class BodyProbeKS(BaseProbe):
    """Feature-wise KS test, aggregated by max statistic.

    For each feature independently, computes the two-sample KS statistic
    between reference and window, then takes the maximum across features.
    Default for d <= 20.
    """

    def fit(self, x_ref: np.ndarray) -> None:
        self.x_ref = x_ref
        self.n_features = x_ref.shape[1]

    def score(self, x_window: np.ndarray) -> float:
        ks_stats = []
        for j in range(self.n_features):
            stat, _ = ks_2samp(self.x_ref[:, j], x_window[:, j])
            ks_stats.append(stat)
        return float(np.max(ks_stats))

    def name(self) -> str:
        return "Body (KS-max)"


class BodyProbeMMD(BaseProbe):
    """MMD two-sample test with Gaussian RBF kernel.

    Uses median heuristic for bandwidth selection.
    Quadratic-time unbiased estimator.
    Recommended for d > 20.
    """

    def __init__(self, subsample_ref: int = 500):
        self.subsample_ref = subsample_ref

    def fit(self, x_ref: np.ndarray) -> None:
        if len(x_ref) > self.subsample_ref:
            idx = np.random.choice(len(x_ref), self.subsample_ref, replace=False)
            self.x_ref = x_ref[idx]
        else:
            self.x_ref = x_ref.copy()

        # Median heuristic bandwidth
        dists = pdist(self.x_ref, metric='sqeuclidean')
        self.sigma2 = float(np.median(dists))
        if self.sigma2 == 0:
            self.sigma2 = 1.0

    def _rbf_kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Compute Gaussian RBF kernel matrix K(X, Y)."""
        sq_dists = cdist(X, Y, metric='sqeuclidean')
        return np.exp(-sq_dists / (2 * self.sigma2))

    def score(self, x_window: np.ndarray) -> float:
        """Unbiased MMD^2 estimator."""
        K_xx = self._rbf_kernel(self.x_ref, self.x_ref)
        K_yy = self._rbf_kernel(x_window, x_window)
        K_xy = self._rbf_kernel(self.x_ref, x_window)

        m = len(self.x_ref)
        n = len(x_window)

        # Unbiased estimator: exclude diagonal
        np.fill_diagonal(K_xx, 0)
        np.fill_diagonal(K_yy, 0)

        mmd2 = (K_xx.sum() / (m * (m - 1))
                + K_yy.sum() / (n * (n - 1))
                - 2 * K_xy.sum() / (m * n))

        return float(max(mmd2, 0.0))

    def name(self) -> str:
        return "Body (MMD)"
