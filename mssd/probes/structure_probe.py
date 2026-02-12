"""Structure probe: detects changes in inter-feature correlation structure."""

import numpy as np

from mssd.probes.base import BaseProbe


class StructureProbe(BaseProbe):
    """Correlation structure shift detection.

    Detects changes in inter-feature correlations while marginals
    may remain constant. Uses either Frobenius norm or spectral
    distance between correlation matrices.

    Parameters
    ----------
    method : str
        'frobenius' or 'spectral'. Default: 'frobenius'.
    n_eigenvalues : int
        Number of top eigenvalues to compare for spectral method. Default: 10.
    """

    def __init__(self, method: str = 'frobenius', n_eigenvalues: int = 10):
        self.method = method
        self.n_eigenvalues = n_eigenvalues

    def fit(self, x_ref: np.ndarray) -> None:
        self.n_features = x_ref.shape[1]

        # Standardize
        self.ref_mean = x_ref.mean(axis=0)
        self.ref_std = x_ref.std(axis=0) + 1e-10
        x_ref_std = (x_ref - self.ref_mean) / self.ref_std

        self.corr_ref = np.corrcoef(x_ref_std, rowvar=False)

        if self.method == 'spectral':
            eigvals = np.linalg.eigvalsh(self.corr_ref)
            self.eigvals_ref = np.sort(eigvals)[::-1][:self.n_eigenvalues]

    def score(self, x_window: np.ndarray) -> float:
        x_std = (x_window - self.ref_mean) / self.ref_std
        corr_window = np.corrcoef(x_std, rowvar=False)

        if self.method == 'frobenius':
            diff = self.corr_ref - corr_window
            return float(np.linalg.norm(diff, 'fro') / self.n_features)

        elif self.method == 'spectral':
            eigvals = np.linalg.eigvalsh(corr_window)
            eigvals_window = np.sort(eigvals)[::-1][:self.n_eigenvalues]
            return float(np.linalg.norm(self.eigvals_ref - eigvals_window))

        else:
            raise ValueError(f"Unknown method: {self.method}")

    def name(self) -> str:
        return f"Structure ({self.method})"
