"""Abstract base class for all probes."""

from abc import ABC, abstractmethod
import numpy as np


class BaseProbe(ABC):
    """Abstract base class for all probes.

    Every probe must:
    1. Accept reference data at initialization (fit).
    2. Compute a test statistic given a window of new data.
    3. Return a *non-negative* score where higher = more evidence of shift.
    """

    @abstractmethod
    def fit(self, x_ref: np.ndarray) -> None:
        """Store reference data and precompute reference statistics.

        Parameters
        ----------
        x_ref : np.ndarray, shape (n_ref, n_features)
        """
        pass

    @abstractmethod
    def score(self, x_window: np.ndarray) -> float:
        """Compute test statistic for this window vs reference.

        Parameters
        ----------
        x_window : np.ndarray, shape (window_size, n_features)

        Returns
        -------
        statistic : float
            Non-negative. Higher means more evidence of shift.
        """
        pass

    @abstractmethod
    def name(self) -> str:
        """Human-readable name for this probe."""
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name()})"
