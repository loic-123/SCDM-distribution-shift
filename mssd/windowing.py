"""Sliding window manager for streaming data."""

from typing import Optional
import numpy as np


class SlidingWindowManager:
    """Manages sliding window over streaming data.

    Parameters
    ----------
    window_size : int
        Number of samples in each window. Default: 200.
    stride : int
        Number of new samples before creating next window. Default: 50.
        If stride < window_size, windows overlap.
    """

    def __init__(self, window_size: int = 200, stride: int = 50):
        self.window_size = window_size
        self.stride = stride
        self._buffer: list[np.ndarray] = []
        self._total = 0

    def update(self, x: np.ndarray) -> Optional[np.ndarray]:
        """Add sample(s) to buffer. Returns a window when ready, else None.

        Parameters
        ----------
        x : np.ndarray
            Shape (n_samples, n_features) or (n_features,) for single sample.

        Returns
        -------
        window : np.ndarray or None
            Shape (window_size, n_features) when a full window is available.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        self._buffer.append(x)
        self._total += x.shape[0]

        if self._total >= self.window_size:
            all_data = np.concatenate(self._buffer, axis=0)
            window = all_data[:self.window_size]

            # Drop oldest `stride` samples
            remainder = all_data[self.stride:]
            if len(remainder) > 0:
                self._buffer = [remainder]
                self._total = len(remainder)
            else:
                self._buffer = []
                self._total = 0

            return window

        return None

    def reset(self):
        """Clear the buffer."""
        self._buffer = []
        self._total = 0
