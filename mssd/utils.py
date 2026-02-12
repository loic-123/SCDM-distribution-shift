"""Shared utility functions for MSSD."""

import numpy as np


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize x using precomputed mean and std."""
    return (x - mean) / (std + 1e-10)


def compute_ref_stats(x_ref: np.ndarray) -> tuple:
    """Compute mean and std from reference data."""
    return x_ref.mean(axis=0), x_ref.std(axis=0)
