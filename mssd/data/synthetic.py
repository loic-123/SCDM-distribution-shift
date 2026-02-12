"""Synthetic shift generators for controlled experiments."""

import numpy as np


def _make_cov(n_features: int, correlation: float = 0.0) -> np.ndarray:
    """Create a covariance matrix with uniform off-diagonal correlation."""
    return (np.eye(n_features) * (1 - correlation)
            + np.ones((n_features, n_features)) * correlation)


def generate_reference(n_samples: int, n_features: int,
                       correlation: float = 0.0,
                       seed: int = 42) -> np.ndarray:
    """Generate reference data from multivariate Gaussian.

    Parameters
    ----------
    n_samples : int
    n_features : int
    correlation : float
        Off-diagonal correlation. 0 = independent, 0.5 = moderate.
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    cov = _make_cov(n_features, correlation)
    return rng.multivariate_normal(np.zeros(n_features), cov, size=n_samples)


def generate_mean_shift(n_samples: int, n_features: int, t_shift: int,
                        delta: float = 1.0, affected_features: list = None,
                        correlation: float = 0.0,
                        seed: int = 42) -> np.ndarray:
    """Mean shift: affected features shift their mean by delta at t_shift.

    This is the BODY probe's specialty.

    Parameters
    ----------
    n_samples : int
        Total number of samples in the stream.
    n_features : int
    t_shift : int
        Time step when shift begins.
    delta : float
        Mean shift magnitude. Default: 1.0.
    affected_features : list of int or None
        Which features are shifted. Default: all.
    correlation : float
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    cov = _make_cov(n_features, correlation)

    if affected_features is None:
        affected_features = list(range(n_features))

    mean_pre = np.zeros(n_features)
    mean_post = np.zeros(n_features)
    for j in affected_features:
        mean_post[j] = delta

    x_pre = rng.multivariate_normal(mean_pre, cov, size=t_shift)
    x_post = rng.multivariate_normal(mean_post, cov, size=n_samples - t_shift)

    return np.concatenate([x_pre, x_post], axis=0)


def generate_variance_shift(n_samples: int, n_features: int, t_shift: int,
                            scale_factor: float = 2.0,
                            affected_features: list = None,
                            correlation: float = 0.0,
                            seed: int = 42) -> np.ndarray:
    """Variance shift: affected features' variance multiplied by scale_factor.

    Detected by body AND tails (since tails expand with variance).

    Parameters
    ----------
    n_samples : int
    n_features : int
    t_shift : int
    scale_factor : float
        Variance multiplier. Default: 2.0.
    affected_features : list of int or None
    correlation : float
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    cov_pre = _make_cov(n_features, correlation)

    if affected_features is None:
        affected_features = list(range(n_features))

    # Post-shift covariance: scale affected features
    cov_post = cov_pre.copy()
    for j in affected_features:
        cov_post[j, :] *= np.sqrt(scale_factor)
        cov_post[:, j] *= np.sqrt(scale_factor)

    x_pre = rng.multivariate_normal(np.zeros(n_features), cov_pre, size=t_shift)
    x_post = rng.multivariate_normal(np.zeros(n_features), cov_post,
                                     size=n_samples - t_shift)

    return np.concatenate([x_pre, x_post], axis=0)


def generate_tail_shift(n_samples: int, n_features: int, t_shift: int,
                        contamination_frac: float = 0.05,
                        tail_multiplier: float = 5.0,
                        affected_features: list = None,
                        correlation: float = 0.0,
                        seed: int = 42) -> np.ndarray:
    """Tail-only shift: replace a fraction of samples with extreme values.

    Models real-world scenario: rare subpopulation changes frequency.
    After t_shift, with probability contamination_frac, a sample's
    affected features are drawn from N(0, tail_multiplier^2) instead
    of N(0, 1).

    This is the TAIL (CVaR) probe's specialty. The body probe should be
    blind or slow to detect this because mean barely changes and KS
    is dominated by the 95% unchanged data.

    Parameters
    ----------
    n_samples : int
    n_features : int
    t_shift : int
    contamination_frac : float
        Fraction of post-shift samples contaminated. Default: 0.05.
    tail_multiplier : float
        Std deviation multiplier for contaminated samples. Default: 5.0.
    affected_features : list of int or None
    correlation : float
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    cov = _make_cov(n_features, correlation)

    if affected_features is None:
        affected_features = list(range(n_features))

    mean = np.zeros(n_features)
    x_pre = rng.multivariate_normal(mean, cov, size=t_shift)

    # Post-shift: contamination model
    n_post = n_samples - t_shift
    x_post = rng.multivariate_normal(mean, cov, size=n_post)

    # Replace contamination_frac of post-shift samples with extreme values
    contamination_mask = rng.random(n_post) < contamination_frac
    n_contaminated = contamination_mask.sum()

    if n_contaminated > 0:
        for j in affected_features:
            x_post[contamination_mask, j] = rng.normal(
                0, tail_multiplier, size=n_contaminated
            )

    return np.concatenate([x_pre, x_post], axis=0)


def generate_correlation_shift(n_samples: int, n_features: int, t_shift: int,
                               new_correlation: float = 0.7,
                               affected_pairs: list = None,
                               correlation: float = 0.0,
                               seed: int = 42) -> np.ndarray:
    """Correlation structure shift: marginals stay the same, correlations change.

    After t_shift, the correlation structure changes while marginal
    distributions remain identical (same mean, same variance).

    This is the STRUCTURE probe's specialty. Body and tail probes
    should be blind to this.

    Parameters
    ----------
    n_samples : int
    n_features : int
    t_shift : int
    new_correlation : float
        New off-diagonal correlation for affected pairs. Default: 0.7.
    affected_pairs : list of (int, int) or None
        Feature pairs to correlate. Default: all pairs.
    correlation : float
        Original correlation level.
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    cov_pre = _make_cov(n_features, correlation)

    # Build post-shift covariance
    cov_post = cov_pre.copy()
    if affected_pairs is None:
        # Change all off-diagonal correlations
        cov_post = _make_cov(n_features, new_correlation)
    else:
        for i, j in affected_pairs:
            cov_post[i, j] = new_correlation
            cov_post[j, i] = new_correlation

    # Ensure positive definiteness
    eigvals = np.linalg.eigvalsh(cov_post)
    if eigvals.min() <= 0:
        cov_post += (abs(eigvals.min()) + 0.01) * np.eye(n_features)

    mean = np.zeros(n_features)
    x_pre = rng.multivariate_normal(mean, cov_pre, size=t_shift)
    x_post = rng.multivariate_normal(mean, cov_post, size=n_samples - t_shift)

    return np.concatenate([x_pre, x_post], axis=0)


def generate_gradual_shift(n_samples: int, n_features: int, t_shift: int,
                           shift_type: str, max_intensity: float,
                           ramp_duration: int = 500,
                           affected_features: list = None,
                           correlation: float = 0.0,
                           seed: int = 42) -> np.ndarray:
    """Gradual shift: intensity ramps linearly from 0 to max_intensity.

    Parameters
    ----------
    n_samples : int
    n_features : int
    t_shift : int
    shift_type : str
        'mean', 'tail', or 'correlation'.
    max_intensity : float
        Maximum shift intensity at end of ramp.
    ramp_duration : int
        Number of samples over which to ramp. Default: 500.
    affected_features : list of int or None
    correlation : float
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    cov = _make_cov(n_features, correlation)

    if affected_features is None:
        affected_features = list(range(n_features))

    mean = np.zeros(n_features)
    x_pre = rng.multivariate_normal(mean, cov, size=t_shift)

    # Generate post-shift sample by sample with ramping intensity
    n_post = n_samples - t_shift
    x_post = np.zeros((n_post, n_features))

    for i in range(n_post):
        intensity = min(1.0, i / max(ramp_duration, 1)) * max_intensity
        sample = rng.multivariate_normal(mean, cov)

        if shift_type == 'mean':
            for j in affected_features:
                sample[j] += intensity
        elif shift_type == 'tail':
            if rng.random() < 0.05:  # contamination probability
                for j in affected_features:
                    sample[j] = rng.normal(0, 1 + intensity)
        elif shift_type == 'correlation':
            # For gradual correlation, we generate from the base and
            # add a correlated component with increasing strength
            for j in affected_features:
                if j > 0:
                    sample[j] = ((1 - intensity) * sample[j]
                                 + intensity * sample[affected_features[0]])
        else:
            raise ValueError(f"Unknown shift_type: {shift_type}")

        x_post[i] = sample

    return np.concatenate([x_pre, x_post], axis=0)


def generate_mixed_shift(n_samples: int, n_features: int, t_shift: int,
                         mean_delta: float = 0.5,
                         contamination_frac: float = 0.03,
                         tail_multiplier: float = 4.0,
                         new_correlation: float = 0.5,
                         correlation: float = 0.0,
                         seed: int = 42) -> np.ndarray:
    """Mixed shift: mean + tail + correlation all change simultaneously.

    Used in Experiment 2 to test the combined monitor.

    Parameters
    ----------
    n_samples : int
    n_features : int
    t_shift : int
    mean_delta : float
        Mean shift for first half of features.
    contamination_frac : float
        Tail contamination fraction.
    tail_multiplier : float
        Tail contamination multiplier.
    new_correlation : float
        New correlation level.
    correlation : float
        Original correlation.
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    cov_pre = _make_cov(n_features, correlation)
    cov_post = _make_cov(n_features, new_correlation)

    # Ensure positive definiteness
    eigvals = np.linalg.eigvalsh(cov_post)
    if eigvals.min() <= 0:
        cov_post += (abs(eigvals.min()) + 0.01) * np.eye(n_features)

    mean_pre = np.zeros(n_features)
    mean_post = np.zeros(n_features)
    # Mean shift on first half of features
    for j in range(n_features // 2):
        mean_post[j] = mean_delta

    x_pre = rng.multivariate_normal(mean_pre, cov_pre, size=t_shift)
    n_post = n_samples - t_shift
    x_post = rng.multivariate_normal(mean_post, cov_post, size=n_post)

    # Tail contamination on second half of features
    contamination_mask = rng.random(n_post) < contamination_frac
    n_contaminated = contamination_mask.sum()
    if n_contaminated > 0:
        for j in range(n_features // 2, n_features):
            x_post[contamination_mask, j] = rng.normal(
                0, tail_multiplier, size=n_contaminated
            )

    return np.concatenate([x_pre, x_post], axis=0)
