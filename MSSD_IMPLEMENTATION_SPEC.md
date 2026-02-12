# MSSD — Multi-Scale Sequential Shift Detector

## Implementation Specification for Claude Code

---

## 1. PROJECT OVERVIEW

### 1.1 What This Is

A Python framework for **detecting distribution shifts in tabular data** by decomposing the problem into three complementary probes (body, tails, structure), each feeding into a sequential test with false alarm control via e-values.

### 1.2 Core Thesis

Existing distribution shift detectors (MMD, KS) treat the data distribution as a monolithic object, applying global statistics that average signals across the entire distribution and miss localized changes. This framework decomposes shift detection into three scales — distribution body, tails (via CVaR), and inter-feature correlation structure — each producing a sequential e-value stream. The three streams are merged into a single anytime-valid test with global false alarm control. We show empirically that this decomposition detects tail-initiated and structural shifts significantly earlier than global methods, while providing diagnostic information about the *type* of shift.

### 1.3 Scope & Constraints

- **Data type**: Tabular data only (numerical features). Categorical features should be one-hot encoded in preprocessing.
- **Setting**: Unsupervised covariate shift detection. We monitor P(X), not P(Y|X). No labels required.
- **Dimensionality target**: 10 to 200 features. High-dimensional extension (autoencoder) is optional.
- **This is a university project** — NeurIPS-style benchmark paper at ~80% implementation quality. Not a production library.
- **Python 3.10+**, scientific stack (numpy, scipy, scikit-learn, pandas, matplotlib). PyTorch only if autoencoder is used.

### 1.4 Positioning vs. Concurrent Work (2024–2026)

Literature sweep up to Feb 2026 confirms the **CVaR-for-shift-detection gap remains open**. No ML paper uses CVaR as a two-sample test statistic for distribution shift detection, except He, Hsu & Hu (2010) in a pure statistics context (COVES test, never adopted in ML monitoring).

Key concurrent work to be aware of — and to **differentiate from** in the paper:

| Work | What they do | How MSSD differs |
|------|-------------|-----------------|
| **DetectShift** (Maia Polo et al., 2023) | Unified framework testing P(X,Y), P(X), P(Y), P(X\|Y), P(Y\|X) via KL divergence. Batch, not sequential. Requires labels for concept/label shift. | MSSD is (1) unsupervised (P(X) only), (2) sequential with false alarm control, (3) decomposes by *distributional location* (body/tails/structure) not *causal type*. |
| **Roschewitz et al. (MICCAI 2025)** | First unsupervised shift *identification* framework for imaging — distinguishes prevalence vs covariate vs mixed shift. Uses SSL encoders + task model. | Same spirit (diagnostic, not just detection) but (1) imaging only, (2) batch not sequential, (3) decomposes by causal type (prevalence/covariate), not by distributional location. |
| **Amoukou & Bewley (2024)** | Sequential harmful shift detection without labels. Extends Podkopaev & Ramdas to unsupervised via error proxy. | Monitors P(error) via proxy — still a *global* signal. MSSD monitors P(X) decomposed into three localized probes. Complementary, not competing. |
| **Li & Gautam, NVIDIA (2025)** | Segmented Confidence Sequences (SCS) and Multi-Scale Adaptive Confidence Segments (MACS) for anomaly detection in time series. | Uses confidence sequences (same Ramdas machinery) but for *thresholding* in univariate anomaly detection, not *multi-probe shift detection* in multivariate tabular data. Shows the community converges on these sequential tools. |

**Bottom line**: Nobody decomposes shift detection by distributional location (body vs tails vs structure). That is the contribution.

---

## 2. ARCHITECTURE

### 2.1 High-Level Pipeline

```
Reference data (X_ref)  ──────────────────────────────────────────────┐
                                                                      │
Streaming data (X_t) ──► [Windowing] ──► window W_t                   │
                                           │                          │
                         ┌─────────────────┼──────────────────┐       │
                         │                 │                  │       │
                         ▼                 ▼                  ▼       │
                    [Probe 1:         [Probe 2:          [Probe 3:    │
                     Body]             Tails]            Structure]   │
                     MMD/KS            CVaR gap          Corr diff    │
                         │                 │                  │       │
                         ▼                 ▼                  ▼       │
                    e-value_1(t)     e-value_2(t)       e-value_3(t)  │
                         │                 │                  │       │
                         └────────┬────────┘──────────────────┘       │
                                  ▼                                   │
                         [E-value Merger]                              │
                         (weighted arithmetic mean)                   │
                                  │                                   │
                                  ▼                                   │
                         [Sequential Detector]                        │
                         E_combined(t) > 1/α ? ── ALARM               │
                                                                      │
                         [Diagnostic Output]                          │
                         Which probe(s) triggered?                    │
```

### 2.2 Directory Structure

```
mssd/
├── README.md
├── requirements.txt
├── setup.py
├── mssd/
│   ├── __init__.py
│   ├── probes/
│   │   ├── __init__.py
│   │   ├── base.py            # Abstract base class for probes
│   │   ├── body_probe.py      # Probe 1: MMD and/or KS
│   │   ├── tail_probe.py      # Probe 2: CVaR gap
│   │   └── structure_probe.py # Probe 3: Correlation structure
│   ├── sequential/
│   │   ├── __init__.py
│   │   ├── e_value.py         # E-value computation from test statistics
│   │   ├── merger.py          # E-value merging strategies
│   │   └── detector.py        # Sequential detector (threshold logic)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── synthetic.py       # Synthetic shift generators
│   │   ├── folktables.py      # Folktables/ACS data loader
│   │   └── gas_sensor.py      # UCI Gas Sensor Array Drift loader
│   ├── windowing.py           # Sliding window manager
│   ├── monitor.py             # Main orchestrator class
│   └── utils.py               # Shared utilities
├── experiments/
│   ├── exp1_probe_specialization.py
│   ├── exp2_detection_delay.py
│   ├── exp3_dimensionality.py
│   ├── exp4_real_data.py
│   └── plotting.py            # Shared plotting functions
├── notebooks/
│   ├── 01_quickstart.ipynb
│   └── 02_results_analysis.ipynb
└── tests/
    ├── test_probes.py
    ├── test_sequential.py
    ├── test_synthetic.py
    └── test_monitor.py
```

---

## 3. DETAILED COMPONENT SPECIFICATIONS

### 3.1 Windowing (`mssd/windowing.py`)

```python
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
        self._buffer = []  # accumulates incoming samples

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
        pass

    def reset(self):
        """Clear the buffer."""
        pass
```

**Design notes**:
- The buffer grows until it reaches `window_size`. Then a window is emitted.
- After emission, the oldest `stride` samples are dropped from the buffer.
- This produces overlapping windows, which is standard in streaming drift detection.

---

### 3.2 Probe Base Class (`mssd/probes/base.py`)

```python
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
```

---

### 3.3 Probe 1 — Body (`mssd/probes/body_probe.py`)

**Purpose**: Detect global distributional changes (mean shift, variance shift, broad changes).

**Implements two options** (configurable):

#### Option A: Multivariate KS (default for d ≤ 20)

- For each feature independently, compute the two-sample Kolmogorov-Smirnov statistic between `x_ref[:, j]` and `x_window[:, j]`.
- Aggregate: take the **maximum** KS statistic across features (Bonferroni-style worst-case).
- This is the approach used by alibi-detect's `TabularDrift`.

```python
from scipy.stats import ks_2samp

class BodyProbeKS(BaseProbe):
    """Feature-wise KS test, aggregated by max statistic."""

    def fit(self, x_ref: np.ndarray) -> None:
        self.x_ref = x_ref
        self.n_features = x_ref.shape[1]

    def score(self, x_window: np.ndarray) -> float:
        ks_stats = []
        for j in range(self.n_features):
            stat, _ = ks_2samp(self.x_ref[:, j], x_window[:, j])
            ks_stats.append(stat)
        return float(np.max(ks_stats))  # max across features

    def name(self) -> str:
        return "Body (KS-max)"
```

#### Option B: MMD (for d > 20 or when multivariate test is preferred)

- Compute the **Maximum Mean Discrepancy** between x_ref and x_window using a Gaussian RBF kernel.
- Kernel bandwidth: use the **median heuristic** (median of pairwise distances in x_ref).
- Use the unbiased quadratic-time estimator from Gretton et al. (2012).
- For computational efficiency with large reference sets, subsample x_ref to n=500 at fit time.

```python
class BodyProbeMMD(BaseProbe):
    """MMD two-sample test with Gaussian RBF kernel.

    Uses median heuristic for bandwidth selection.
    Quadratic-time unbiased estimator.
    """

    def __init__(self, subsample_ref: int = 500):
        self.subsample_ref = subsample_ref

    def fit(self, x_ref: np.ndarray) -> None:
        # Subsample reference if too large
        if len(x_ref) > self.subsample_ref:
            idx = np.random.choice(len(x_ref), self.subsample_ref, replace=False)
            self.x_ref = x_ref[idx]
        else:
            self.x_ref = x_ref.copy()

        # Compute median heuristic bandwidth
        from scipy.spatial.distance import pdist
        dists = pdist(self.x_ref, metric='sqeuclidean')
        self.sigma2 = np.median(dists)  # sigma^2 for Gaussian kernel

    def _rbf_kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Compute Gaussian RBF kernel matrix K(X, Y)."""
        from scipy.spatial.distance import cdist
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

        return float(max(mmd2, 0.0))  # Clamp to non-negative

    def name(self) -> str:
        return "Body (MMD)"
```

**IMPORTANT IMPLEMENTATION NOTES**:
- The MMD estimator is O(n²). For reference sets > 1000, this becomes slow. Subsample.
- The median heuristic is computed ONCE at fit time, not at each score call.
- The score must be non-negative. The unbiased MMD² estimator can occasionally be slightly negative due to estimation noise — clamp it to 0.

---

### 3.4 Probe 2 — Tails (`mssd/probes/tail_probe.py`)

**Purpose**: Detect changes in distribution tails (extreme values, rare subpopulations).

**THIS IS THE NOVEL CONTRIBUTION**. No prior ML paper uses CVaR as a two-sample test statistic for shift detection. The only precedent is He, Hsu & Hu (2010) "COVES test" in biostatistics.

#### CVaR Definition

For a random variable X and quantile level α ∈ (0, 1):

```
CVaR_α(X) = E[X | X ≤ Q_α(X)]     (left tail, α small, e.g. 0.05)
CVaR_α(X) = E[X | X ≥ Q_α(X)]     (right tail, α large, e.g. 0.95)
```

In plain terms: the **average value in the tail** beyond the α-quantile.

#### Estimation (Non-parametric, Historical)

For a sample x₁, ..., xₙ:

```python
def cvar_left(x: np.ndarray, alpha: float) -> float:
    """Left-tail CVaR: mean of values below the alpha-quantile."""
    threshold = np.quantile(x, alpha)
    tail = x[x <= threshold]
    if len(tail) == 0:
        return threshold  # fallback if no values below
    return float(np.mean(tail))

def cvar_right(x: np.ndarray, alpha: float) -> float:
    """Right-tail CVaR: mean of values above the (1-alpha)-quantile.
    Note: we pass alpha as the tail probability, e.g. alpha=0.05 means top 5%.
    """
    threshold = np.quantile(x, 1 - alpha)
    tail = x[x >= threshold]
    if len(tail) == 0:
        return threshold
    return float(np.mean(tail))
```

#### Test Statistic

For each feature j, compute:

```
Δ_left_j  = |CVaR_α(x_ref[:, j]) - CVaR_α(x_window[:, j])|
Δ_right_j = |CVaR_α(x_ref[:, j]) - CVaR_α(x_window[:, j])|
```

Then aggregate across features. Two aggregation strategies:

1. **Max** (default): `score = max over j of max(Δ_left_j, Δ_right_j)`
   - Most sensitive to a single feature's tail changing.

2. **Mean**: `score = mean over j of (Δ_left_j + Δ_right_j) / 2`
   - More robust to noise, but dilutes signal if only one feature shifts.

#### Normalization

The raw CVaR gap depends on the scale of each feature. **You must normalize**. Two options:

1. **Z-score normalization** (recommended): Divide each Δ by the standard deviation of the reference CVaR estimated via bootstrap.
2. **Feature-wise standardization**: Standardize all data (reference + window) to zero mean, unit variance before computing CVaR. This is simpler but conflates scale changes with tail changes.

**Recommended approach**: Standardize all features at fit time using reference mean/std. Apply same transformation to incoming windows.

```python
class TailProbeCVaR(BaseProbe):
    """Tail shift detection via CVaR gap.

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
        self.ref_std = x_ref.std(axis=0) + 1e-10  # avoid division by zero
        x_ref_std = (x_ref - self.ref_mean) / self.ref_std

        # Precompute reference CVaR for each feature
        self.ref_cvar_left = np.array([
            self._cvar_left(x_ref_std[:, j]) for j in range(self.n_features)
        ])
        self.ref_cvar_right = np.array([
            self._cvar_right(x_ref_std[:, j]) for j in range(self.n_features)
        ])

    def score(self, x_window: np.ndarray) -> float:
        # Apply same standardization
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
        threshold = np.quantile(x, self.alpha)
        tail = x[x <= threshold]
        return float(np.mean(tail)) if len(tail) > 0 else float(threshold)

    def _cvar_right(self, x: np.ndarray) -> float:
        threshold = np.quantile(x, 1 - self.alpha)
        tail = x[x >= threshold]
        return float(np.mean(tail)) if len(tail) > 0 else float(threshold)

    def name(self) -> str:
        return f"Tails (CVaR α={self.alpha})"
```

**CRITICAL DESIGN DECISIONS — JUSTIFICATION**:

1. **Why CVaR and not EVT/Hill estimator?** CVaR requires no parametric tail model. It is a simple conditional mean — no GPD fitting, no MLE convergence issues. This makes it stable in small windows (n=200). Hill and GPD estimators need larger samples to be reliable.

2. **Why α=0.05?** This means we look at the 5% most extreme values on each side. With window_size=200, that's 10 samples per tail. This is a reasonable minimum for a stable mean estimate. If window_size < 100, increase α to 0.10.

3. **Why not just KS on the tails?** KS on the full distribution is dominated by the body (where most data lives). Conditioning on the tails explicitly via CVaR focuses statistical power where we want it.

---

### 3.5 Probe 3 — Structure (`mssd/probes/structure_probe.py`)

**Purpose**: Detect changes in inter-feature correlations while marginals remain constant.

This catches **insidious shifts** that are invisible to univariate tests: if feature A and feature B become correlated (or decorrelated) while each individually keeps the same distribution, KS and CVaR will both miss it.

#### Test Statistic

Compute the Pearson correlation matrix for x_ref and x_window, then measure the distance between them.

**Option A: Frobenius norm** (default for d ≤ 50):

```
score = ||Corr(x_ref) - Corr(x_window)||_F / d
```

Dividing by d normalizes for dimensionality.

**Option B: Spectral distance** (for d > 50):

Use the top-k eigenvalues of each correlation matrix and compare them.

```
score = ||λ_ref[:k] - λ_window[:k]||_2
```

This is cheaper and more robust in high dimensions because it compresses the O(d²) correlation matrix to O(k) eigenvalues.

```python
class StructureProbe(BaseProbe):
    """Correlation structure shift detection.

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

        self.corr_ref = np.corrcoef(x_ref_std, rowvar=False)  # (d, d)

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
```

**DESIGN NOTES**:

- **Standardize** before computing correlation. Otherwise scale changes (detected by body probe) will contaminate the correlation signal.
- **Frobenius is O(d²)** in storage. At d=200, the correlation matrix is 200×200 = 40K entries. This is manageable.
- **Spectral method** for d > 100: eigenvalue decomposition is O(d³) but only computed once per window, and d ~ 100-200 is fast.
- **Known limitation**: at d > 500, both methods degrade. This is explicitly stated as a limitation in the paper. The framework targets d ≤ 200.

---

### 3.6 E-Value Computation (`mssd/sequential/e_value.py`)

The probes produce raw test statistics. We need to convert these into **e-values** — non-negative random variables with E[E] ≤ 1 under H₀ (no shift).

#### Approach: Calibration by Permutation (Betting-based)

For each probe, we use a **betting-based** e-value construction:

1. At fit time, run a permutation calibration: compute the test statistic many times by randomly splitting x_ref into two halves (simulating "no shift"). This gives us the **null distribution** of the statistic.

2. At test time, compare the observed statistic to the null distribution to obtain a **betting score**.

Concretely, we use the **simple likelihood ratio** approach:

```
e_t = (1 - p_hat_t) / p_hat_t
```

where `p_hat_t` is the empirical p-value of the observed statistic under the null permutation distribution. But this naive approach can produce infinite e-values. A better approach:

#### GROW (Grünwald-Ramdas-Otter-Waudby-Smith) style betting

Use the betting martingale framework. For a test statistic S_t:

```
e_t = 1 + λ * (f(S_t) - μ₀)
```

where:
- `f(S_t)` transforms the statistic to [0, 1] using the null CDF (estimated from permutations)
- `μ₀ = 0.5` (expected value under H₀ if f is the CDF, which makes f(S_t) ~ Uniform[0,1])
- `λ ∈ (0, 2)` is the betting fraction. We use λ = 1.0 (moderate bet).

This ensures E[e_t | H₀] = 1 (exactly), making it a valid e-variable.

```python
class EValueCalibrator:
    """Convert a probe's test statistic into an e-value using permutation calibration.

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

    def calibrate(self, probe: BaseProbe, x_ref: np.ndarray, window_size: int) -> None:
        """Estimate null distribution of the probe's statistic via permutation.

        Splits x_ref randomly into (pseudo-ref, pseudo-window) pairs and
        computes the statistic each time.
        """
        null_scores = []
        n = len(x_ref)

        for _ in range(self.n_permutations):
            perm = np.random.permutation(n)
            # Split: first half as pseudo-ref, sample of window_size as pseudo-window
            split = max(n - window_size, n // 2)
            pseudo_ref = x_ref[perm[:split]]
            pseudo_window = x_ref[perm[split:split + window_size]]

            # Create a temporary probe fitted on pseudo_ref
            import copy
            temp_probe = copy.deepcopy(probe)
            temp_probe.fit(pseudo_ref)
            s = temp_probe.score(pseudo_window)
            null_scores.append(s)

        self.null_scores = np.sort(null_scores)

    def compute_e_value(self, observed_score: float) -> float:
        """Convert observed statistic to e-value.

        Uses the empirical null CDF to transform the score to [0, 1],
        then applies the betting formula.
        """
        # Empirical CDF: fraction of null scores <= observed
        cdf_value = np.searchsorted(self.null_scores, observed_score) / len(self.null_scores)

        # Betting e-value: e = 1 + λ * (cdf_value - 0.5)
        # Under H0: cdf_value ~ U[0,1], so E[cdf_value] = 0.5, E[e] = 1
        e = 1.0 + self.bet_fraction * (cdf_value - 0.5)

        return max(e, 0.0)  # Ensure non-negative (should be by construction if λ < 2)
```

**CRITICAL NOTE on e-value validity**:
- The betting e-value `e = 1 + λ(U - 0.5)` where U = F₀(S) ~ Uniform[0,1] under H₀ has E[e] = 1 exactly.
- Under H₁ (shift exists), S tends to be larger, so F₀(S) → 1, and e → 1 + λ/2 > 1.
- The product ∏ e_t grows geometrically under H₁ (evidence accumulates).
- Under H₀, the product is a nonnegative supermartingale (Ville's inequality applies).

**ALTERNATIVE (simpler, if you want to avoid permutation cost)**:
Use a Gaussian approximation for the null distribution of each statistic, estimated from x_ref bootstrap. This is less principled but much faster. For the university project, both approaches are acceptable.

---

### 3.7 E-Value Merger (`mssd/sequential/merger.py`)

We have three e-value streams (one per probe). We need to combine them into a single evidence stream.

#### Theory (Vovk & Wang, 2021; Ramdas & Wang, 2024)

The **weighted arithmetic mean** of e-values is always a valid e-value, regardless of dependence:

```
E_combined(t) = w₁ * e₁(t) + w₂ * e₂(t) + w₃ * e₃(t)
```

where w₁ + w₂ + w₃ = 1, wᵢ > 0.

This is **the only admissible merging function** for arbitrarily dependent e-values (Vovk & Wang 2021, Theorem).

For the **sequential product** (accumulated evidence over time):

```
M(t) = ∏_{s=1}^{t} E_combined(s)
```

Under H₀, M(t) is a nonnegative supermartingale with E[M(t)] ≤ 1.
Under H₁, M(t) grows, and we reject when M(t) ≥ 1/α.

```python
class EValueMerger:
    """Merge multiple e-value streams into a single sequential test.

    Parameters
    ----------
    weights : list of float
        Weights for each probe. Must sum to 1. Default: equal weights.
    threshold : float
        Rejection threshold. Default: 1/0.05 = 20 (for α = 0.05 false alarm rate).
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
        self.log_wealth = 0.0  # log(M(t)), to avoid numerical overflow
        self.history = []      # list of (t, e_combined, log_wealth, alarm)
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
            Keys: 'alarm' (bool), 'e_combined' (float),
                  'log_wealth' (float), 'individual_e_values' (list),
                  't' (int)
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
            'wealth': np.exp(self.log_wealth),
            'individual_e_values': e_values.tolist(),
            't': self.t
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

        # Compute per-probe cumulative log-wealth
        n_probes = len(self.history[0]['individual_e_values'])
        per_probe_log_wealth = np.zeros(n_probes)

        for record in self.history:
            for i, e in enumerate(record['individual_e_values']):
                per_probe_log_wealth[i] += np.log(max(e, 1e-300))

        return {
            'per_probe_log_wealth': per_probe_log_wealth.tolist(),
            'dominant_probe': int(np.argmax(per_probe_log_wealth)),
        }
```

**DESIGN NOTES**:

- **Equal weights by default**: w₁ = w₂ = w₃ = 1/3. The paper can discuss sensitivity to weights.
- **Log-space accumulation**: The product M(t) can be astronomically large under strong shifts. Working in log-space avoids overflow.
- **Diagnostic**: The per-probe log-wealth identifies *which* probe accumulated the most evidence. This is the "actionable diagnostic" — if probe 2 (tails) dominates, the shift is in the tails.

---

### 3.8 Main Monitor (`mssd/monitor.py`)

```python
class MultiScaleShiftMonitor:
    """Main orchestrator. Combines probes, calibration, windowing, and sequential testing.

    Parameters
    ----------
    probes : list of BaseProbe
        Default: [BodyProbeKS(), TailProbeCVaR(), StructureProbe()]
    window_size : int
        Default: 200
    stride : int
        Default: 50
    alpha : float
        False alarm rate. Default: 0.05
    weights : list of float or None
        Probe weights for merging. Default: equal.
    n_permutations : int
        For e-value calibration. Default: 500.
    """

    def __init__(self, probes=None, window_size=200, stride=50,
                 alpha=0.05, weights=None, n_permutations=500,
                 bet_fraction=0.5):
        # ... initialize all components

    def fit(self, x_ref: np.ndarray) -> 'MultiScaleShiftMonitor':
        """Fit on reference data.

        1. Fit each probe on x_ref.
        2. Calibrate each probe's e-value via permutation.
        """
        for probe in self.probes:
            probe.fit(x_ref)

        for probe, calibrator in zip(self.probes, self.calibrators):
            calibrator.calibrate(probe, x_ref, self.window_size)

        return self

    def update(self, x_new: np.ndarray) -> Optional[dict]:
        """Feed new data point(s). Returns result dict if window completed.

        Parameters
        ----------
        x_new : np.ndarray
            Shape (n_features,) or (n_samples, n_features)

        Returns
        -------
        result : dict or None
            If a full window was completed, returns detection result.
            Keys: 'alarm', 'e_combined', 'log_wealth', 'individual_e_values',
                  'probe_names', 'diagnostic', 't'
        """
        window = self.windower.update(x_new)
        if window is None:
            return None

        # Score each probe
        scores = [probe.score(window) for probe in self.probes]

        # Convert to e-values
        e_values = [cal.compute_e_value(s)
                    for cal, s in zip(self.calibrators, scores)]

        # Merge and test
        result = self.merger.update(e_values)
        result['probe_names'] = [p.name() for p in self.probes]
        result['raw_scores'] = scores

        if result['alarm']:
            result['diagnostic'] = self.merger.get_diagnostic()

        return result

    def run_offline(self, x_stream: np.ndarray, chunk_size: int = 1) -> list:
        """Run on a full dataset in offline mode (simulating streaming).

        Parameters
        ----------
        x_stream : np.ndarray, shape (T, n_features)
        chunk_size : int
            Samples fed per step.

        Returns
        -------
        results : list of dict
            One result per completed window.
        """
        results = []
        for i in range(0, len(x_stream), chunk_size):
            chunk = x_stream[i:i+chunk_size]
            r = self.update(chunk)
            if r is not None:
                results.append(r)
        return results
```

---

## 4. SYNTHETIC DATA GENERATORS (`mssd/data/synthetic.py`)

These generate controlled shifts for experiments. Each generator takes reference parameters and a shift specification.

### 4.1 Base Reference Generator

```python
def generate_reference(n_samples: int, n_features: int,
                       correlation: float = 0.0,
                       seed: int = 42) -> np.ndarray:
    """Generate reference data from multivariate Gaussian.

    Parameters
    ----------
    n_samples : int
    n_features : int
    correlation : float
        Off-diagonal correlation. 0 = independent, 0.5 = moderate correlation.
    seed : int

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    """
    rng = np.random.default_rng(seed)
    # Correlation matrix: identity + uniform off-diagonal
    cov = np.eye(n_features) * (1 - correlation) + np.ones((n_features, n_features)) * correlation
    return rng.multivariate_normal(np.zeros(n_features), cov, size=n_samples)
```

### 4.2 Shift Types

Each returns a stream of shape (T, n_features) where the shift begins at time `t_shift`.

```python
def generate_mean_shift(x_ref_params, T: int, t_shift: int,
                        delta: float = 1.0, affected_features: list = None,
                        seed: int = 42) -> np.ndarray:
    """Mean shift: one or more features shift their mean by delta at t_shift.

    This is the BODY probe's specialty.
    """
    pass

def generate_variance_shift(x_ref_params, T: int, t_shift: int,
                            scale_factor: float = 2.0,
                            affected_features: list = None,
                            seed: int = 42) -> np.ndarray:
    """Variance shift: one or more features' variance multiplied by scale_factor.

    Detected by body AND tails (since tails expand with variance).
    """
    pass

def generate_tail_shift(x_ref_params, T: int, t_shift: int,
                        contamination_frac: float = 0.05,
                        tail_multiplier: float = 5.0,
                        affected_features: list = None,
                        seed: int = 42) -> np.ndarray:
    """Tail-only shift: replace a fraction of samples with extreme values.

    Models real-world scenario: rare subpopulation changes frequency.
    After t_shift, with probability contamination_frac, a sample is drawn
    from N(0, tail_multiplier^2 * I) instead of the reference distribution.

    This is the TAIL (CVaR) probe's specialty.
    The body probe should be blind or slow to detect this (because
    the mean and variance barely change at 5% contamination).
    """
    pass

def generate_correlation_shift(x_ref_params, T: int, t_shift: int,
                               new_correlation: float = 0.7,
                               affected_pairs: list = None,
                               seed: int = 42) -> np.ndarray:
    """Correlation structure shift: marginals stay the same, correlations change.

    After t_shift, the correlation between specified feature pairs changes
    from original to new_correlation, while marginal distributions remain
    identical (same mean, same variance, same tails).

    This is the STRUCTURE probe's specialty.
    Body and tail probes should be blind to this.

    Implementation: use Cholesky decomposition to create samples with
    the desired correlation matrix while preserving marginal distributions.
    """
    pass

def generate_gradual_shift(x_ref_params, T: int, t_shift: int,
                           shift_type: str, max_intensity: float,
                           ramp_duration: int = 500,
                           seed: int = 42) -> np.ndarray:
    """Gradual shift: intensity ramps linearly from 0 to max_intensity
    over ramp_duration steps starting at t_shift.

    shift_type : 'mean', 'tail', or 'correlation'
    """
    pass
```

**CRITICAL for Experiment 1**: The tail shift must be carefully designed so that:
- The **mean** of the shifted distribution barely changes (contamination_frac * tail_multiplier ≈ 0.25 shift in mean at 5% contamination with multiplier 5 — small).
- The **KS statistic** barely changes (because 95% of data is unchanged).
- But the **CVaR** changes dramatically (because the average of the 5% most extreme values is now dominated by the contamination).

---

## 5. REAL DATA LOADERS (`mssd/data/`)

### 5.1 Folktables / ACS Income (`mssd/data/folktables.py`)

```python
def load_folktables_income(states: list = ['CA'],
                           years: list = [2014, 2015, 2016, 2017, 2018],
                           download: bool = True) -> dict:
    """Load ACS Income prediction task data.

    Returns dict with keys = years, values = (features, labels) arrays.

    The temporal shift between years is natural and documented.
    Use year 2014 as reference, subsequent years as streaming data.

    Features (10 numerical after encoding):
    AGEP, SCHL, MAR, RELP, DIS, ESP, CIT, MIG, MIL, ANC, ...

    Install: pip install folktables
    """
    from folktables import ACSDataSource, ACSIncome

    data_by_year = {}
    for year in years:
        source = ACSDataSource(survey_year=year, horizon='1-Year', survey='person')
        acs_data = source.get_data(states=states, download=download)
        features, labels, _ = ACSIncome.df_to_numpy(acs_data)
        data_by_year[year] = {'features': features, 'labels': labels}

    return data_by_year
```

### 5.2 Gas Sensor Array Drift (`mssd/data/gas_sensor.py`)

```python
def load_gas_sensor_drift(data_path: str = None) -> dict:
    """Load UCI Gas Sensor Array Drift dataset.

    13,910 measurements from 16 chemical sensors over 36 months.
    Contains documented sensor drift (batch effect).
    10 batches representing different time periods.

    Download from: https://archive.ics.uci.edu/ml/datasets/Gas+Sensor+Array+Drift+Dataset

    Returns dict with keys = batch_ids, values = feature arrays.
    Use batch 1 as reference, later batches as stream.
    """
    pass
```

---

## 6. EXPERIMENTS

### 6.1 Experiment 1: Probe Specialization

**Goal**: Demonstrate that each probe detects the shift type it's designed for, while other probes are blind or slow.

**Protocol**:
1. Generate reference data: 1000 samples, 10 features, moderate correlation (0.3).
2. For each shift type (mean, tail, correlation):
   a. Generate stream: 2000 samples, shift at t=500.
   b. Run each probe INDIVIDUALLY (not the combined monitor).
   c. Record the test statistic trajectory over time.
   d. Record detection time (first window where the e-value crosses threshold).
3. Repeat 50 times with different seeds. Report mean ± std detection delay.

**Expected results table**:

| Shift Type    | Body Probe | Tail Probe | Structure Probe |
|---------------|-----------|-----------|-----------------|
| Mean shift    | **Fast**  | Moderate  | Blind           |
| Tail shift    | Slow/Blind| **Fast**  | Blind           |
| Corr shift    | Blind     | Blind     | **Fast**        |

**Visualization**: 3×3 grid of plots. Rows = shift types. Columns = probes. Each plot shows the e-value accumulation over time (log scale). The diagonal should show strong, early signal. Off-diagonal should be flat or slow.

### 6.2 Experiment 2: Detection Delay Comparison

**Goal**: Show that the multi-probe combined detector is at least as fast as the best individual probe, and strictly faster for mixed shifts.

**Protocol**:
1. Same setup as Exp 1, plus a **mixed shift** (mean + tail + correlation simultaneously).
2. Compare detection delays:
   - Each individual probe alone
   - The combined 3-probe monitor
   - **Baselines**: global MMD (alibi-detect), global KS (alibi-detect), C2ST (classifier two-sample test from alibi-detect)
3. For baselines, use the same sequential testing framework (e-values) for fair comparison.

**Key metric**: **Average detection delay** (ADD) = average number of samples from shift onset to detection, across 50 runs.

### 6.3 Experiment 3: Dimensionality Effect

**Goal**: How does performance scale with the number of features?

**Protocol**:
1. Fix shift type (tail shift, the hardest case).
2. Vary n_features in {10, 50, 100, 200}.
3. Run all probes. Record detection delay.
4. Optionally: add an **autoencoder** dimensionality reduction step (compress to 10 latent dims) and compare.

**Expected finding**: Body and tail probes degrade gracefully. Structure probe degrades faster (curse of dimensionality in correlation estimation). Autoencoder helps at d ≥ 100.

### 6.4 Experiment 4: Real Data

**Goal**: Validate on natural distribution shift.

**Protocol with Folktables**:
1. Reference: ACS Income, California, 2014.
2. Stream: California 2015, 2016, 2017, 2018 (concatenated chronologically).
3. Run the full monitor. Report alarms and diagnostics.
4. Interpret: which probe fires first? Does this match known temporal trends in census data?

**Protocol with Gas Sensor** (alternative):
1. Reference: Batch 1.
2. Stream: Batches 2-10 in sequence.
3. Same analysis.

---

## 7. BASELINES TO IMPLEMENT/WRAP

Use `alibi-detect` where possible to avoid reimplementing well-tested code.

```python
# alibi-detect baselines
from alibi_detect.cd import MMDDrift, KSDrift, ClassifierDrift

# Wrap them in the same interface:
class AlibiDetectBaseline(BaseProbe):
    """Wrapper for alibi-detect drift detectors."""

    def __init__(self, detector_class, **kwargs):
        self.detector_class = detector_class
        self.kwargs = kwargs

    def fit(self, x_ref: np.ndarray):
        self.detector = self.detector_class(
            x_ref, backend='pytorch', p_val=0.05, **self.kwargs
        )

    def score(self, x_window: np.ndarray) -> float:
        preds = self.detector.predict(x_window, return_p_val=True)
        p_val = preds['data']['p_val']
        # Convert p-value to a score (1 - p_val, so higher = more evidence of shift)
        return 1.0 - float(p_val)
```

---

## 8. REQUIREMENTS

```
# requirements.txt
numpy>=1.24
scipy>=1.10
scikit-learn>=1.2
pandas>=1.5
matplotlib>=3.7
seaborn>=0.12
tqdm>=4.65

# Optional — for baselines
alibi-detect[torch]>=0.11
torch>=2.0

# Optional — for real datasets
folktables>=0.0.11

# Optional — for experiments
jupyter>=1.0
```

---

## 9. IMPLEMENTATION PRIORITY (ordered)

1. **Phase 1 — Core framework** (get something running end-to-end):
   - `windowing.py`
   - `base.py` (probe ABC)
   - `body_probe.py` (KS version only)
   - `tail_probe.py` (CVaR)
   - `structure_probe.py` (Frobenius only)
   - `e_value.py` (simple version — use permutation calibration)
   - `merger.py`
   - `monitor.py`
   - `synthetic.py` (mean shift + tail shift only)
   - **Test**: run on synthetic mean shift and tail shift, verify body detects mean, CVaR detects tail.

2. **Phase 2 — Experiments 1 & 2**:
   - Complete all synthetic shift generators
   - `exp1_probe_specialization.py`
   - `exp2_detection_delay.py`
   - Plotting functions
   - Add alibi-detect baselines

3. **Phase 3 — Real data & scaling**:
   - `folktables.py` loader
   - `exp4_real_data.py`
   - `exp3_dimensionality.py`
   - Add MMD body probe variant
   - Add spectral structure probe variant

4. **Phase 4 — Polish**:
   - Unit tests
   - Notebooks
   - README
   - Ablation: sensitivity to window_size, alpha, weights

---

## 10. KEY REFERENCES (for implementation decisions)

| Ref | What to use from it |
|-----|-------------------|
| Podkopaev & Ramdas (2022) | Sequential framework, confidence sequences, betting e-values |
| Gretton et al. (2012) | MMD estimator, median heuristic, kernel choice |
| Rabanser et al. (2019) | Benchmark methodology template, baseline comparison protocol |
| He, Hsu & Hu (2010) | CVaR as two-sample test statistic (COVES test) |
| Vovk & Wang (2021) | E-value merging: weighted arithmetic mean is the only admissible method |
| Shin et al. (2024) "E-detectors" | E-detector = sum of e-processes started at consecutive times. CUSUM-style and Shiryaev-Roberts-style e-detectors. Nonparametric framework. |
| Ramdas, Grünwald, Vovk & Shafer (2024) monograph "Hypothesis Testing with E-values" | **Definitive reference** on e-values (~200 pages). Covers merging, e-processes, FDR control, composite nulls. More complete than individual papers. Use for implementation details on betting strategies and admissible merging. |
| Roschewitz et al. (MICCAI 2025) | Unsupervised shift *identification* (prevalence vs covariate vs mixed) for imaging. Cite in discussion as concurrent diagnostic work. **Not a competitor** — different decomposition axis, batch not sequential, imaging not tabular. |
| Maia Polo et al. (2023) "DetectShift" | Unified framework for shift diagnostics via KL divergence. Tests P(X,Y), P(X), P(Y\|X) etc. **Requires labels** for most tests, batch only. Cite as related diagnostic framework — MSSD is unsupervised, sequential, and decomposes by distributional location not causal type. |

---

## 11. COMMON PITFALLS TO AVOID

1. **Permutation calibration is expensive**. With 500 permutations × 3 probes, fit time can be minutes. Cache the null distributions. Consider parallelizing with joblib.

2. **E-values can be < 1 for extended periods under H₀**. The product M(t) fluctuates. Don't panic if it dips below 1 — that's normal. Only sustained growth above threshold = alarm.

3. **Feature standardization must use REFERENCE statistics**. Never compute mean/std from the window — that defeats the purpose. Always transform using ref_mean, ref_std computed at fit time.

4. **CVaR with tiny windows**: If window_size=100 and alpha=0.05, you have 5 samples in the tail. The CVaR estimate will be noisy. Increase alpha to 0.10 or window_size to 200+.

5. **Correlation matrix with d > n_window**: If n_features > window_size, the sample correlation matrix is singular and unreliable. Either subsample features, use regularized covariance (Ledoit-Wolf), or switch to spectral method with few eigenvalues.

6. **The synthetic tail shift must NOT change the mean noticeably**. If contamination_frac × tail_multiplier is too large, the body probe will also detect it, and the experiment loses its point. Keep contamination_frac ≤ 0.05 and verify that the body probe doesn't fire.

7. **alibi-detect's p-values are NOT e-values**. When wrapping alibi-detect for baseline comparison, convert p-values to e-values via calibration (e.g., `e = 1/p` is a valid but conservative e-value, or use the betting approach).

8. **DetectShift (Maia Polo et al.) is NOT a baseline to compare against directly**. It decomposes by *causal shift type* (covariate/concept/label) and requires labels for most tests. MSSD decomposes by *distributional location* (body/tails/structure) and is fully unsupervised. Cite it in the related work discussion, but don't try to run it as a baseline — the problem formulations are different.

---

## 12. TESTING STRATEGY

```python
# tests/test_probes.py
def test_body_probe_no_shift():
    """Score should be low when window = reference (no shift)."""

def test_body_probe_mean_shift():
    """Score should be high when window has shifted mean."""

def test_tail_probe_tail_shift():
    """CVaR score should be high when tails change."""

def test_tail_probe_mean_shift_insensitive():
    """CVaR score should be LOW for pure mean shift (tails move together)."""
    # This validates that the tail probe is complementary to body.

def test_structure_probe_correlation_shift():
    """Structure score should be high when correlations change."""

def test_structure_probe_mean_shift_insensitive():
    """Structure score should be LOW for pure mean shift."""

# tests/test_sequential.py
def test_e_value_mean_one_under_null():
    """Average e-value over many permutations should be ≈ 1."""

def test_merger_false_alarm_rate():
    """Over many runs with no shift, alarm rate should be ≤ alpha."""
    # This is the most important test. Run 200 no-shift streams,
    # check that alarm rate is ≤ 0.05. This validates the entire pipeline.

def test_merger_power():
    """Under shift, alarm should fire with high probability."""
```

---

## 13. EXPECTED OUTPUT FORMAT

Each experiment produces:
1. A **results CSV** with columns: `run_id, shift_type, probe_name, detection_delay, alarm_fired, ...`
2. **Plots** saved as PDF/PNG in `experiments/figures/`
3. A **summary table** (printed and saved) matching the paper's table format.

The main result plot for the paper is the **3×3 heatmap** of detection delays (Experiment 1) and the **bar chart** comparing combined vs individual vs baselines (Experiment 2).
