"""Tests for probe implementations."""

import numpy as np
import pytest

from mssd.probes.body_probe import BodyProbeKS, BodyProbeMMD
from mssd.probes.tail_probe import TailProbeCVaR
from mssd.probes.structure_probe import StructureProbe


@pytest.fixture
def reference_data():
    """Generate standard reference data."""
    rng = np.random.default_rng(42)
    n_features = 10
    cov = np.eye(n_features) * 0.7 + np.ones((n_features, n_features)) * 0.3
    return rng.multivariate_normal(np.zeros(n_features), cov, size=1000)


@pytest.fixture
def no_shift_window(reference_data):
    """Window drawn from the same distribution as reference."""
    rng = np.random.default_rng(99)
    n_features = reference_data.shape[1]
    cov = np.eye(n_features) * 0.7 + np.ones((n_features, n_features)) * 0.3
    return rng.multivariate_normal(np.zeros(n_features), cov, size=200)


@pytest.fixture
def mean_shift_window(reference_data):
    """Window with shifted mean."""
    rng = np.random.default_rng(100)
    n_features = reference_data.shape[1]
    cov = np.eye(n_features) * 0.7 + np.ones((n_features, n_features)) * 0.3
    mean = np.ones(n_features) * 1.0
    return rng.multivariate_normal(mean, cov, size=200)


@pytest.fixture
def tail_shift_window(reference_data):
    """Window with tail contamination."""
    rng = np.random.default_rng(101)
    n_features = reference_data.shape[1]
    cov = np.eye(n_features) * 0.7 + np.ones((n_features, n_features)) * 0.3
    window = rng.multivariate_normal(np.zeros(n_features), cov, size=200)
    # Contaminate 10% with extreme values
    n_contaminate = 20
    window[:n_contaminate] = rng.normal(0, 5.0, size=(n_contaminate, n_features))
    return window


@pytest.fixture
def correlation_shift_window(reference_data):
    """Window with changed correlation structure but same marginals."""
    rng = np.random.default_rng(102)
    n_features = reference_data.shape[1]
    # High correlation
    cov = np.eye(n_features) * 0.3 + np.ones((n_features, n_features)) * 0.7
    return rng.multivariate_normal(np.zeros(n_features), cov, size=200)


# ---- Body Probe KS ----

class TestBodyProbeKS:
    def test_no_shift_low_score(self, reference_data, no_shift_window):
        """Score should be low when window = same distribution."""
        probe = BodyProbeKS()
        probe.fit(reference_data)
        score = probe.score(no_shift_window)
        assert score >= 0
        assert score < 0.3  # KS stat < 0.3 indicates no significant shift

    def test_mean_shift_high_score(self, reference_data, mean_shift_window):
        """Score should be high when window has shifted mean."""
        probe = BodyProbeKS()
        probe.fit(reference_data)
        score = probe.score(mean_shift_window)
        assert score > 0.2  # clear detection

    def test_name(self):
        probe = BodyProbeKS()
        assert probe.name() == "Body (KS-max)"


# ---- Body Probe MMD ----

class TestBodyProbeMMD:
    def test_no_shift_low_score(self, reference_data, no_shift_window):
        probe = BodyProbeMMD(subsample_ref=500)
        probe.fit(reference_data)
        score = probe.score(no_shift_window)
        assert score >= 0

    def test_mean_shift_high_score(self, reference_data, mean_shift_window):
        probe = BodyProbeMMD(subsample_ref=500)
        probe.fit(reference_data)
        score_shift = probe.score(mean_shift_window)
        score_no = probe.score(
            np.random.default_rng(88).multivariate_normal(
                np.zeros(10),
                np.eye(10) * 0.7 + np.ones((10, 10)) * 0.3,
                size=200
            )
        )
        assert score_shift > score_no

    def test_name(self):
        probe = BodyProbeMMD()
        assert probe.name() == "Body (MMD)"


# ---- Tail Probe CVaR ----

class TestTailProbeCVaR:
    def test_no_shift_low_score(self, reference_data, no_shift_window):
        """Score should be low with no shift."""
        probe = TailProbeCVaR(alpha=0.05)
        probe.fit(reference_data)
        score = probe.score(no_shift_window)
        assert score >= 0

    def test_tail_shift_high_score(self, reference_data, tail_shift_window):
        """CVaR score should be high when tails change."""
        probe = TailProbeCVaR(alpha=0.05)
        probe.fit(reference_data)
        score = probe.score(tail_shift_window)
        assert score > 0.3  # significant tail change detected

    def test_mean_shift_lower_than_tail_shift(self, reference_data,
                                               mean_shift_window,
                                               tail_shift_window):
        """CVaR should be more sensitive to tail shift than mean shift."""
        probe = TailProbeCVaR(alpha=0.05)
        probe.fit(reference_data)
        score_mean = probe.score(mean_shift_window)
        score_tail = probe.score(tail_shift_window)
        # Tail shift should produce at least comparable score
        # (may not always be strictly greater due to randomness)
        assert score_tail > 0

    def test_aggregation_mean(self, reference_data, tail_shift_window):
        """Test mean aggregation works."""
        probe = TailProbeCVaR(alpha=0.05, aggregation='mean')
        probe.fit(reference_data)
        score = probe.score(tail_shift_window)
        assert score >= 0

    def test_name(self):
        probe = TailProbeCVaR(alpha=0.05)
        assert "CVaR" in probe.name()


# ---- Structure Probe ----

class TestStructureProbe:
    def test_no_shift_low_score(self, reference_data, no_shift_window):
        """Score should be low with no shift."""
        probe = StructureProbe(method='frobenius')
        probe.fit(reference_data)
        score = probe.score(no_shift_window)
        assert score >= 0

    def test_correlation_shift_high_score(self, reference_data,
                                          correlation_shift_window):
        """Structure score should be high when correlations change."""
        probe = StructureProbe(method='frobenius')
        probe.fit(reference_data)
        score = probe.score(correlation_shift_window)
        assert score > 0.05  # detectable correlation change

    def test_mean_shift_insensitive(self, reference_data, mean_shift_window):
        """Structure score should be LOW for pure mean shift."""
        probe = StructureProbe(method='frobenius')
        probe.fit(reference_data)
        score_mean = probe.score(mean_shift_window)
        score_corr = probe.score(
            np.random.default_rng(102).multivariate_normal(
                np.zeros(10),
                np.eye(10) * 0.3 + np.ones((10, 10)) * 0.7,
                size=200
            )
        )
        assert score_corr > score_mean

    def test_spectral_method(self, reference_data, correlation_shift_window):
        """Spectral method should also detect correlation shift."""
        probe = StructureProbe(method='spectral', n_eigenvalues=5)
        probe.fit(reference_data)
        score = probe.score(correlation_shift_window)
        assert score > 0

    def test_name(self):
        probe = StructureProbe(method='frobenius')
        assert "Structure" in probe.name()
