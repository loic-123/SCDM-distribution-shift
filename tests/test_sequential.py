"""Tests for sequential testing framework (e-values, merger, detector)."""

import numpy as np
import pytest

from mssd.probes.body_probe import BodyProbeKS
from mssd.probes.tail_probe import TailProbeCVaR
from mssd.sequential.e_value import EValueCalibrator
from mssd.sequential.merger import EValueMerger
from mssd.sequential.detector import SingleProbeDetector


@pytest.fixture
def reference_data():
    rng = np.random.default_rng(42)
    return rng.standard_normal((1000, 5))


@pytest.fixture
def calibrated_probe(reference_data):
    """Return a fitted+calibrated KS probe."""
    probe = BodyProbeKS()
    probe.fit(reference_data)
    calibrator = EValueCalibrator(n_permutations=200, bet_fraction=0.5)
    calibrator.calibrate(probe, reference_data, window_size=200)
    return probe, calibrator


class TestEValueCalibrator:
    def test_null_scores_sorted(self, reference_data):
        """Null scores should be sorted after calibration."""
        probe = BodyProbeKS()
        probe.fit(reference_data)
        cal = EValueCalibrator(n_permutations=100, bet_fraction=0.5)
        cal.calibrate(probe, reference_data, window_size=200)
        assert np.all(np.diff(cal.null_scores) >= 0)

    def test_e_value_range(self, calibrated_probe, reference_data):
        """E-values should be in valid range with bet_fraction=0.5."""
        probe, cal = calibrated_probe
        rng = np.random.default_rng(55)
        window = rng.standard_normal((200, 5))
        score = probe.score(window)
        e = cal.compute_e_value(score)
        # With bet_fraction=0.5: e in [0.75, 1.25]
        assert 0.0 <= e <= 1.5

    def test_e_value_mean_approximately_one_under_null(self, reference_data):
        """Average e-value over many null windows should be approximately 1."""
        probe = BodyProbeKS()
        probe.fit(reference_data)
        cal = EValueCalibrator(n_permutations=200, bet_fraction=0.5)
        cal.calibrate(probe, reference_data, window_size=200)

        rng = np.random.default_rng(77)
        e_values = []
        for _ in range(100):
            window = rng.standard_normal((200, 5))
            score = probe.score(window)
            e = cal.compute_e_value(score)
            e_values.append(e)

        mean_e = np.mean(e_values)
        # Should be close to 1.0 under H0
        assert 0.8 < mean_e < 1.2, f"Mean e-value = {mean_e}, expected ~1.0"

    def test_e_value_above_one_under_shift(self, reference_data):
        """E-values should tend to be > 1 under shift."""
        probe = BodyProbeKS()
        probe.fit(reference_data)
        cal = EValueCalibrator(n_permutations=200, bet_fraction=0.5)
        cal.calibrate(probe, reference_data, window_size=200)

        rng = np.random.default_rng(88)
        e_values = []
        for _ in range(50):
            window = rng.standard_normal((200, 5)) + 2.0  # strong shift
            score = probe.score(window)
            e = cal.compute_e_value(score)
            e_values.append(e)

        mean_e = np.mean(e_values)
        assert mean_e > 1.0, f"Mean e-value = {mean_e}, expected > 1.0"

    def test_uncalibrated_raises(self):
        """Should raise if compute_e_value called before calibrate."""
        cal = EValueCalibrator()
        with pytest.raises(RuntimeError):
            cal.compute_e_value(0.5)

    def test_bet_fraction_bounds(self):
        """Bet fraction must be in (0, 2)."""
        with pytest.raises(AssertionError):
            EValueCalibrator(bet_fraction=0.0)
        with pytest.raises(AssertionError):
            EValueCalibrator(bet_fraction=2.0)


class TestEValueMerger:
    def test_equal_weights_default(self):
        merger = EValueMerger(n_probes=3, alpha=0.05)
        assert np.allclose(merger.weights, [1/3, 1/3, 1/3])

    def test_custom_weights(self):
        merger = EValueMerger(weights=[0.5, 0.3, 0.2], alpha=0.05)
        assert np.allclose(merger.weights, [0.5, 0.3, 0.2])

    def test_no_alarm_under_null(self):
        """With e-values around 1, should not alarm."""
        merger = EValueMerger(n_probes=3, alpha=0.05)
        for _ in range(100):
            result = merger.update([1.0, 1.0, 1.0])
        assert not result['alarm']

    def test_alarm_under_shift(self):
        """With consistently high e-values, should eventually alarm."""
        merger = EValueMerger(n_probes=3, alpha=0.05)
        alarmed = False
        for _ in range(100):
            result = merger.update([1.25, 1.25, 1.25])
            if result['alarm']:
                alarmed = True
                break
        assert alarmed, "Should have alarmed with consistently high e-values"

    def test_reset(self):
        merger = EValueMerger(n_probes=3, alpha=0.05)
        merger.update([1.25, 1.25, 1.25])
        assert merger.log_wealth > 0
        merger.reset()
        assert merger.log_wealth == 0.0
        assert merger.t == 0

    def test_diagnostic(self):
        merger = EValueMerger(n_probes=3, alpha=0.05)
        # Probe 1 gets high e-values, others neutral
        for _ in range(10):
            merger.update([1.25, 1.0, 0.9])
        diag = merger.get_diagnostic()
        assert diag['dominant_probe'] == 0

    def test_history_df(self):
        merger = EValueMerger(n_probes=2, alpha=0.05)
        merger.update([1.1, 0.9])
        merger.update([1.2, 1.0])
        df = merger.get_history_df()
        assert len(df) == 2
        assert 't' in df.columns


class TestSingleProbeDetector:
    def test_no_alarm_no_shift(self, calibrated_probe):
        """No alarm when scoring null data."""
        probe, cal = calibrated_probe
        detector = SingleProbeDetector(probe, cal, alpha=0.05)

        rng = np.random.default_rng(66)
        for _ in range(20):
            window = rng.standard_normal((200, 5))
            result = detector.update(window)

        assert not result['alarm']

    def test_alarm_with_shift(self, calibrated_probe):
        """Should alarm when scoring shifted data."""
        probe, cal = calibrated_probe
        detector = SingleProbeDetector(probe, cal, alpha=0.05)

        rng = np.random.default_rng(77)
        alarmed = False
        for _ in range(50):
            window = rng.standard_normal((200, 5)) + 3.0  # strong shift
            result = detector.update(window)
            if result['alarm']:
                alarmed = True
                break

        assert alarmed, "Should have alarmed with strong mean shift"

    def test_reset(self, calibrated_probe):
        probe, cal = calibrated_probe
        detector = SingleProbeDetector(probe, cal)
        window = np.random.default_rng(88).standard_normal((200, 5))
        detector.update(window)
        assert detector.log_wealth != 0
        detector.reset()
        assert detector.log_wealth == 0.0
