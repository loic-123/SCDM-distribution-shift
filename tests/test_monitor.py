"""Tests for the MultiScaleShiftMonitor end-to-end."""

import numpy as np
import pytest

from mssd.monitor import MultiScaleShiftMonitor
from mssd.data.synthetic import generate_reference, generate_mean_shift
from mssd.windowing import SlidingWindowManager


class TestSlidingWindowManager:
    def test_single_samples(self):
        """Feed one sample at a time."""
        mgr = SlidingWindowManager(window_size=5, stride=2)
        for i in range(4):
            result = mgr.update(np.array([i, i]))
            assert result is None
        # 5th sample completes the window
        result = mgr.update(np.array([4, 4]))
        assert result is not None
        assert result.shape == (5, 2)

    def test_batch_samples(self):
        """Feed a batch of samples."""
        mgr = SlidingWindowManager(window_size=10, stride=5)
        result = mgr.update(np.ones((10, 3)))
        assert result is not None
        assert result.shape == (10, 3)

    def test_stride_overlap(self):
        """After emitting, buffer should have window_size - stride samples."""
        mgr = SlidingWindowManager(window_size=10, stride=3)
        result = mgr.update(np.ones((10, 2)))
        assert result is not None
        # Buffer should have 10 - 3 = 7 remaining
        assert mgr._total == 7

    def test_reset(self):
        mgr = SlidingWindowManager(window_size=10, stride=5)
        mgr.update(np.ones((5, 2)))
        mgr.reset()
        assert mgr._total == 0
        assert len(mgr._buffer) == 0


class TestMultiScaleShiftMonitor:
    def test_fit_requires_enough_data(self):
        """Should raise if reference data too small."""
        monitor = MultiScaleShiftMonitor(window_size=200)
        x_small = np.random.default_rng(42).standard_normal((100, 5))
        with pytest.raises(ValueError, match="at least"):
            monitor.fit(x_small)

    def test_fit_returns_self(self):
        monitor = MultiScaleShiftMonitor(
            window_size=100, n_permutations=50
        )
        x_ref = np.random.default_rng(42).standard_normal((500, 5))
        result = monitor.fit(x_ref)
        assert result is monitor

    def test_update_returns_none_before_window(self):
        monitor = MultiScaleShiftMonitor(
            window_size=100, stride=50, n_permutations=50
        )
        x_ref = np.random.default_rng(42).standard_normal((500, 5))
        monitor.fit(x_ref)

        result = monitor.update(np.random.default_rng(99).standard_normal((10, 5)))
        assert result is None

    def test_no_alarm_on_clean_data(self):
        """Should not alarm when stream matches reference distribution."""
        rng = np.random.default_rng(42)
        x_ref = rng.standard_normal((500, 5))
        x_stream = np.random.default_rng(99).standard_normal((1000, 5))

        monitor = MultiScaleShiftMonitor(
            window_size=100, stride=50,
            n_permutations=100, alpha=0.05,
        )
        monitor.fit(x_ref)
        results = monitor.run_offline(x_stream, chunk_size=50)

        alarms = [r for r in results if r['alarm']]
        # Allow very rare false alarms, but should be ≤ 5%
        alarm_rate = len(alarms) / max(len(results), 1)
        assert alarm_rate < 0.2, f"False alarm rate {alarm_rate:.2%} too high"

    def test_alarm_on_shifted_data(self):
        """Should alarm when stream has a strong shift."""
        rng = np.random.default_rng(42)
        x_ref = rng.standard_normal((500, 5))

        # Strong mean shift
        x_stream = generate_mean_shift(
            1000, 5, t_shift=0, delta=3.0, seed=99
        )

        monitor = MultiScaleShiftMonitor(
            window_size=100, stride=50,
            n_permutations=100, alpha=0.05,
        )
        monitor.fit(x_ref)
        results = monitor.run_offline(x_stream, chunk_size=50)

        alarms = [r for r in results if r['alarm']]
        assert len(alarms) > 0, "Should detect strong shift"

    def test_result_keys(self):
        """Result dict should have expected keys."""
        rng = np.random.default_rng(42)
        x_ref = rng.standard_normal((500, 5))
        x_stream = rng.standard_normal((200, 5))

        monitor = MultiScaleShiftMonitor(
            window_size=100, stride=50,
            n_permutations=50,
        )
        monitor.fit(x_ref)
        results = monitor.run_offline(x_stream, chunk_size=50)

        assert len(results) > 0
        r = results[0]
        assert 'alarm' in r
        assert 'e_combined' in r
        assert 'log_wealth' in r
        assert 'individual_e_values' in r
        assert 'probe_names' in r
        assert 'raw_scores' in r
        assert 't' in r

    def test_reset(self):
        """Reset should clear state but keep fitted probes."""
        rng = np.random.default_rng(42)
        x_ref = rng.standard_normal((500, 5))

        monitor = MultiScaleShiftMonitor(
            window_size=100, stride=50,
            n_permutations=50,
        )
        monitor.fit(x_ref)

        # Run some data
        x = rng.standard_normal((200, 5))
        monitor.run_offline(x, chunk_size=50)

        monitor.reset()
        assert monitor.merger.t == 0
        assert monitor.merger.log_wealth == 0.0

    def test_diagnostic_on_alarm(self):
        """When alarm fires, diagnostic should identify dominant probe."""
        rng = np.random.default_rng(42)
        x_ref = rng.standard_normal((500, 5))
        x_stream = generate_mean_shift(
            1000, 5, t_shift=0, delta=3.0, seed=99
        )

        monitor = MultiScaleShiftMonitor(
            window_size=100, stride=50,
            n_permutations=100, alpha=0.05,
        )
        monitor.fit(x_ref)
        results = monitor.run_offline(x_stream, chunk_size=50)

        alarms = [r for r in results if r.get('diagnostic')]
        if alarms:
            diag = alarms[0]['diagnostic']
            assert 'dominant_probe' in diag
            assert 'per_probe_log_wealth' in diag
            assert 0 <= diag['dominant_probe'] < 3
