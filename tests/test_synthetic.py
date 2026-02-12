"""Tests for synthetic data generators."""

import numpy as np
import pytest

from mssd.data.synthetic import (
    generate_reference, generate_mean_shift, generate_variance_shift,
    generate_tail_shift, generate_correlation_shift,
    generate_gradual_shift, generate_mixed_shift,
)


class TestGenerateReference:
    def test_shape(self):
        x = generate_reference(500, 10)
        assert x.shape == (500, 10)

    def test_reproducibility(self):
        x1 = generate_reference(100, 5, seed=42)
        x2 = generate_reference(100, 5, seed=42)
        np.testing.assert_array_equal(x1, x2)

    def test_zero_mean(self):
        x = generate_reference(10000, 5, seed=42)
        assert np.abs(x.mean(axis=0)).max() < 0.1

    def test_correlation(self):
        x = generate_reference(10000, 5, correlation=0.5, seed=42)
        corr = np.corrcoef(x, rowvar=False)
        off_diag = corr[np.triu_indices(5, k=1)]
        assert np.abs(off_diag.mean() - 0.5) < 0.05


class TestMeanShift:
    def test_shape(self):
        x = generate_mean_shift(1000, 10, t_shift=500)
        assert x.shape == (1000, 10)

    def test_shift_occurs(self):
        x = generate_mean_shift(2000, 5, t_shift=1000, delta=2.0)
        pre_mean = x[:1000].mean(axis=0)
        post_mean = x[1000:].mean(axis=0)
        # All features should shift by ~2.0
        assert np.all(post_mean - pre_mean > 1.5)

    def test_affected_features(self):
        x = generate_mean_shift(2000, 5, t_shift=1000, delta=2.0,
                                affected_features=[0, 1])
        pre_mean = x[:1000].mean(axis=0)
        post_mean = x[1000:].mean(axis=0)
        # Features 0, 1 should shift
        assert post_mean[0] - pre_mean[0] > 1.5
        assert post_mean[1] - pre_mean[1] > 1.5
        # Features 2, 3, 4 should not
        assert abs(post_mean[2] - pre_mean[2]) < 0.3


class TestTailShift:
    def test_shape(self):
        x = generate_tail_shift(1000, 10, t_shift=500)
        assert x.shape == (1000, 10)

    def test_mean_barely_changes(self):
        """Tail shift should not noticeably change the mean."""
        x = generate_tail_shift(10000, 5, t_shift=5000,
                                contamination_frac=0.05,
                                tail_multiplier=5.0)
        pre_mean = x[:5000].mean(axis=0)
        post_mean = x[5000:].mean(axis=0)
        # Mean should not change much
        assert np.abs(post_mean - pre_mean).max() < 0.5

    def test_tails_change(self):
        """Extreme quantiles should change after tail shift."""
        x = generate_tail_shift(10000, 5, t_shift=5000,
                                contamination_frac=0.1,
                                tail_multiplier=5.0)
        pre_q99 = np.quantile(x[:5000], 0.99, axis=0)
        post_q99 = np.quantile(x[5000:], 0.99, axis=0)
        # 99th quantile should increase
        assert np.any(post_q99 > pre_q99 * 1.5)


class TestCorrelationShift:
    def test_shape(self):
        x = generate_correlation_shift(1000, 10, t_shift=500)
        assert x.shape == (1000, 10)

    def test_correlation_changes(self):
        x = generate_correlation_shift(10000, 5, t_shift=5000,
                                       new_correlation=0.8,
                                       correlation=0.0)
        pre_corr = np.corrcoef(x[:5000], rowvar=False)
        post_corr = np.corrcoef(x[5000:], rowvar=False)
        pre_off = pre_corr[np.triu_indices(5, k=1)]
        post_off = post_corr[np.triu_indices(5, k=1)]
        assert post_off.mean() > pre_off.mean() + 0.3


class TestVarianceShift:
    def test_shape(self):
        x = generate_variance_shift(1000, 10, t_shift=500)
        assert x.shape == (1000, 10)

    def test_variance_increases(self):
        x = generate_variance_shift(10000, 5, t_shift=5000,
                                    scale_factor=4.0)
        pre_var = x[:5000].var(axis=0)
        post_var = x[5000:].var(axis=0)
        assert np.all(post_var > pre_var * 1.5)


class TestGradualShift:
    def test_shape(self):
        x = generate_gradual_shift(1000, 5, t_shift=500,
                                   shift_type='mean', max_intensity=1.0)
        assert x.shape == (1000, 5)

    def test_gradual_increase(self):
        x = generate_gradual_shift(2000, 5, t_shift=500,
                                   shift_type='mean', max_intensity=3.0,
                                   ramp_duration=1000)
        # Mean should increase gradually
        early_post = x[500:700].mean(axis=0)
        late_post = x[1400:1600].mean(axis=0)
        assert np.all(late_post > early_post)


class TestMixedShift:
    def test_shape(self):
        x = generate_mixed_shift(1000, 10, t_shift=500)
        assert x.shape == (1000, 10)
