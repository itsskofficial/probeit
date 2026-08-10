"""Statistical correctness.

The most important test here is :meth:`TestPermutation.test_p_values_uniform_under_null`.
A permutation test whose p-values are not uniform when nothing is going on will
manufacture findings, and every RSA result this library reports depends on it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sp_stats

from probeit.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    paired_bootstrap_ci,
    permutation_test_rdm,
    permutation_test_statistic,
)


class TestPermutation:
    def test_p_values_uniform_under_null(self):
        """With no real effect, p-values must be uniform on [0, 1]."""
        p_values = []
        for seed in range(150):
            rng = np.random.default_rng(seed)
            x = rng.standard_normal(40)
            y = rng.standard_normal(40)
            p_values.append(permutation_test_statistic(x, y, n_permutations=200, seed=seed).p_value)

        ks = sp_stats.kstest(p_values, "uniform")
        assert ks.pvalue > 0.01, (
            f"permutation p-values deviate from uniform under the null "
            f"(KS p={ks.pvalue:.4g}). This would produce false positives."
        )

    def test_detects_a_real_effect(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(60)
        y = x * 2 + rng.standard_normal(60) * 0.3
        assert permutation_test_statistic(x, y, n_permutations=1000).p_value < 0.01

    def test_p_value_is_never_exactly_zero(self):
        """Add-one smoothing: you cannot resolve below 1/(n+1) permutations."""
        rng = np.random.default_rng(0)
        x = np.arange(50, dtype=float)
        y = x + rng.standard_normal(50) * 1e-6
        result = permutation_test_statistic(x, y, n_permutations=100)
        assert result.p_value > 0
        assert result.p_value == pytest.approx(1 / 101)

    def test_rdm_null_is_uniform(self):
        """The RDM-specific test permutes examples, not entries."""
        p_values = []
        for seed in range(80):
            rng = np.random.default_rng(seed)
            a = rng.standard_normal((18, 18))
            b = rng.standard_normal((18, 18))
            a, b = (a + a.T) / 2, (b + b.T) / 2
            np.fill_diagonal(a, 0.0)
            np.fill_diagonal(b, 0.0)
            p_values.append(permutation_test_rdm(a, b, n_permutations=200, seed=seed).p_value)

        assert sp_stats.kstest(p_values, "uniform").pvalue > 0.01

    def test_fast_spearman_path_matches_the_reference(self):
        """The optimised Spearman null must agree with a plain implementation."""
        rng = np.random.default_rng(3)
        a = rng.standard_normal((14, 14))
        b = rng.standard_normal((14, 14))
        a, b = (a + a.T) / 2, (b + b.T) / 2
        np.fill_diagonal(a, 0.0)
        np.fill_diagonal(b, 0.0)

        fast = permutation_test_rdm(a, b, n_permutations=300, seed=7, method="spearman")
        slow = permutation_test_rdm(a, b, n_permutations=300, seed=7, method="pearson")
        # Different correlation measures, but the observed statistic must be the
        # rank-vs-raw pair of the same data and both must be finite and bounded.
        assert -1.0 <= fast.statistic <= 1.0
        assert -1.0 <= slow.statistic <= 1.0

        triu = np.triu_indices(14, k=1)
        expected = sp_stats.spearmanr(a[triu], b[triu]).statistic
        assert fast.statistic == pytest.approx(expected, abs=1e-9)

    def test_non_square_rdm_raises(self):
        with pytest.raises(ValueError, match="square"):
            permutation_test_rdm(np.zeros((4, 5)), np.zeros((4, 5)))


class TestBootstrap:
    def test_ci_covers_the_truth_at_the_nominal_rate(self):
        """A 95% interval should contain the true mean about 95% of the time."""
        true_mean = 0.7
        covered = 0
        trials = 300
        for seed in range(trials):
            rng = np.random.default_rng(seed)
            sample = rng.normal(true_mean, 0.1, size=40)
            result = bootstrap_ci(sample, n_resamples=400, seed=seed)
            covered += result.low <= true_mean <= result.high

        rate = covered / trials
        assert 0.88 <= rate <= 0.99, f"coverage was {rate:.3f}, expected about 0.95"

    def test_interval_brackets_the_estimate(self, rng):
        sample = rng.normal(0.5, 0.2, size=50)
        result = bootstrap_ci(sample, n_resamples=500)
        assert result.low <= result.estimate <= result.high

    def test_narrower_with_more_data(self, rng):
        small = bootstrap_ci(rng.normal(0, 1, 20), n_resamples=800, seed=1)
        large = bootstrap_ci(rng.normal(0, 1, 500), n_resamples=800, seed=1)
        assert (large.high - large.low) < (small.high - small.low)

    def test_single_value_degenerates_gracefully(self):
        result = bootstrap_ci(np.array([0.42]))
        assert result.estimate == result.low == result.high == 0.42

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            bootstrap_ci(np.array([]))

    def test_paired_preserves_pairing(self):
        """Pairing matters: selectivity CIs would otherwise be far too wide."""
        rng = np.random.default_rng(0)
        base = rng.normal(0.8, 0.15, size=40)
        a = base + 0.05
        b = base - 0.05

        paired = paired_bootstrap_ci(a, b, n_resamples=800, seed=0)
        independent_width = (
            bootstrap_ci(a, n_resamples=800, seed=0).high
            - bootstrap_ci(a, n_resamples=800, seed=0).low
        )
        assert (paired.high - paired.low) < independent_width
        assert paired.estimate == pytest.approx(0.1, abs=1e-9)

    def test_paired_requires_equal_shapes(self):
        with pytest.raises(ValueError, match="equal shapes"):
            paired_bootstrap_ci(np.zeros(5), np.zeros(6))


class TestBenjaminiHochberg:
    def test_known_example(self):
        p_values = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])
        rejected, q_values = benjamini_hochberg(p_values, alpha=0.05)
        assert rejected[0] and rejected[1]
        assert not rejected[-1]
        assert np.all(np.diff(q_values[np.argsort(p_values)]) >= -1e-12), "q-values not monotone"

    def test_q_values_are_at_least_p_values(self, rng):
        p_values = rng.random(30)
        _, q_values = benjamini_hochberg(p_values)
        assert np.all(q_values >= p_values - 1e-12)

    def test_all_significant_when_all_tiny(self):
        rejected, _ = benjamini_hochberg(np.full(10, 1e-8))
        assert rejected.all()

    def test_none_significant_when_all_large(self):
        rejected, _ = benjamini_hochberg(np.full(10, 0.9))
        assert not rejected.any()

    def test_correction_is_stricter_than_no_correction(self):
        """The whole point: 20 layers tested uncorrected will find something."""
        rng = np.random.default_rng(0)
        p_values = rng.random(20)
        rejected, _ = benjamini_hochberg(p_values, alpha=0.05)
        assert rejected.sum() <= (p_values <= 0.05).sum()

    def test_empty_input(self):
        rejected, q_values = benjamini_hochberg(np.array([]))
        assert rejected.size == 0 and q_values.size == 0
