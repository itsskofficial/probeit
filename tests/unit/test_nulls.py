"""Every technique must have a null and an interval, and both must be honest.

The library's claim is that no analysis returns a bare number you cannot
interrogate. These tests hold that claim to account technique by technique:

* the null must be **uniform under H0** (no structure -> nothing significant);
* the null must **fire when there is structure** (or the test is useless);
* the interval must **cover the estimate** and shrink with more data.

A null that never rejects is as broken as one that always rejects, so both
directions are checked for each.
"""

from __future__ import annotations

import numpy as np
import pytest

from probeit.causal.patching import PatchingResult
from probeit.geometry import cka, project, rsa
from probeit.probe import linear
from probeit.stats import jackknife_ci, permutation_test_paired, sign_flip_null


class TestJackknife:
    def test_interval_brackets_the_estimate(self):
        rng = np.random.default_rng(0)
        values = rng.normal(0.5, 0.2, size=60)
        result = jackknife_ci(lambda idx: float(values[idx].mean()), len(values))

        assert result.method == "jackknife"
        assert result.low <= result.estimate <= result.high

    def test_matches_the_analytic_standard_error_for_a_mean(self):
        """For the sample mean the jackknife SE is the textbook SE."""
        rng = np.random.default_rng(1)
        values = rng.normal(0.0, 1.0, size=200)
        result = jackknife_ci(lambda idx: float(values[idx].mean()), len(values))

        analytic = values.std(ddof=1) / np.sqrt(len(values))
        observed = (result.high - result.estimate) / 1.959963985
        assert observed == pytest.approx(analytic, rel=0.02)

    def test_narrows_with_more_data(self):
        rng = np.random.default_rng(2)
        small, large = rng.normal(0, 1, 30), rng.normal(0, 1, 400)
        narrow = jackknife_ci(lambda idx: float(large[idx].mean()), len(large))
        wide = jackknife_ci(lambda idx: float(small[idx].mean()), len(small))
        assert (narrow.high - narrow.low) < (wide.high - wide.low)

    def test_rejects_tiny_samples(self):
        with pytest.raises(ValueError, match="at least 3"):
            jackknife_ci(lambda idx: 0.0, 2)


class TestSignFlipNull:
    def test_uniform_under_the_null(self):
        p_values = []
        for seed in range(200):
            rng = np.random.default_rng(seed)
            p_values.append(
                sign_flip_null(rng.normal(0, 1, 12), n_permutations=500, seed=seed).p_value
            )
        from scipy import stats as sp_stats

        assert sp_stats.kstest(p_values, "uniform").pvalue > 0.01

    def test_detects_a_consistent_effect(self):
        rng = np.random.default_rng(0)
        effects = rng.normal(1.5, 0.3, size=15)
        assert sign_flip_null(effects, n_permutations=2000).p_value < 0.01

    def test_ignores_a_large_but_inconsistent_effect(self):
        """Sign consistency, not magnitude, is what the test is about."""
        effects = np.array([9.0, -9.0, 8.5, -8.5, 9.5, -9.5, 8.0, -8.0])
        assert sign_flip_null(effects, n_permutations=2000).p_value > 0.2

    def test_paired_form_matches_the_difference(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(1, 0.2, 20), rng.normal(0, 0.2, 20)
        direct = sign_flip_null(a - b, n_permutations=1000, seed=5)
        paired = permutation_test_paired(a, b, n_permutations=1000, seed=5)
        assert direct.p_value == pytest.approx(paired.p_value)


class TestCKANull:
    """The null re-pairs examples, so it asks whether the *matching* matters."""

    def test_unmatched_data_is_not_significant(self, separable):
        """`separable` has no cross-class correspondence, so nothing should survive."""
        result = cka(
            separable.activations, separable.dataset, reference=0, n_permutations=400, seed=0
        )
        assert result.has_statistics
        total = sum(int(v.sum()) for v in result.significant.values())
        assert total <= 2, (
            f"{total} layer-comparisons beat the re-pairing null on data with no "
            "matched structure -- the null is too permissive"
        )

    def test_matched_data_is_significant(self):
        """Build genuinely paired classes: the null must then reject."""
        rng = np.random.default_rng(0)
        n_pairs, d, n_layers = 60, 16, 2
        shared = rng.standard_normal((n_pairs, d)) * 3.0

        values = np.empty((2 * n_pairs, n_layers, d))
        labels, groups = np.empty(2 * n_pairs, dtype=int), np.empty(2 * n_pairs, dtype=int)
        for pair in range(n_pairs):
            for label in (0, 1):
                row = 2 * pair + label
                values[row, :, :] = shared[pair] + rng.standard_normal((n_layers, d)) * 0.4
                labels[row], groups[row] = label, pair

        from probeit.activations import Activations
        from probeit.data.dataset import ContrastiveDataset

        dataset = ContrastiveDataset(
            texts=[f"t{i}" for i in range(2 * n_pairs)],
            labels=labels,
            label_names=["a", "b"],
            group_ids=groups,
            lexical_keys=[f"k{i % 8}" for i in range(2 * n_pairs)],
            meta={"name": "paired"},
        )
        activations = Activations(values=values, layers=list(range(n_layers)))

        result = cka(activations, dataset, reference=0, n_permutations=400, seed=0)
        assert result.significant["b"].all(), (
            "genuinely paired examples did not beat the re-pairing null -- the test has no power"
        )

    def test_intervals_are_present_and_bracket_the_value(self, separable):
        result = cka(separable.activations, separable.dataset, n_permutations=0)
        for name in result.comparisons:
            assert np.all(result.ci_low[name] <= result.values[name] + 1e-9)
            assert np.all(result.values[name] <= result.ci_high[name] + 1e-9)

    def test_statistics_can_be_switched_off(self, separable):
        result = cka(separable.activations, separable.dataset, n_permutations=0)
        assert not result.has_statistics
        assert "0 permutations" not in result.summary()

    @pytest.mark.parametrize("method", ["linear", "debiased", "rbf"])
    def test_every_method_supports_the_null(self, separable, method):
        result = cka(separable.activations, separable.dataset, method=method, n_permutations=100)
        assert result.has_statistics
        for name in result.comparisons:
            assert np.all((result.p_values[name] > 0) & (result.p_values[name] <= 1))


class TestSilhouetteNull:
    def test_noise_is_not_significant(self, noise_bundle):
        result = project(noise_bundle.activations, noise_bundle.dataset, n_permutations=300, seed=0)
        assert result.has_statistics
        assert not any(p.significant for p in result.projections), (
            "shuffled-label null did not reject on pure noise"
        )

    def test_separable_data_is_significant(self, separable):
        result = project(separable.activations, separable.dataset, n_permutations=300, seed=0)
        assert any(p.significant for p in result.projections)

    def test_interval_brackets_the_silhouette(self, separable):
        result = project(separable.activations, separable.dataset, n_permutations=0)
        for projection in result.projections:
            if np.isfinite(projection.ci_low):
                assert projection.ci_low <= projection.silhouette <= projection.ci_high

    def test_null_mean_is_near_zero_for_shuffled_labels(self, separable):
        """Shuffling labels should destroy separation whatever the data."""
        result = project(separable.activations, separable.dataset, n_permutations=300, seed=0)
        for projection in result.projections:
            assert abs(projection.null_mean) < 0.05


class TestPatchingNull:
    """Constructed directly, so the statistics are tested without a model."""

    @staticmethod
    def _result(per_pair: np.ndarray) -> PatchingResult:
        from probeit.stats import benjamini_hochberg

        p_values = np.array(
            [
                sign_flip_null(per_pair[:, i], n_permutations=2000, seed=i).p_value
                for i in range(per_pair.shape[1])
            ]
        )
        significant, q_values = benjamini_hochberg(p_values, alpha=0.05)
        return PatchingResult(
            layers=list(range(per_pair.shape[1])),
            effects=per_pair.mean(axis=0),
            effect_stds=per_pair.std(axis=0),
            ci_low=np.zeros(per_pair.shape[1]),
            ci_high=np.zeros(per_pair.shape[1]),
            per_pair=per_pair,
            baseline=0.0,
            scope="whole",
            metric_name="test",
            source_class="a",
            target_class="b",
            n_pairs=per_pair.shape[0],
            dataset_name="synthetic",
            model_name="none",
            p_values=p_values,
            q_values=q_values,
            significant=significant,
            n_permutations=2000,
        )

    def test_no_effect_is_not_significant(self):
        rng = np.random.default_rng(0)
        result = self._result(rng.normal(0, 1, size=(16, 6)))
        assert result.significant_layers == []
        assert "no layer's effect is distinguishable" in result.summary()

    def test_consistent_effect_is_significant(self):
        rng = np.random.default_rng(0)
        per_pair = rng.normal(0, 0.2, size=(16, 6))
        per_pair[:, 3] += 1.5
        result = self._result(per_pair)
        assert 3 in result.significant_layers

    def test_fdr_is_applied_across_layers(self):
        result = self._result(np.random.default_rng(1).normal(0, 1, size=(20, 12)))
        assert result.q_values is not None
        assert np.all(result.q_values >= result.p_values - 1e-12)


class TestEveryTechniqueReportsUncertainty:
    """The contract, stated once: no analysis returns a naked point estimate."""

    def test_probe(self, separable):
        result = linear(separable.activations, separable.dataset, n_boot=100)
        assert all(p.ci_low < p.ci_high for p in result.per_layer)
        assert all(p.selectivity_ci_low is not None for p in result.per_layer)

    def test_cka(self, separable):
        result = cka(separable.activations, separable.dataset, n_permutations=100)
        assert result.has_statistics and result.ci_low

    def test_rsa(self, separable):
        result = rsa(separable.activations, separable.dataset, n_permutations=100)
        assert result.q_values and result.significant

    def test_projection(self, separable):
        result = project(separable.activations, separable.dataset, n_permutations=100)
        assert result.has_statistics
        assert all(np.isfinite(p.q_value) for p in result.projections)
