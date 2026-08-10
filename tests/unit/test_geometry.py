"""Analytical invariants for CKA, RSA and projections.

These hold as mathematics, so they need no reference numbers -- which is what
makes them a stronger regression suite than any recorded output.
"""

from __future__ import annotations

import numpy as np
import pytest

from probeit.geometry import (
    cka,
    debiased_cka,
    empirical_rdm,
    hierarchical_rdm,
    label_identity_rdm,
    linear_cka,
    project,
    rbf_cka,
    rsa,
    separation,
)


@pytest.fixture
def pair():
    rng = np.random.default_rng(0)
    return rng.standard_normal((60, 20)), rng.standard_normal((60, 20))


class TestCKAInvariants:
    def test_identity(self, pair):
        x, _ = pair
        assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-10)
        assert rbf_cka(x, x) == pytest.approx(1.0, abs=1e-10)

    def test_symmetry(self, pair):
        x, y = pair
        assert linear_cka(x, y) == pytest.approx(linear_cka(y, x), abs=1e-12)

    def test_orthogonal_invariance(self, pair):
        """The property that makes CKA usable across layers with different bases."""
        x, y = pair
        rng = np.random.default_rng(1)
        q, _ = np.linalg.qr(rng.standard_normal((x.shape[1], x.shape[1])))

        assert linear_cka(x @ q, y) == pytest.approx(linear_cka(x, y), abs=1e-10)
        assert linear_cka(x @ q, y @ q) == pytest.approx(linear_cka(x, y), abs=1e-10)

    def test_isotropic_scaling_invariance(self, pair):
        x, y = pair
        for scale in (0.01, 3.7, 1000.0):
            assert linear_cka(scale * x, y) == pytest.approx(linear_cka(x, y), abs=1e-9)

    def test_translation_invariance(self, pair):
        """CKA centres its inputs, so a constant offset must not matter."""
        x, y = pair
        shift = np.arange(x.shape[1], dtype=float) * 5.0
        assert linear_cka(x + shift, y) == pytest.approx(linear_cka(x, y), abs=1e-9)

    def test_bounded_in_unit_interval(self, pair):
        x, y = pair
        value = linear_cka(x, y)
        assert 0.0 <= value <= 1.0

    def test_debiased_is_near_zero_for_independent_data(self, pair):
        """The plug-in estimator is biased upward at small n; the debiased one is not."""
        x, y = pair
        assert abs(debiased_cka(x, y)) < 0.1
        assert linear_cka(x, y) > debiased_cka(x, y)

    def test_debiased_identity(self, pair):
        x, _ = pair
        assert debiased_cka(x, x) == pytest.approx(1.0, abs=1e-8)

    def test_debiased_needs_enough_examples(self):
        rng = np.random.default_rng(0)
        tiny = rng.standard_normal((3, 5))
        with pytest.raises(ValueError, match="at least 4"):
            debiased_cka(tiny, tiny)

    def test_mismatched_examples_raises(self):
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="same number of examples"):
            linear_cka(rng.standard_normal((10, 5)), rng.standard_normal((12, 5)))


class TestCKAOnDatasets:
    def test_reference_class_excluded_from_comparisons(self, separable):
        result = cka(separable.activations, separable.dataset, reference=0)
        assert result.reference == "class_0"
        assert "class_0" not in result.comparisons
        assert len(result.comparisons) == separable.dataset.n_classes - 1

    def test_named_reference_matches_index(self, separable):
        by_index = cka(separable.activations, separable.dataset, reference=1)
        by_name = cka(separable.activations, separable.dataset, reference="class_1")
        np.testing.assert_allclose(
            by_index.values["class_0"], by_name.values["class_0"], atol=1e-12
        )

    @pytest.mark.parametrize("method", ["linear", "debiased", "rbf"])
    def test_every_method_runs(self, separable, method):
        result = cka(separable.activations, separable.dataset, method=method)
        assert len(result.layers) == separable.activations.n_layers


class TestRSA:
    def test_theory_rdm_is_symmetric_with_zero_diagonal(self, separable):
        rdm = label_identity_rdm(separable.dataset)
        np.testing.assert_allclose(rdm, rdm.T)
        np.testing.assert_allclose(np.diag(rdm), 0.0)

    def test_hierarchical_ordering(self, separable):
        """same class < same superclass < different superclass."""
        rdm = hierarchical_rdm(
            separable.dataset,
            superclasses={"a": ["class_0", "class_1"], "b": ["class_2", "class_3"]},
            within_superclass_distance=0.4,
        )
        labels = separable.dataset.labels
        assert rdm[np.ix_(labels == 0, labels == 0)].max() == 0.0
        assert rdm[np.ix_(labels == 0, labels == 1)].min() == pytest.approx(0.4)
        assert rdm[np.ix_(labels == 0, labels == 2)].min() == pytest.approx(1.0)

    def test_unassigned_label_raises(self, separable):
        with pytest.raises(ValueError, match="not assigned"):
            hierarchical_rdm(separable.dataset, superclasses={"a": ["class_0"]})

    def test_empirical_rdm_shape_and_diagonal(self, separable):
        rdm = empirical_rdm(separable.activations.layer(0))
        assert rdm.shape == (len(separable.dataset), len(separable.dataset))
        np.testing.assert_allclose(np.diag(rdm), 0.0, atol=1e-10)

    def test_structured_data_beats_the_permutation_null(self, separable):
        result = rsa(
            separable.activations,
            separable.dataset,
            rdms=("label_identity",),
            n_permutations=500,
        )
        assert result.correlations["label_identity"][-1] > 0.2
        assert result.significant["label_identity"][-1]

    def test_unstructured_data_is_not_significant(self, noise_bundle):
        result = rsa(
            noise_bundle.activations,
            noise_bundle.dataset,
            rdms=("label_identity",),
            n_permutations=500,
        )
        assert not result.significant["label_identity"].any(), (
            "pure noise produced a significant RSA correlation after FDR correction"
        )

    def test_custom_rdm_may_be_a_callable_or_a_matrix(self, separable):
        matrix = label_identity_rdm(separable.dataset)
        result = rsa(
            separable.activations,
            separable.dataset,
            rdms={"as_matrix": matrix, "as_callable": label_identity_rdm},
            n_permutations=200,
        )
        np.testing.assert_allclose(
            result.correlations["as_matrix"], result.correlations["as_callable"]
        )

    def test_wrong_shaped_rdm_raises(self, separable):
        with pytest.raises(ValueError, match="expected"):
            rsa(separable.activations, separable.dataset, rdms={"bad": np.zeros((3, 3))})

    def test_unknown_builtin_raises(self, separable):
        with pytest.raises(ValueError, match="unknown built-in"):
            rsa(separable.activations, separable.dataset, rdms=("nonexistent",))


class TestProjection:
    def test_silhouette_is_higher_for_separable_than_noise(self, separable, noise_bundle):
        clean = project(separable.activations, separable.dataset)
        messy = project(noise_bundle.activations, noise_bundle.dataset)
        assert clean.silhouettes.max() > messy.silhouettes.max() + 0.1

    def test_silhouette_uses_full_space_not_the_projection(self, separable):
        """Scoring separation in the variance-maximising 2-D view would be circular."""
        result = project(separable.activations, separable.dataset, n_components=2)
        layer = result.by_layer(separable.activations.layers[-1])
        in_projection = separation(layer.coordinates, separable.dataset.labels)
        assert layer.silhouette != pytest.approx(in_projection, abs=1e-9)

    def test_explained_variance_is_reported(self, separable):
        result = project(separable.activations, separable.dataset)
        for projection in result.projections:
            assert 0.0 < projection.total_explained <= 1.0
