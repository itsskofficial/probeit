"""Dataset container, control-task feasibility and the registry."""

from __future__ import annotations

import numpy as np
import pytest

from probeit.data import ContrastiveDataset, registry, synthetic
from probeit.data.control import build_control_labels, control_dataset, feasibility


class TestContrastiveDataset:
    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="labels must have shape"):
            ContrastiveDataset(
                texts=["a", "b"],
                labels=np.array([0]),
                label_names=["x", "y"],
                group_ids=np.array([0, 1]),
            )

    def test_rejects_labels_outside_declared_classes(self):
        with pytest.raises(ValueError, match="outside range"):
            ContrastiveDataset(
                texts=["a", "b"],
                labels=np.array([0, 5]),
                label_names=["x", "y"],
                group_ids=np.array([0, 1]),
            )

    def test_rejects_mismatched_lexical_keys(self):
        with pytest.raises(ValueError, match="lexical_keys must have length"):
            ContrastiveDataset(
                texts=["a", "b"],
                labels=np.array([0, 1]),
                label_names=["x", "y"],
                group_ids=np.array([0, 1]),
                lexical_keys=["only-one"],
            )

    def test_chance_is_the_majority_class_not_one_over_k(self):
        """A 90/10 split has a 0.90 baseline, not 0.50."""
        dataset = ContrastiveDataset(
            texts=[f"t{i}" for i in range(10)],
            labels=np.array([0] * 9 + [1]),
            label_names=["a", "b"],
            group_ids=np.arange(10),
        )
        assert dataset.chance_accuracy == pytest.approx(0.9)

    def test_content_hash_is_stable_and_sensitive(self):
        first = synthetic.contrast(seed=42).dataset
        second = synthetic.contrast(seed=42).dataset
        third = synthetic.contrast(seed=43).dataset
        assert first.content_hash() == second.content_hash()
        assert first.content_hash() != third.content_hash()

    def test_subset_preserves_structure(self, separable):
        index = np.arange(0, len(separable.dataset), 3)
        subset = separable.dataset.subset(index)
        assert len(subset) == len(index)
        assert subset.lexical_keys is not None
        np.testing.assert_array_equal(subset.labels, separable.dataset.labels[index])

    def test_supports_control_task_flag(self, separable):
        assert separable.dataset.supports_control_task
        stripped = ContrastiveDataset(
            texts=list(separable.dataset.texts),
            labels=separable.dataset.labels,
            label_names=list(separable.dataset.label_names),
            group_ids=separable.dataset.group_ids,
        )
        assert not stripped.supports_control_task


class TestControlFeasibility:
    def test_flags_keys_collinear_with_groups(self):
        """If every key sits in one group, the control cannot be learned."""
        n = 40
        dataset = ContrastiveDataset(
            texts=[f"t{i}" for i in range(n)],
            labels=np.tile([0, 1], n // 2),
            label_names=["a", "b"],
            group_ids=np.arange(n) // 2,
            lexical_keys=[f"key_{i // 2}" for i in range(n)],
        )
        report = feasibility(dataset)
        assert not report.usable
        assert "collinear" in report.reason

    def test_accepts_well_spread_keys(self, lexical_only):
        assert feasibility(lexical_only.dataset).usable

    def test_warns_when_degenerate(self):
        n = 20
        dataset = ContrastiveDataset(
            texts=[f"t{i}" for i in range(n)],
            labels=np.tile([0, 1], n // 2),
            label_names=["a", "b"],
            group_ids=np.arange(n),
            lexical_keys=[f"unique_{i}" for i in range(n)],
        )
        with pytest.warns(UserWarning, match="degenerate"):
            build_control_labels(dataset, seed=0)

    def test_missing_keys_raises_a_useful_error(self, separable):
        stripped = ContrastiveDataset(
            texts=list(separable.dataset.texts),
            labels=separable.dataset.labels,
            label_names=list(separable.dataset.label_names),
            group_ids=separable.dataset.group_ids,
        )
        with pytest.raises(ValueError, match="lexical_keys"):
            build_control_labels(stripped)


class TestControlLabels:
    def test_deterministic_for_a_seed(self, lexical_only):
        first = build_control_labels(lexical_only.dataset, seed=7)
        second = build_control_labels(lexical_only.dataset, seed=7)
        np.testing.assert_array_equal(first, second)

    def test_seed_changes_the_assignment(self, lexical_only):
        first = build_control_labels(lexical_only.dataset, seed=1)
        second = build_control_labels(lexical_only.dataset, seed=2)
        assert not np.array_equal(first, second)

    def test_matching_the_marginal_preserves_chance_level(self, separable):
        control = control_dataset(separable.dataset, seed=0, match_marginal=True)
        assert control.chance_accuracy == pytest.approx(separable.dataset.chance_accuracy, abs=0.12)

    def test_at_least_two_classes_appear(self, lexical_only):
        labels = build_control_labels(lexical_only.dataset, seed=3)
        assert len(np.unique(labels)) >= 2


class TestRegistry:
    def test_bundled_datasets_are_present(self):
        names = {entry.name for entry in registry.list_datasets()}
        assert {"agreement-minimal-pairs", "refusal-benign", "truthfulness-ccs"} <= names

    @pytest.mark.parametrize(
        "name", ["agreement-minimal-pairs", "refusal-benign", "truthfulness-ccs"]
    )
    def test_every_bundled_dataset_can_be_probed_honestly(self, name):
        """Groups and lexical keys are not optional metadata; they are the contract."""
        dataset = registry.load(name)
        assert len(dataset) > 0
        assert dataset.n_groups > 1
        assert dataset.supports_control_task, f"{name} cannot support a control task"
        assert feasibility(dataset).usable, f"{name} has a degenerate control task"
        assert dataset.meta.get("licence")

    @pytest.mark.parametrize(
        "name", ["agreement-minimal-pairs", "refusal-benign", "truthfulness-ccs"]
    )
    def test_classes_are_balanced_enough_to_probe(self, name):
        dataset = registry.load(name)
        counts = np.bincount(dataset.labels)
        assert counts.min() / counts.max() > 0.5

    def test_unknown_dataset_lists_alternatives(self):
        with pytest.raises(KeyError, match="Registered"):
            registry.load("does-not-exist")

    def test_duplicate_registration_is_refused(self):
        with pytest.raises(ValueError, match="already registered"):

            @registry.register("agreement-minimal-pairs")
            def _duplicate():  # pragma: no cover
                ...

    def test_minimal_pairs_share_a_group(self):
        dataset = registry.load("agreement-minimal-pairs")
        for group in np.unique(dataset.group_ids)[:20]:
            rows = np.flatnonzero(dataset.group_ids == group)
            assert len(np.unique(dataset.labels[rows])) == 2, (
                "a minimal pair must contain one grammatical and one ungrammatical member"
            )


class TestSyntheticGenerators:
    @pytest.mark.parametrize(
        "generator",
        [
            synthetic.separable,
            synthetic.noise,
            synthetic.lexical_only,
            synthetic.leaky,
            synthetic.contrast,
        ],
    )
    def test_shapes_line_up(self, generator):
        bundle = generator()
        assert len(bundle.dataset) == bundle.activations.n_examples
        assert bundle.activations.values.ndim == 3

    def test_reproducible_for_a_seed(self):
        first = synthetic.separable(seed=5)
        second = synthetic.separable(seed=5)
        np.testing.assert_allclose(first.activations.values, second.activations.values)

    def test_lexical_only_keys_are_not_the_groups(self, lexical_only):
        """Otherwise the control task is unlearnable and selectivity is fake."""
        keys = np.asarray(lexical_only.dataset.lexical_keys)
        spanning = sum(
            len(np.unique(lexical_only.dataset.group_ids[keys == key])) > 1
            for key in np.unique(keys)
        )
        assert spanning / len(np.unique(keys)) > 0.9

    def test_leaky_groups_have_one_label(self, leaky):
        for group in np.unique(leaky.dataset.group_ids)[:20]:
            rows = leaky.dataset.group_ids == group
            assert len(np.unique(leaky.dataset.labels[rows])) == 1
