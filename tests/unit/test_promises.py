"""The library's two central claims, as tests.

If either of these breaks, ``probeit`` is not doing the thing it exists to do,
and no amount of passing elsewhere makes up for it. They need no model, no
reference numbers and no network -- only data whose ground truth is known by
construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from probeit.data import synthetic
from probeit.probe import audit, linear


class TestSelectivityCatchesShortcuts:
    """Promise 1: a probe reading a surface cue must show ~zero selectivity."""

    def test_lexical_shortcut_collapses_selectivity(self, lexical_only):
        result = linear(lexical_only.activations, lexical_only.dataset, n_boot=200)

        assert result.peak_accuracy > 0.85, (
            "the shortcut dataset should be easy to fit -- if it is not, the "
            "generator is broken, not the probe"
        )
        assert result.peak_selectivity is not None
        assert result.peak_selectivity < 0.15, (
            f"selectivity is {result.peak_selectivity:.4f} on a dataset where the "
            "label is a pure function of the lexical key. The control task is not "
            "working: a shortcut probe would be reported as a real finding."
        )

    def test_genuine_signal_keeps_high_selectivity(self, separable):
        result = linear(separable.activations, separable.dataset, n_boot=200)

        assert result.peak_accuracy > 0.9
        assert result.peak_selectivity is not None
        assert result.peak_selectivity > 0.4, (
            f"selectivity is only {result.peak_selectivity:.4f} on genuinely separable "
            "data with label-independent keys. The control task is over-firing and "
            "would suppress real findings."
        )

    def test_selectivity_separates_the_two_cases(self, separable, lexical_only):
        genuine = linear(separable.activations, separable.dataset, n_boot=200)
        shortcut = linear(lexical_only.activations, lexical_only.dataset, n_boot=200)

        assert genuine.peak_selectivity > shortcut.peak_selectivity + 0.3, (
            "selectivity must clearly separate a genuine signal from a lexical "
            "shortcut; here it does not"
        )

    def test_accuracy_alone_cannot_separate_them(self, separable, lexical_only):
        """The motivating fact: accuracy looks the same in both cases."""
        genuine = linear(separable.activations, separable.dataset, n_boot=100)
        shortcut = linear(lexical_only.activations, lexical_only.dataset, n_boot=100)

        assert abs(genuine.peak_accuracy - shortcut.peak_accuracy) < 0.15


class TestGroupAwareCVClosesTheLeak:
    """Promise 2: group-aware splitting must remove the near-duplicate leak."""

    def test_legacy_scores_higher_than_corrected_on_leaky_data(self, leaky):
        result = audit(leaky.activations, leaky.dataset, n_boot=200)

        assert result.leak > 0.08, (
            f"leak is only {result.leak:.4f} on data built so that group identity "
            "predicts the label. Group-aware CV is not actually holding groups out."
        )
        assert result.legacy_peak > result.corrected_peak

    def test_corrected_pipeline_finds_no_spurious_signal(self, leaky):
        result = linear(leaky.activations, leaky.dataset, cv="group", n_boot=200)

        assert result.peak_accuracy < result.chance_accuracy + 0.15, (
            "the corrected pipeline should find almost nothing on data whose only "
            "generalisable signal is weak"
        )

    def test_no_group_is_split_across_a_fold(self, leaky):
        from probeit.probe.linear import _make_splits

        dataset = leaky.dataset
        splits = _make_splits("group", dataset.labels, dataset.group_ids, 5, 42)

        for train, test in splits:
            train_groups = set(dataset.group_ids[train].tolist())
            test_groups = set(dataset.group_ids[test].tolist())
            assert not (train_groups & test_groups), (
                "a group appeared on both sides of a split -- this is precisely the "
                "leak group-aware CV exists to prevent"
            )

    def test_random_cv_does_split_groups(self, leaky):
        """The contrast case: the legacy splitter is expected to leak."""
        from probeit.probe.linear import _make_splits

        dataset = leaky.dataset
        splits = _make_splits("random", dataset.labels, dataset.group_ids, 5, 42)

        overlapping = sum(
            bool(set(dataset.group_ids[train].tolist()) & set(dataset.group_ids[test].tolist()))
            for train, test in splits
        )
        assert overlapping == len(splits)


class TestSanityFloorAndCeiling:
    def test_pure_noise_lands_at_chance(self, noise_bundle):
        result = linear(noise_bundle.activations, noise_bundle.dataset, n_boot=200)
        assert result.peak_accuracy < noise_bundle.dataset.chance_accuracy + 0.15

    def test_separable_data_is_nearly_perfect(self, separable):
        result = linear(separable.activations, separable.dataset, n_boot=100)
        assert result.peak_accuracy > 0.95

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_promises_hold_across_seeds(self, seed):
        """Neither promise may depend on a lucky seed."""
        shortcut = synthetic.lexical_only(seed=seed)
        leak = synthetic.leaky(seed=seed)

        shortcut_result = linear(shortcut.activations, shortcut.dataset, n_boot=50)
        leak_result = audit(leak.activations, leak.dataset, n_boot=50)

        assert shortcut_result.peak_selectivity < 0.2, f"seed {seed}"
        assert leak_result.leak > 0.05, f"seed {seed}"


class TestUncontrolledIsVisible:
    """You may skip the control task. You may not hide that you skipped it."""

    def test_missing_lexical_keys_is_reported_not_silent(self, separable):
        from probeit.data.dataset import ContrastiveDataset

        stripped = ContrastiveDataset(
            texts=list(separable.dataset.texts),
            labels=separable.dataset.labels,
            label_names=list(separable.dataset.label_names),
            group_ids=separable.dataset.group_ids,
            lexical_keys=None,
            meta={"name": "stripped"},
        )

        with pytest.warns(UserWarning, match="no lexical_keys"):
            result = linear(separable.activations, stripped, n_boot=50)

        assert result.control_available is False
        assert result.selectivities is None
        assert "UNCONTROLLED" in result.summary()

    def test_disabled_control_serialises_as_null(self, separable):
        from probeit.report.schema import serialize

        result = linear(separable.activations, separable.dataset, control_task=False, n_boot=50)
        payload = serialize(result)

        assert payload["control_available"] is False
        assert payload["selectivity"] is None

    def test_underdetermined_probe_warns(self):
        """More dimensions than examples is the normal probing regime; say so."""
        bundle = synthetic.separable(n=40, d=200, n_classes=2, n_layers=1)
        with pytest.warns(UserWarning, match="per dimension"):
            result = linear(bundle.activations, bundle.dataset, n_boot=20)
        assert result.diagnostics["underdetermined"] is True


def test_control_labels_are_constant_per_lexical_type(lexical_only):
    """The defining property of a control task."""
    from probeit.data.control import build_control_labels

    labels = build_control_labels(lexical_only.dataset, seed=0)
    keys = np.asarray(lexical_only.dataset.lexical_keys)

    for key in np.unique(keys):
        assigned = np.unique(labels[keys == key])
        assert len(assigned) == 1, f"key {key!r} received more than one control label"
