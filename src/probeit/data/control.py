"""Control tasks (Hewitt & Liang, 2019).

A control task keeps the inputs and the probe family fixed but replaces the
labels with a random mapping from *lexical type* to label. A probe that has
learned the linguistic property will do far worse on the control than on the
real task; a probe that has memorised surface forms will do just as well on
both. The difference is **selectivity**::

    selectivity = task_accuracy - control_accuracy

High accuracy with low selectivity means the number tells you about the probe,
not about the model.

.. warning::
   A control task only measures anything if each lexical type appears on both
   sides of the train/test split. If types coincide with CV groups, the control
   becomes unlearnable by construction and selectivity is inflated to
   meaninglessness. :func:`feasibility` checks for this and
   :func:`build_control_labels` warns when it is violated.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from probeit.data.dataset import ContrastiveDataset

__all__ = ["ControlFeasibility", "build_control_labels", "control_dataset", "feasibility"]


@dataclass
class ControlFeasibility:
    """Whether a control task can actually be learned on this dataset."""

    n_keys: int
    n_examples: int
    mean_examples_per_key: float
    frac_keys_spanning_multiple_groups: float
    frac_singleton_keys: float
    usable: bool
    reason: str

    def __str__(self) -> str:
        verdict = "usable" if self.usable else f"NOT usable ({self.reason})"
        return (
            f"control task {verdict}: {self.n_keys} keys over {self.n_examples} examples, "
            f"{self.mean_examples_per_key:.1f} examples/key, "
            f"{self.frac_keys_spanning_multiple_groups:.0%} of keys span >1 group, "
            f"{self.frac_singleton_keys:.0%} singleton keys"
        )


def feasibility(dataset: ContrastiveDataset) -> ControlFeasibility:
    """Diagnose whether a control task on ``dataset`` would be meaningful."""
    if dataset.lexical_keys is None:
        return ControlFeasibility(0, len(dataset), 0.0, 0.0, 1.0, False, "no lexical_keys")

    keys = np.asarray(dataset.lexical_keys)
    unique_keys = np.unique(keys)
    counts = np.array([(keys == k).sum() for k in unique_keys])

    spanning = 0
    for key in unique_keys:
        if len(np.unique(dataset.group_ids[keys == key])) > 1:
            spanning += 1
    frac_spanning = spanning / len(unique_keys)
    frac_singleton = float((counts == 1).mean())

    usable, reason = True, ""
    if len(unique_keys) < 2:
        usable, reason = False, "fewer than 2 distinct keys"
    elif len(unique_keys) >= len(dataset):
        usable, reason = False, "every example has a unique key (nothing to memorise)"
    elif frac_spanning < 0.25:
        usable, reason = (
            False,
            "keys are nearly collinear with CV groups, so the control cannot be learned "
            "and selectivity would be spuriously high",
        )

    return ControlFeasibility(
        n_keys=len(unique_keys),
        n_examples=len(dataset),
        mean_examples_per_key=float(counts.mean()),
        frac_keys_spanning_multiple_groups=frac_spanning,
        frac_singleton_keys=frac_singleton,
        usable=usable,
        reason=reason,
    )


def build_control_labels(
    dataset: ContrastiveDataset,
    seed: int = 0,
    match_marginal: bool = True,
    check: bool = True,
) -> np.ndarray:
    """Random but *fixed* label per lexical type.

    Parameters
    ----------
    match_marginal:
        If ``True`` (default) control labels are drawn to reproduce the real
        label distribution, so the majority-class baseline is unchanged and
        selectivity is not contaminated by a shift in chance level. Hewitt &
        Liang sample uniformly; that is available with ``False``, and is the
        right choice when the real labels are already balanced.
    check:
        Run :func:`feasibility` and warn if the control would be degenerate.
    """
    if dataset.lexical_keys is None:
        raise ValueError(
            "dataset has no lexical_keys, so no control task can be built. "
            "Populate ContrastiveDataset.lexical_keys with the surface cue a "
            "shortcut-taking probe would exploit (subject token, head noun, ...)."
        )

    if check:
        report = feasibility(dataset)
        if not report.usable:
            warnings.warn(
                f"control task is degenerate on this dataset -- {report.reason}. "
                f"Selectivity will not be interpretable. Details: {report}",
                UserWarning,
                stacklevel=2,
            )

    rng = np.random.default_rng(seed)
    keys = np.asarray(dataset.lexical_keys)
    unique_keys = np.unique(keys)

    if match_marginal:
        _, counts = np.unique(dataset.labels, return_counts=True)
        probabilities = counts / counts.sum()
        drawn = rng.choice(dataset.n_classes, size=len(unique_keys), p=probabilities)
    else:
        drawn = rng.integers(0, dataset.n_classes, size=len(unique_keys))

    # Guarantee at least two classes are present, or the control is trivially
    # solvable by a constant predictor.
    if len(np.unique(drawn)) < 2 and len(unique_keys) >= 2:
        drawn[0], drawn[1] = 0, 1

    lookup = dict(zip(unique_keys.tolist(), drawn.tolist(), strict=True))
    return np.array([lookup[k] for k in keys], dtype=int)


def control_dataset(
    dataset: ContrastiveDataset,
    seed: int = 0,
    match_marginal: bool = True,
) -> ContrastiveDataset:
    """A copy of ``dataset`` whose labels are the control-task labels."""
    labels = build_control_labels(dataset, seed=seed, match_marginal=match_marginal)
    return ContrastiveDataset(
        texts=list(dataset.texts),
        labels=labels,
        label_names=[f"control_{i}" for i in range(dataset.n_classes)],
        group_ids=dataset.group_ids.copy(),
        lexical_keys=list(dataset.lexical_keys) if dataset.lexical_keys else None,
        template_ids=dataset.template_ids.copy() if dataset.template_ids is not None else None,
        meta={**dataset.meta, "control_task": True, "control_seed": seed},
    )
