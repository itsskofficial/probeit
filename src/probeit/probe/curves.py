"""Learning curves and sample-size diagnostics.

Probing datasets are usually small and activation spaces are usually large --
160 sentences against 768 dimensions is a completely ordinary setup, and it is
one where regularisation, not the model, decides much of the answer. A learning
curve is the cheapest way to see whether a number has stabilised or is still
climbing, and whether a layerwise difference is bigger than the noise from
resampling the training set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probeit.activations import Activations
from probeit.data.dataset import ContrastiveDataset
from probeit.probe.linear import linear

__all__ = ["LearningCurve", "learning_curve", "sample_size_report"]


@dataclass
class LearningCurve:
    layer: int
    fractions: np.ndarray
    sizes: np.ndarray
    accuracies: np.ndarray
    accuracy_std: np.ndarray

    def has_plateaued(self, tolerance: float = 0.01) -> bool:
        """Whether the last two points differ by less than ``tolerance``."""
        if len(self.accuracies) < 2:
            return False
        return bool(abs(self.accuracies[-1] - self.accuracies[-2]) < tolerance)

    def table(self):
        import pandas as pd

        return pd.DataFrame(
            {
                "fraction": self.fractions,
                "n_examples": self.sizes,
                "accuracy": self.accuracies,
                "std": self.accuracy_std,
            }
        )

    def __repr__(self) -> str:
        return (
            f"LearningCurve(layer={self.layer}, "
            f"{self.sizes[0]}->{self.sizes[-1]} examples, "
            f"{self.accuracies[0]:.3f}->{self.accuracies[-1]:.3f})"
        )


def learning_curve(
    activations: Activations,
    dataset: ContrastiveDataset,
    layer: int,
    fractions: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
    n_repeats: int = 3,
    seed: int = 42,
    **probe_kwargs,
) -> LearningCurve:
    """Probe accuracy as a function of dataset size, at one layer.

    Subsampling is done by **group**, not by example, so a shrunken dataset is
    still free of the leak the corrected pipeline exists to avoid.
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(dataset.group_ids)

    accuracies, stds, sizes = [], [], []
    for fraction in fractions:
        n_groups = max(2, round(len(unique_groups) * fraction))
        repeat_scores, repeat_sizes = [], []
        for repeat in range(n_repeats):
            chosen = rng.choice(unique_groups, size=n_groups, replace=False)
            index = np.flatnonzero(np.isin(dataset.group_ids, chosen))
            subset = dataset.subset(index)
            if len(np.unique(subset.labels)) < 2:
                continue
            result = linear(
                activations.subset(index),
                subset,
                layers=[layer],
                seed=seed + repeat,
                control_task=False,
                n_boot=1,
                **probe_kwargs,
            )
            repeat_scores.append(result.accuracies[0])
            repeat_sizes.append(len(subset))
        if not repeat_scores:
            continue
        accuracies.append(float(np.mean(repeat_scores)))
        stds.append(float(np.std(repeat_scores)))
        sizes.append(int(np.mean(repeat_sizes)))

    return LearningCurve(
        layer=layer,
        fractions=np.array(fractions[: len(accuracies)]),
        sizes=np.array(sizes),
        accuracies=np.array(accuracies),
        accuracy_std=np.array(stds),
    )


def sample_size_report(dataset: ContrastiveDataset, d_model: int, n_splits: int = 5) -> str:
    """A short, blunt readout on whether this dataset can support a probe."""
    n = len(dataset)
    n_train = int(n * (n_splits - 1) / n_splits)
    per_dim = n_train / max(d_model, 1)
    per_class = n / dataset.n_classes

    lines = [
        f"{n} examples, {dataset.n_classes} classes, {dataset.n_groups} groups, d={d_model}",
        f"  ~{n_train} training examples per fold  ({per_dim:.3f} per feature dimension)",
        f"  ~{per_class:.0f} examples per class",
    ]
    if per_dim < 0.5:
        lines.append(
            "  ! far fewer examples than dimensions. The probe is regularisation-dominated; "
            "small layer-to-layer differences are not interpretable."
        )
    elif per_dim < 2:
        lines.append("  ! low examples-per-dimension. Report CIs and do not rank close layers.")
    if dataset.n_groups < 10:
        lines.append(
            f"  ! only {dataset.n_groups} groups, so group-aware CV has very few "
            "independent units. Fold variance will be large."
        )
    return "\n".join(lines)
