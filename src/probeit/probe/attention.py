"""Learned attention-pooled probes.

Mean pooling throws away *where* the information is. An attention probe learns
a scalar score per token, softmaxes it into weights, and classifies the weighted
sum -- so afterwards you can look at which tokens the probe actually used.

That last part is usually the interesting result, and usually the deflating
one: when a probe's weight piles onto the subject noun, the "representation" it
found is largely the subject noun.

Two methodological fixes over how these are normally reported:

* **A real test split.** Reporting the maximum validation accuracy across
  epochs is selecting on the number you then report; with 40 epochs and a small
  validation set that is worth several points on its own. Here early stopping
  uses validation, and the number reported is from a held-out test split the
  probe never influenced.
* **Group-aware splitting.** Same reason as everywhere else in this library --
  minimal pairs must not straddle a boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from probeit.activations import Activations
from probeit.data.control import build_control_labels
from probeit.data.dataset import ContrastiveDataset

__all__ = ["AttentionProbeResult", "attention"]


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("attention probes need torch: pip install 'probeit[torch]'") from exc
    return torch


@dataclass
class AttentionProbeResult:
    layers: list[int]
    test_accuracies: np.ndarray
    val_accuracies: np.ndarray
    control_test_accuracies: np.ndarray | None
    selectivities: np.ndarray | None
    epochs_run: list[int]
    token_weights: dict[int, np.ndarray]
    dataset_name: str
    config: dict[str, Any] = field(default_factory=dict)

    n_repeats: int = 1
    ci_low: np.ndarray | None = None
    ci_high: np.ndarray | None = None
    selectivity_ci_low: np.ndarray | None = None
    selectivity_ci_high: np.ndarray | None = None
    per_repeat: np.ndarray | None = None

    @property
    def has_intervals(self) -> bool:
        return self.ci_low is not None

    @property
    def best_layer(self) -> int:
        return self.layers[int(np.argmax(self.test_accuracies))]

    @property
    def peak_accuracy(self) -> float:
        return float(self.test_accuracies.max())

    @property
    def peak_selectivity(self) -> float | None:
        return None if self.selectivities is None else float(self.selectivities.max())

    def table(self):
        import pandas as pd

        frame = pd.DataFrame(
            {
                "layer": self.layers,
                "test_accuracy": self.test_accuracies,
                "val_accuracy": self.val_accuracies,
                "epochs": self.epochs_run,
            }
        )
        if self.has_intervals:
            frame["ci_low"] = self.ci_low
            frame["ci_high"] = self.ci_high
        if self.selectivities is not None:
            frame["control"] = self.control_test_accuracies
            frame["selectivity"] = self.selectivities
            if self.selectivity_ci_low is not None:
                frame["sel_ci_low"] = self.selectivity_ci_low
                frame["sel_ci_high"] = self.selectivity_ci_high
        return frame

    def top_tokens(self, layer: int, example: int, tokens: list[str], k: int = 5):
        """The ``k`` tokens this probe leaned on hardest for one example."""
        weights = self.token_weights[layer][example][: len(tokens)]
        order = np.argsort(weights)[::-1][:k]
        return [(tokens[i], float(weights[i])) for i in order]

    def summary(self) -> str:
        lines = [
            f"attention probe  {self.dataset_name}",
            f"  peak test accuracy {self.peak_accuracy:.4f} at layer {self.best_layer}",
        ]
        if self.ci_low is not None and self.ci_high is not None:
            best = int(np.argmax(self.test_accuracies))
            lines.append(
                f"  95% interval       [{self.ci_low[best]:.4f}, {self.ci_high[best]:.4f}] "
                f"over {self.n_repeats} independent group splits"
            )
        if self.selectivities is not None:
            lines.append(f"  peak selectivity   {self.peak_selectivity:.4f}")
        else:
            lines.append("  selectivity        UNCONTROLLED")
        lines.append("  note: reported on a held-out test split, not the best validation epoch")
        if self.n_repeats == 1:
            lines.append(
                "  ! a single split. Attention-probe accuracy moves several points between "
                "splits at this sample size; pass n_repeats>1 for an interval."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"AttentionProbeResult(peak_test={self.peak_accuracy:.4f} "
            f"@L{self.best_layer}, {len(self.layers)} layers)"
        )


def _build_module(d_model: int, n_classes: int):
    torch = _torch()
    from torch import nn

    class AttentionProbeModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scorer = nn.Linear(d_model, 1, bias=False)
            self.classifier = nn.Linear(d_model, n_classes)

        def forward(self, tokens, mask):
            scores = self.scorer(tokens).squeeze(-1)  # (b, T)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1)  # (b, T)
            pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)  # (b, d)
            return self.classifier(pooled), weights

    return AttentionProbeModule()


def _three_way_split(dataset: ContrastiveDataset, seed: int):
    """Group-aware 60/20/20 train/val/test."""
    groups = dataset.group_ids
    indices = np.arange(len(dataset))

    outer = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    train_index, holdout_index = next(outer.split(indices, dataset.labels, groups))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_relative, test_relative = next(
        inner.split(holdout_index, dataset.labels[holdout_index], groups[holdout_index])
    )
    return train_index, holdout_index[val_relative], holdout_index[test_relative]


def _train_one(
    values: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    splits: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_classes: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
):
    torch = _torch()
    from torch import nn

    torch.manual_seed(seed)
    train_index, val_index, test_index = splits

    tokens = torch.tensor(values, dtype=torch.float32)
    masks = torch.tensor(mask, dtype=torch.bool)
    targets = torch.tensor(labels, dtype=torch.long)

    module = _build_module(tokens.shape[-1], n_classes)
    optimiser = torch.optim.Adam(module.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_val, best_state, best_epoch, stale = -1.0, None, 0, 0

    for epoch in range(epochs):
        module.train()
        optimiser.zero_grad()
        logits, _ = module(tokens[train_index], masks[train_index])
        loss = criterion(logits, targets[train_index])
        loss.backward()
        optimiser.step()

        module.eval()
        with torch.no_grad():
            val_logits, _ = module(tokens[val_index], masks[val_index])
            val_accuracy = float(
                (val_logits.argmax(dim=-1) == targets[val_index]).float().mean().item()
            )

        if val_accuracy > best_val:
            best_val, best_epoch, stale = val_accuracy, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        module.load_state_dict(best_state)

    module.eval()
    with torch.no_grad():
        test_logits, _ = module(tokens[test_index], masks[test_index])
        test_accuracy = float(
            (test_logits.argmax(dim=-1) == targets[test_index]).float().mean().item()
        )
        _, all_weights = module(tokens, masks)

    return test_accuracy, best_val, best_epoch, all_weights.cpu().numpy()


def attention(
    activations: Activations,
    dataset: ContrastiveDataset,
    *,
    layers: list[int] | None = None,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 25,
    seed: int = 42,
    control_task: bool = True,
    control_seed: int = 0,
    n_repeats: int = 5,
    level: float = 0.95,
) -> AttentionProbeResult:
    """Train a learned attention-pooled probe at each layer.

    Requires **token-level** activations::

        acts = pb.extract(model, ds, layers="all", token_level=True)
        result = pb.probe.attention(acts, ds)

    Parameters
    ----------
    n_repeats:
        Independent group-aware splits. A single 60/20/20 split of a few
        hundred examples gives a test set of forty-odd, and accuracy moves
        several points depending which groups land in it -- so one split
        produces a number with no error bar and a misleading amount of
        precision. Repeats give a percentile interval over splits. Costs
        ``n_repeats`` trainings per layer, doubled when a control task runs.
    """
    if not activations.is_token_level:
        raise ValueError(
            "attention probes need token-level activations; call extract(..., token_level=True)"
        )
    assert activations.mask is not None
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")

    target_layers = layers if layers is not None else list(activations.layers)

    control_labels = None
    if control_task and dataset.supports_control_task:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            control_labels = build_control_labels(dataset, seed=control_seed)

    n_layers = len(target_layers)
    test_matrix = np.empty((n_layers, n_repeats))
    control_matrix = np.empty((n_layers, n_repeats)) if control_labels is not None else None
    val_scores, epoch_counts = [], []
    weights: dict[int, np.ndarray] = {}

    for layer_index, layer in enumerate(target_layers):
        values = activations.layer(layer)  # (n, T, d)
        repeat_val, repeat_epochs = [], []

        for repeat in range(n_repeats):
            splits = _three_way_split(dataset, seed + repeat)
            test_accuracy, val_accuracy, epochs_run, token_weights = _train_one(
                values,
                activations.mask,
                dataset.labels,
                splits,
                dataset.n_classes,
                epochs,
                lr,
                weight_decay,
                patience,
                seed + repeat,
            )
            test_matrix[layer_index, repeat] = test_accuracy
            repeat_val.append(val_accuracy)
            repeat_epochs.append(epochs_run)
            if repeat == 0:
                weights[layer] = token_weights

            if control_matrix is not None and control_labels is not None:
                control_accuracy, _, _, _ = _train_one(
                    values,
                    activations.mask,
                    control_labels,
                    splits,
                    dataset.n_classes,
                    epochs,
                    lr,
                    weight_decay,
                    patience,
                    seed + repeat,
                )
                control_matrix[layer_index, repeat] = control_accuracy

        val_scores.append(float(np.mean(repeat_val)))
        epoch_counts.append(int(np.mean(repeat_epochs)))

    test_array = test_matrix.mean(axis=1)
    control_array = control_matrix.mean(axis=1) if control_matrix is not None else None

    ci_low = ci_high = selectivity_low = selectivity_high = None
    if n_repeats > 1:
        tail = (1.0 - level) / 2.0
        ci_low = np.quantile(test_matrix, tail, axis=1)
        ci_high = np.quantile(test_matrix, 1.0 - tail, axis=1)
        if control_matrix is not None:
            # Paired: task and control share each split, so difference first.
            differences = test_matrix - control_matrix
            selectivity_low = np.quantile(differences, tail, axis=1)
            selectivity_high = np.quantile(differences, 1.0 - tail, axis=1)

    return AttentionProbeResult(
        layers=list(target_layers),
        test_accuracies=test_array,
        val_accuracies=np.array(val_scores),
        control_test_accuracies=control_array,
        selectivities=None if control_array is None else test_array - control_array,
        epochs_run=epoch_counts,
        token_weights=weights,
        dataset_name=str(dataset.meta.get("name", "<unnamed>")),
        n_repeats=n_repeats,
        ci_low=ci_low,
        ci_high=ci_high,
        selectivity_ci_low=selectivity_low,
        selectivity_ci_high=selectivity_high,
        per_repeat=test_matrix,
        config={
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "seed": seed,
            "n_repeats": n_repeats,
            "level": level,
            "split": "group-aware 60/20/20",
            "reported": "mean held-out test accuracy over independent splits",
        },
    )
