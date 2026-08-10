"""Layerwise linear probes, with the two standard leaks closed by default.

Most published probing numbers come from a loop that looks like this::

    X = StandardScaler().fit_transform(X)          # <-- leak 1
    scores = cross_val_score(LogisticRegression(), X, y, cv=5)   # <-- leak 2

Leak 1 fits the scaler on all of the data, so every fold's test set has
contributed its mean and variance to the training features. The effect is small
once ``n`` is large, but it is never zero and it is never necessary.

Leak 2 is the serious one. Probing datasets are built from minimal pairs,
contrast pairs and matched templates -- near-duplicate sentences. A random
split puts one member of a pair in training and the other in test, so the probe
is scored on sentences it has effectively already seen. On a dataset with
strong group structure this can be the difference between 0.95 and 0.60.

``probeit`` closes both by default (``pipeline="corrected"``) and keeps the old
behaviour available, clearly labelled, as ``pipeline="legacy"`` -- because the
gap between them is itself worth measuring.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from probeit.activations import Activations
from probeit.data.control import build_control_labels, feasibility
from probeit.data.dataset import ContrastiveDataset
from probeit.stats.tests import bootstrap_ci, paired_bootstrap_ci

__all__ = ["LayerProbe", "ProbeConfig", "ProbeResult", "linear"]

PIPELINES: dict[str, dict[str, str]] = {
    # What most probing code actually does.
    "legacy": {"cv": "random", "standardize": "global"},
    # What it should do.
    "corrected": {"cv": "group", "standardize": "in_fold"},
}


@dataclass
class ProbeConfig:
    pipeline: str = "corrected"
    cv: str = "group"
    standardize: str = "in_fold"
    n_splits: int = 5
    seed: int = 42
    C: float = 0.1
    max_iter: int = 1000
    control_task: bool = True
    control_seed: int = 0
    control_match_marginal: bool = True
    n_boot: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class LayerProbe:
    """Result at one layer."""

    layer: int
    accuracy: float
    fold_accuracies: np.ndarray
    ci_low: float
    ci_high: float
    balanced_accuracy: float
    confusion: np.ndarray
    control_accuracy: float | None = None
    control_fold_accuracies: np.ndarray | None = None
    selectivity: float | None = None
    selectivity_ci_low: float | None = None
    selectivity_ci_high: float | None = None

    @property
    def has_control(self) -> bool:
        return self.selectivity is not None


@dataclass
class ProbeResult:
    """Layerwise probe results plus everything needed to judge them."""

    layers: list[int]
    per_layer: list[LayerProbe]
    config: ProbeConfig
    dataset_name: str
    n_examples: int
    n_classes: int
    n_groups: int
    chance_accuracy: float
    d_model: int
    control_available: bool
    control_warning: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    # -- vectors ------------------------------------------------------------

    @property
    def accuracies(self) -> np.ndarray:
        return np.array([p.accuracy for p in self.per_layer])

    @property
    def control_accuracies(self) -> np.ndarray | None:
        if not self.control_available:
            return None
        return np.array([p.control_accuracy for p in self.per_layer], dtype=float)

    @property
    def selectivities(self) -> np.ndarray | None:
        if not self.control_available:
            return None
        return np.array([p.selectivity for p in self.per_layer], dtype=float)

    # -- summaries ----------------------------------------------------------

    @property
    def best_layer(self) -> int:
        return self.layers[int(np.argmax(self.accuracies))]

    @property
    def peak_accuracy(self) -> float:
        return float(self.accuracies.max())

    @property
    def best_selectivity_layer(self) -> int | None:
        selectivity = self.selectivities
        if selectivity is None:
            return None
        return self.layers[int(np.argmax(selectivity))]

    @property
    def peak_selectivity(self) -> float | None:
        selectivity = self.selectivities
        return None if selectivity is None else float(selectivity.max())

    def table(self):
        """A ``pandas.DataFrame``, one row per layer."""
        import pandas as pd

        rows = []
        for probe in self.per_layer:
            row = {
                "layer": probe.layer,
                "accuracy": probe.accuracy,
                "ci_low": probe.ci_low,
                "ci_high": probe.ci_high,
                "balanced_acc": probe.balanced_accuracy,
            }
            if probe.has_control:
                row |= {
                    "control": probe.control_accuracy,
                    "selectivity": probe.selectivity,
                    "sel_ci_low": probe.selectivity_ci_low,
                    "sel_ci_high": probe.selectivity_ci_high,
                }
            else:
                row |= {"control": None, "selectivity": None}
            rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> str:
        lines = [
            f"probe[{self.config.pipeline}]  {self.dataset_name}",
            f"  cv={self.config.cv}  standardize={self.config.standardize}  "
            f"n_splits={self.config.n_splits}  seed={self.config.seed}",
            f"  n={self.n_examples}  classes={self.n_classes}  groups={self.n_groups}  "
            f"d={self.d_model}  chance={self.chance_accuracy:.4f}",
            f"  peak accuracy  {self.peak_accuracy:.4f} at layer {self.best_layer}",
        ]
        if self.control_available:
            lines.append(
                f"  peak selectivity {self.peak_selectivity:.4f} "
                f"at layer {self.best_selectivity_layer}"
            )
        else:
            lines.append("  selectivity    UNCONTROLLED -- no control task was run")
        if self.control_warning:
            lines.append(f"  ! {self.control_warning}")
        if self.diagnostics.get("underdetermined"):
            lines.append(
                f"  ! only {self.diagnostics['examples_per_dim']:.2f} training examples per "
                "feature dimension; the probe is in a high-variance regime"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        selectivity = (
            f", peak_sel={self.peak_selectivity:.4f}"
            if self.control_available
            else ", UNCONTROLLED"
        )
        return (
            f"ProbeResult({self.config.pipeline}, peak_acc={self.peak_accuracy:.4f} "
            f"@L{self.best_layer}{selectivity})"
        )


def linear(
    activations: Activations,
    dataset: ContrastiveDataset,
    *,
    pipeline: str = "corrected",
    cv: str | None = None,
    standardize: str | None = None,
    n_splits: int = 5,
    seed: int = 42,
    C: float = 0.1,
    max_iter: int = 1000,
    control_task: bool = True,
    control_seed: int = 0,
    control_match_marginal: bool = True,
    n_boot: int = 1000,
    layers: list[int] | None = None,
) -> ProbeResult:
    """Fit a layerwise multinomial logistic probe.

    Parameters
    ----------
    pipeline:
        ``"corrected"`` (default) uses group-aware splits and in-fold
        standardisation. ``"legacy"`` reproduces the common leaky recipe:
        random splits and pre-CV global standardisation. Explicit ``cv`` or
        ``standardize`` arguments override the preset.
    control_task:
        Run a Hewitt & Liang control alongside the real task and report
        selectivity. Requires ``dataset.lexical_keys``. Turning this off is
        allowed but is recorded in the result and rendered as ``UNCONTROLLED``.
    n_boot:
        Bootstrap resamples over folds for the accuracy and selectivity CIs.

    Notes
    -----
    The control probe is evaluated on **the same folds** as the real task, so
    the two accuracy vectors are paired and selectivity gets a paired bootstrap
    interval. Splits are generated from the real labels; the control labels
    ride along.
    """
    if pipeline not in PIPELINES and (cv is None or standardize is None):
        raise ValueError(
            f"unknown pipeline {pipeline!r}; expected one of {sorted(PIPELINES)}, "
            "or pass cv= and standardize= explicitly"
        )
    preset = PIPELINES.get(pipeline, {})
    cv = cv or preset["cv"]
    standardize = standardize or preset["standardize"]

    if activations.is_token_level:
        raise ValueError("linear() needs pooled activations; call Activations.pool('mean') first")
    if len(dataset) != activations.n_examples:
        raise ValueError(
            f"dataset has {len(dataset)} examples but activations have {activations.n_examples}"
        )

    target_layers = layers if layers is not None else list(activations.layers)
    labels = dataset.labels
    groups = dataset.group_ids

    # -- control task -------------------------------------------------------
    control_labels: np.ndarray | None = None
    control_warning: str | None = None
    if control_task:
        if not dataset.supports_control_task:
            control_warning = (
                "dataset has no lexical_keys, so no control task could be run; "
                "selectivity is unavailable and the accuracy below is uncontrolled"
            )
            warnings.warn(control_warning, UserWarning, stacklevel=2)
        else:
            report = feasibility(dataset)
            if not report.usable:
                control_warning = f"control task is degenerate: {report.reason}"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                control_labels = build_control_labels(
                    dataset, seed=control_seed, match_marginal=control_match_marginal
                )

    # -- folds, generated once and shared -----------------------------------
    splits = _make_splits(cv, labels, groups, n_splits, seed)

    n_train = int(np.mean([len(train) for train, _ in splits]))
    examples_per_dim = n_train / max(activations.d_model, 1)
    diagnostics = {
        "mean_train_size": n_train,
        "examples_per_dim": examples_per_dim,
        "underdetermined": bool(examples_per_dim < 1.0),
        "n_splits_effective": len(splits),
    }
    if diagnostics["underdetermined"]:
        warnings.warn(
            f"{n_train} training examples for {activations.d_model} feature dimensions "
            f"({examples_per_dim:.2f} per dimension). Regularisation is doing most of "
            "the work here; treat layer-to-layer differences with suspicion.",
            UserWarning,
            stacklevel=2,
        )

    # -- per layer ----------------------------------------------------------
    per_layer: list[LayerProbe] = []
    for layer in target_layers:
        features = activations.layer(layer)
        task_folds, predictions = _cross_validate(
            features, labels, splits, standardize, C, max_iter, seed, collect_predictions=True
        )
        accuracy_ci = bootstrap_ci(task_folds, n_resamples=n_boot, seed=seed)

        probe = LayerProbe(
            layer=layer,
            accuracy=float(task_folds.mean()),
            fold_accuracies=task_folds,
            ci_low=accuracy_ci.low,
            ci_high=accuracy_ci.high,
            balanced_accuracy=float(balanced_accuracy_score(labels, predictions)),
            confusion=confusion_matrix(labels, predictions, labels=range(dataset.n_classes)),
        )

        if control_labels is not None:
            control_folds, _ = _cross_validate(
                features, control_labels, splits, standardize, C, max_iter, seed
            )
            selectivity_ci = paired_bootstrap_ci(
                task_folds, control_folds, n_resamples=n_boot, seed=seed
            )
            probe.control_accuracy = float(control_folds.mean())
            probe.control_fold_accuracies = control_folds
            probe.selectivity = float(task_folds.mean() - control_folds.mean())
            probe.selectivity_ci_low = selectivity_ci.low
            probe.selectivity_ci_high = selectivity_ci.high

        per_layer.append(probe)

    return ProbeResult(
        layers=list(target_layers),
        per_layer=per_layer,
        config=ProbeConfig(
            pipeline=pipeline,
            cv=cv,
            standardize=standardize,
            n_splits=n_splits,
            seed=seed,
            C=C,
            max_iter=max_iter,
            control_task=control_task,
            control_seed=control_seed,
            control_match_marginal=control_match_marginal,
            n_boot=n_boot,
        ),
        dataset_name=str(dataset.meta.get("name", "<unnamed>")),
        n_examples=len(dataset),
        n_classes=dataset.n_classes,
        n_groups=dataset.n_groups,
        chance_accuracy=dataset.chance_accuracy,
        d_model=activations.d_model,
        control_available=control_labels is not None,
        control_warning=control_warning,
        diagnostics=diagnostics,
    )


# -- internals --------------------------------------------------------------


def _make_splits(
    cv: str, labels: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate the folds once so task and control probes are paired."""
    min_class = int(np.bincount(labels).min()) if labels.size else 0
    effective = max(2, min(n_splits, min_class)) if min_class else n_splits

    if cv == "random":
        splitter = StratifiedKFold(n_splits=effective, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(labels)), labels))
    if cv == "group":
        n_groups = len(np.unique(groups))
        if n_groups < effective:
            raise ValueError(
                f"cv='group' needs at least n_splits={effective} groups, found {n_groups}. "
                "Either lower n_splits or check that group_ids are set correctly."
            )
        splitter = StratifiedGroupKFold(n_splits=effective, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(labels)), labels, groups=groups))
    raise ValueError(f"unknown cv {cv!r}; expected 'random' or 'group'")


def _build_estimator(standardize: str, C: float, max_iter: int, seed: int):
    logistic = LogisticRegression(
        C=C, max_iter=max_iter, solver="lbfgs", penalty="l2", random_state=seed
    )
    if standardize == "in_fold":
        return Pipeline([("scale", StandardScaler()), ("clf", logistic)])
    # 'global' scaling happens once outside CV (the leak); 'none' skips it.
    return logistic


def _cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    standardize: str,
    C: float,
    max_iter: int,
    seed: int,
    collect_predictions: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if standardize == "global":
        # Deliberately fit on everything, including every fold's test set.
        features = StandardScaler().fit_transform(features)
    elif standardize not in ("in_fold", "none"):
        raise ValueError(
            f"unknown standardize {standardize!r}; expected 'in_fold', 'global' or 'none'"
        )

    fold_scores = np.empty(len(splits))
    predictions = np.full(len(labels), -1, dtype=int)

    for index, (train, test) in enumerate(splits):
        estimator = _build_estimator(standardize, C, max_iter, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(features[train], labels[train])
            predicted = estimator.predict(features[test])
        fold_scores[index] = float((predicted == labels[test]).mean())
        if collect_predictions:
            predictions[test] = predicted

    if collect_predictions and (predictions < 0).any():
        # Some CV schemes do not cover every example; fall back to the majority
        # class for the confusion matrix rather than inventing a label.
        predictions[predictions < 0] = int(np.bincount(labels).argmax())

    return fold_scores, predictions
