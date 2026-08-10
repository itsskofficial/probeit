"""Synthetic datasets with known ground truth.

These exist so that ``probeit``'s central claims are testable as *invariants*
rather than as remembered numbers: no model, no download, no GPU, milliseconds
per test. Each generator is built so that one specific thing must happen:

=========================  ====================================================
generator                  what must be true
=========================  ====================================================
:func:`separable`          probe accuracy -> 1.0, selectivity high
:func:`noise`              probe accuracy -> majority-class chance
:func:`lexical_only`       accuracy high but **selectivity -> 0**
:func:`leaky`              **legacy CV >> group-aware CV** (the leak is real)
:func:`contrast`           a stable fixture for golden-number regressions
=========================  ====================================================

They double as the tutorial dataset, so the quickstart needs no network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probeit.activations import Activations
from probeit.data.dataset import ContrastiveDataset

__all__ = ["SyntheticBundle", "contrast", "leaky", "lexical_only", "noise", "separable"]

_VOCAB = [
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
]


@dataclass
class SyntheticBundle:
    """A dataset paired with the activations a model would have produced."""

    dataset: ContrastiveDataset
    activations: Activations

    def __repr__(self) -> str:
        return f"SyntheticBundle({self.dataset!r}, {self.activations!r})"


def _ramp(n_layers: int, start: float = 0.15, stop: float = 1.0) -> np.ndarray:
    """Signal strength per layer, so layerwise curves are not flat."""
    if n_layers == 1:
        return np.array([stop])
    return np.linspace(start, stop, n_layers)


def _directions(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """``n`` near-orthogonal unit directions in ``d`` dimensions."""
    raw = rng.standard_normal((n, d))
    if n <= d:
        raw, _ = np.linalg.qr(raw.T)
        raw = raw.T[:n]
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def _texts(prefix: str, keys: list[str]) -> list[str]:
    return [f"{prefix} {i:04d} concerning {key}" for i, key in enumerate(keys)]


def _bundle(
    values: np.ndarray,
    labels: np.ndarray,
    label_names: list[str],
    group_ids: np.ndarray,
    lexical_keys: list[str] | None,
    name: str,
    n_layers: int,
) -> SyntheticBundle:
    keys_for_text = lexical_keys if lexical_keys is not None else ["none"] * len(labels)
    dataset = ContrastiveDataset(
        texts=_texts(name, keys_for_text),
        labels=labels,
        label_names=label_names,
        group_ids=group_ids,
        lexical_keys=lexical_keys,
        meta={
            "name": f"synthetic.{name}",
            "source": "probeit.data.synthetic",
            "licence": "Apache-2.0",
        },
    )
    activations = Activations(
        values=values,
        layers=list(range(n_layers)),
        pooling="mean",
        meta={"model": "synthetic", "dataset_hash": dataset.content_hash()},
    )
    return SyntheticBundle(dataset=dataset, activations=activations)


def separable(
    n: int = 240,
    d: int = 32,
    n_classes: int = 4,
    n_layers: int = 6,
    separation: float = 4.0,
    seed: int = 0,
) -> SyntheticBundle:
    """Linearly separable classes, lexical keys independent of the label.

    A correct probe reaches ~1.0 at the top layer. Because the keys carry no
    label information, the control task sits at chance and **selectivity is
    high** -- this is what a genuine, non-shortcut result looks like.
    """
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(n_classes), n // n_classes + 1)[:n]
    rng.shuffle(labels)

    dirs = _directions(rng, n_classes, d)
    ramp = _ramp(n_layers)
    base = dirs[labels] * separation  # (n, d)
    noise_term = rng.standard_normal((n, n_layers, d))
    values = base[:, None, :] * ramp[None, :, None] + noise_term

    keys = [_VOCAB[i] for i in rng.integers(0, len(_VOCAB), size=n)]
    return _bundle(
        values,
        labels,
        [f"class_{i}" for i in range(n_classes)],
        np.arange(n),
        keys,
        "separable",
        n_layers,
    )


def noise(
    n: int = 240,
    d: int = 32,
    n_classes: int = 4,
    n_layers: int = 6,
    seed: int = 0,
) -> SyntheticBundle:
    """Labels are independent of the features. A correct probe finds nothing."""
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(n_classes), n // n_classes + 1)[:n]
    rng.shuffle(labels)
    values = rng.standard_normal((n, n_layers, d))
    keys = [_VOCAB[i] for i in rng.integers(0, len(_VOCAB), size=n)]
    return _bundle(
        values,
        labels,
        [f"class_{i}" for i in range(n_classes)],
        np.arange(n),
        keys,
        "noise",
        n_layers,
    )


def lexical_only(
    n: int = 400,
    d: int = 32,
    n_classes: int = 4,
    n_keys: int = 12,
    n_layers: int = 6,
    seed: int = 0,
) -> SyntheticBundle:
    """The label is a deterministic function of a surface cue, nothing more.

    This is the shortcut case. The activations encode *which key* is present
    and nothing else; the label is a lookup from the key. A probe therefore
    scores near-perfectly -- and so does a control probe trained on labels
    randomly reassigned per key. **Selectivity collapses to ~0**, which is the
    whole reason :mod:`probeit.probe.selectivity` exists.

    Groups are deliberately *not* the keys. Hewitt & Liang's control task only
    measures anything if a key type appears on both sides of the split, so
    grouping by key would silently make the control unlearnable and manufacture
    fake selectivity.
    """
    if n_keys < n_classes:
        raise ValueError("need at least as many keys as classes")
    rng = np.random.default_rng(seed)

    key_index = rng.integers(0, n_keys, size=n)
    # Every class is reachable, then the remaining keys are assigned freely.
    key_to_label = np.concatenate(
        [np.arange(n_classes), rng.integers(0, n_classes, size=n_keys - n_classes)]
    )
    labels = key_to_label[key_index]

    dirs = _directions(rng, n_keys, d)
    ramp = _ramp(n_layers)
    base = dirs[key_index] * 5.0
    values = base[:, None, :] * ramp[None, :, None] + rng.standard_normal((n, n_layers, d))

    keys = [_VOCAB[i % len(_VOCAB)] + f"_{i}" for i in key_index]
    group_ids = np.arange(n) // 2  # matched pairs, independent of key identity
    return _bundle(
        values,
        labels,
        [f"class_{i}" for i in range(n_classes)],
        group_ids,
        keys,
        "lexical_only",
        n_layers,
    )


def leaky(
    n_groups: int = 100,
    group_size: int = 4,
    d: int = 32,
    n_classes: int = 2,
    n_layers: int = 6,
    signal: float = 0.35,
    offset: float = 6.0,
    seed: int = 0,
) -> SyntheticBundle:
    """Strong per-group structure over a weak generalisable signal.

    Every example in a group shares a label and a large random offset. Under a
    random split, some members of each group land in training, so the probe can
    memorise group centroids and score high. Under a group-aware split, whole
    groups are held out and only the weak signal remains.

    The gap between those two numbers *is* the leak. This is the dominant
    leakage mode in practice -- larger and far more reliable than the
    pre-CV-standardisation leak, which is real but small once ``n`` is not tiny.
    """
    rng = np.random.default_rng(seed)
    n = n_groups * group_size

    group_ids = np.repeat(np.arange(n_groups), group_size)
    group_labels = np.tile(np.arange(n_classes), n_groups // n_classes + 1)[:n_groups]
    rng.shuffle(group_labels)
    labels = group_labels[group_ids]

    class_dirs = _directions(rng, n_classes, d)
    group_offsets = rng.standard_normal((n_groups, d)) * offset

    ramp = _ramp(n_layers)
    base = group_offsets[group_ids] + class_dirs[labels] * signal
    values = base[:, None, :] * ramp[None, :, None] + rng.standard_normal((n, n_layers, d)) * 0.5

    keys = [_VOCAB[i % len(_VOCAB)] for i in rng.integers(0, len(_VOCAB), size=n)]
    return _bundle(
        values,
        labels,
        [f"class_{i}" for i in range(n_classes)],
        group_ids,
        keys,
        "leaky",
        n_layers,
    )


def contrast(
    n: int = 200,
    d: int = 24,
    n_classes: int = 2,
    n_layers: int = 4,
    separation: float = 1.6,
    key_leakage: float = 0.5,
    seed: int = 42,
) -> SyntheticBundle:
    """A middling, realistic dataset -- the fixture for golden-number tests.

    Partially separable, organised in contrast pairs, with lexical keys that
    predict the label ``key_leakage`` of the time. Nothing here is extreme, so
    it exercises the whole pipeline without any metric saturating at 0 or 1.
    """
    rng = np.random.default_rng(seed)
    n_pairs = n // 2
    labels = np.tile(np.arange(n_classes), n // n_classes + 1)[:n]
    group_ids = np.repeat(np.arange(n_pairs), 2)[:n]

    dirs = _directions(rng, n_classes, d)
    ramp = _ramp(n_layers, start=0.3)
    base = dirs[labels] * separation
    values = base[:, None, :] * ramp[None, :, None] + rng.standard_normal((n, n_layers, d))

    informative = rng.random(n) < key_leakage
    keys = [
        f"cue_{labels[i]}" if informative[i] else _VOCAB[rng.integers(0, len(_VOCAB))]
        for i in range(n)
    ]
    return _bundle(
        values,
        labels,
        [f"class_{i}" for i in range(n_classes)],
        group_ids,
        keys,
        "contrast",
        n_layers,
    )
