"""The core data container.

Two fields do all the work that makes ``probeit`` different from a bare
``sklearn`` loop:

``group_ids``
    Minimal pairs, contrast pairs and matched templates are near-duplicates.
    If they straddle a train/test boundary the probe is scored on sentences it
    has effectively already seen. Group-aware splitting is only possible if the
    dataset knows its own group structure, so it is a required field.

``lexical_keys``
    The surface cue a probe could be memorising instead of the property you
    care about -- the subject token, the head noun, the trigger verb. Control
    tasks (Hewitt & Liang, 2019) assign random labels *per lexical key*, so a
    probe that is really reading the cue will score high on the control and its
    selectivity will collapse to zero. Without this field, selectivity cannot
    be computed at all.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["ContrastiveDataset"]


@dataclass
class ContrastiveDataset:
    """A labelled set of texts with the structure needed for honest probing.

    Parameters
    ----------
    texts:
        The input strings, one per example.
    labels:
        Integer class labels, shape ``(n,)``, values in ``[0, n_classes)``.
    label_names:
        Human-readable name per class index.
    group_ids:
        Group membership, shape ``(n,)``. Examples sharing a group must never
        be split across a train/test boundary. For minimal pairs this is the
        pair id; for matched templates the template group; if examples really
        are independent, pass ``np.arange(n)``.
    lexical_keys:
        The surface form a shortcut-taking probe would latch onto, one per
        example. Used to build control tasks. ``None`` disables selectivity.
    template_ids:
        Optional template identity, for template-stratified analyses.
    meta:
        Free-form provenance. ``source``, ``licence`` and ``version`` are
        conventional; :meth:`content_hash` covers the data, not the meta.
    """

    texts: list[str]
    labels: np.ndarray
    label_names: list[str]
    group_ids: np.ndarray
    lexical_keys: list[str] | None = None
    template_ids: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.labels = np.asarray(self.labels, dtype=int)
        self.group_ids = np.asarray(self.group_ids)
        if self.template_ids is not None:
            self.template_ids = np.asarray(self.template_ids)

        n = len(self.texts)
        if self.labels.shape != (n,):
            raise ValueError(f"labels must have shape ({n},), got {self.labels.shape}")
        if self.group_ids.shape != (n,):
            raise ValueError(f"group_ids must have shape ({n},), got {self.group_ids.shape}")
        if self.lexical_keys is not None and len(self.lexical_keys) != n:
            raise ValueError(f"lexical_keys must have length {n}, got {len(self.lexical_keys)}")
        if self.template_ids is not None and self.template_ids.shape != (n,):
            raise ValueError(f"template_ids must have shape ({n},)")

        n_classes = len(self.label_names)
        if n_classes < 2:
            raise ValueError("need at least 2 classes")
        observed = set(np.unique(self.labels).tolist())
        if not observed.issubset(set(range(n_classes))):
            raise ValueError(
                f"labels {sorted(observed)} outside range [0, {n_classes}) "
                f"implied by label_names={self.label_names}"
            )

    # -- basic properties ---------------------------------------------------

    def __len__(self) -> int:
        return len(self.texts)

    @property
    def n_classes(self) -> int:
        return len(self.label_names)

    @property
    def n_groups(self) -> int:
        return len(np.unique(self.group_ids))

    @property
    def supports_control_task(self) -> bool:
        """Whether selectivity can be computed for this dataset."""
        return self.lexical_keys is not None

    @property
    def chance_accuracy(self) -> float:
        """Majority-class rate -- the honest baseline, not ``1 / n_classes``."""
        _, counts = np.unique(self.labels, return_counts=True)
        return float(counts.max() / len(self.labels))

    def class_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in self.label_names}
        values, freqs = np.unique(self.labels, return_counts=True)
        for value, freq in zip(values, freqs, strict=True):
            counts[self.label_names[int(value)]] = int(freq)
        return counts

    # -- provenance ---------------------------------------------------------

    def content_hash(self) -> str:
        """Stable hash over the data itself. Used in activation cache keys."""
        hasher = hashlib.sha256()
        for text in self.texts:
            hasher.update(text.encode("utf-8"))
            hasher.update(b"\x00")
        hasher.update(self.labels.tobytes())
        hasher.update(np.asarray(self.group_ids).astype("U").tobytes())
        hasher.update(json.dumps(self.label_names).encode("utf-8"))
        return hasher.hexdigest()[:16]

    # -- manipulation -------------------------------------------------------

    def subset(self, index: np.ndarray | list[int]) -> ContrastiveDataset:
        """Return a new dataset restricted to ``index``, preserving structure."""
        index = np.asarray(index, dtype=int)
        return ContrastiveDataset(
            texts=[self.texts[i] for i in index],
            labels=self.labels[index],
            label_names=list(self.label_names),
            group_ids=self.group_ids[index],
            lexical_keys=(
                [self.lexical_keys[i] for i in index] if self.lexical_keys is not None else None
            ),
            template_ids=(self.template_ids[index] if self.template_ids is not None else None),
            meta={**self.meta, "subset_of": self.meta.get("name", "unnamed")},
        )

    def describe(self) -> str:
        lines = [
            f"ContrastiveDataset  {self.meta.get('name', '<unnamed>')}",
            f"  examples      {len(self)}",
            f"  classes       {self.n_classes}  {self.class_counts()}",
            f"  groups        {self.n_groups}",
            f"  chance (maj.) {self.chance_accuracy:.4f}",
            f"  control task  {'available' if self.supports_control_task else 'UNAVAILABLE'}",
        ]
        if self.lexical_keys is not None:
            lines.append(f"  lexical keys  {len(set(self.lexical_keys))} distinct")
        if self.meta.get("licence"):
            lines.append(f"  licence       {self.meta['licence']}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"ContrastiveDataset(name={self.meta.get('name', '<unnamed>')!r}, "
            f"n={len(self)}, classes={self.n_classes}, groups={self.n_groups})"
        )
