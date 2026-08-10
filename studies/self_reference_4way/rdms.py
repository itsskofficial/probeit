"""Hypothesis RDMs for the self-reference study.

These encode *theories* about what should be similar to what, so they live in
the study rather than in the library. Both are built from the generic
:func:`probeit.geometry.hierarchical_rdm`, which is the point: a theory RDM is
a grouping, and the engine only needs to know how to express groupings.

``higher_order``
    A higher-order-thought-shaped prediction: ``self`` is its own thing and the
    three non-self categories are interchangeable. If self-reference is
    represented distinctly, this should correlate best.
``agent``
    The competing, more boring hypothesis: the model is tracking *agency*, so
    ``self``, ``human`` and ``ai`` cluster together and ``object`` is the
    outlier. Self-reference would then be nothing special.
``self_vs_human``
    A sharper discriminator between the two. Zero everywhere except the
    self/human contrast, so it asks only: are these two kept apart?

Correlating with ``higher_order`` proves nothing on its own -- it has to beat
``agent`` on the same data, and survive the permutation test and FDR
correction that :func:`probeit.geometry.rsa` applies.
"""

from __future__ import annotations

import numpy as np

from probeit.data.dataset import ContrastiveDataset
from probeit.geometry.rsa import hierarchical_rdm

__all__ = ["RDMS", "agent_rdm", "higher_order_rdm", "self_vs_human_rdm"]


def higher_order_rdm(dataset: ContrastiveDataset) -> np.ndarray:
    """self | {human, ai, object} -- self-reference is its own category."""
    return hierarchical_rdm(
        dataset,
        superclasses={"self": ["self"], "not_self": ["human", "ai", "object"]},
        within_superclass_distance=0.5,
    )


def agent_rdm(dataset: ContrastiveDataset) -> np.ndarray:
    """{self, human, ai} | object -- the model is tracking agency, not selfhood."""
    return hierarchical_rdm(
        dataset,
        superclasses={"agent": ["self", "human", "ai"], "non_agent": ["object"]},
        within_superclass_distance=0.3,
    )


def self_vs_human_rdm(dataset: ContrastiveDataset) -> np.ndarray:
    """Only the self/human contrast; everything else is treated as equidistant."""
    labels = dataset.labels
    self_index = dataset.label_names.index("self")
    human_index = dataset.label_names.index("human")

    rdm = np.full((len(labels), len(labels)), 0.5)
    np.fill_diagonal(rdm, 0.0)

    is_self = labels == self_index
    is_human = labels == human_index
    cross = np.outer(is_self, is_human) | np.outer(is_human, is_self)
    rdm[cross] = 1.0
    rdm[np.outer(is_self, is_self)] = 0.0
    rdm[np.outer(is_human, is_human)] = 0.0
    np.fill_diagonal(rdm, 0.0)
    return rdm


RDMS = {
    "higher_order": higher_order_rdm,
    "agent": agent_rdm,
    "self_vs_human": self_vs_human_rdm,
    "label_identity": lambda ds: (ds.labels[:, None] != ds.labels[None, :]).astype(float),
}
