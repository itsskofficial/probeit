"""The activation container.

Deliberately a foundational, pure-numpy type: ``probeit``'s analysis layers
(probe, geometry, causal, stats) never import torch. Torch is only needed by
:mod:`probeit.extraction` and :mod:`probeit.backends`, which *produce* these.
That is what lets the whole invariant test suite run with no model, no GPU and
no downloads. See DECISIONS.md #11.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Activations"]


@dataclass
class Activations:
    """Cached residual-stream activations.

    Parameters
    ----------
    values:
        Pooled: ``(n_examples, n_layers, d_model)``.
        Token-level: ``(n_examples, n_layers, max_tokens, d_model)``.
    layers:
        The model layer index for each position along axis 1.
    pooling:
        How ``values`` was reduced over tokens, or ``"none"`` for token-level.
    mask:
        ``(n_examples, max_tokens)`` boolean, token-level only. ``True`` marks
        real tokens.
    tokens:
        Optional decoded token strings per example, token-level only.
    meta:
        Provenance: model id, revision, dtype, dataset hash.
    """

    values: np.ndarray
    # int per transformer block, or the literal "embed" for the embedding output.
    layers: list[Any]
    pooling: str = "mean"
    mask: np.ndarray | None = None
    tokens: list[list[str]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values)
        if self.values.ndim not in (3, 4):
            raise ValueError(
                f"values must be 3-D (pooled) or 4-D (token-level), got {self.values.ndim}-D"
            )
        if self.values.shape[1] != len(self.layers):
            raise ValueError(
                f"axis 1 of values is {self.values.shape[1]} but {len(self.layers)} "
                "layers were declared"
            )
        if self.is_token_level:
            if self.mask is None:
                raise ValueError("token-level activations require a mask")
            self.mask = np.asarray(self.mask, dtype=bool)
            expected = (self.values.shape[0], self.values.shape[2])
            if self.mask.shape != expected:
                raise ValueError(f"mask must have shape {expected}, got {self.mask.shape}")

    # -- shape --------------------------------------------------------------

    @property
    def is_token_level(self) -> bool:
        return self.values.ndim == 4

    @property
    def n_examples(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def d_model(self) -> int:
        return int(self.values.shape[-1])

    def __len__(self) -> int:
        return self.n_examples

    # -- access -------------------------------------------------------------

    def layer(self, layer: int | str) -> np.ndarray:
        """Activations at a model layer index, ``(n, d)`` or ``(n, T, d)``."""
        try:
            axis = self.layers.index(layer)
        except ValueError:
            raise KeyError(f"layer {layer} not extracted; available: {self.layers}") from None
        return self.values[:, axis]

    def at(self, axis: int) -> np.ndarray:
        """Activations by position along the layer axis rather than layer id."""
        return self.values[:, axis]

    def subset(self, index: np.ndarray | list[int]) -> Activations:
        index = np.asarray(index, dtype=int)
        return Activations(
            values=self.values[index],
            layers=list(self.layers),
            pooling=self.pooling,
            mask=self.mask[index] if self.mask is not None else None,
            tokens=([self.tokens[i] for i in index] if self.tokens is not None else None),
            meta=dict(self.meta),
        )

    # -- pooling ------------------------------------------------------------

    def pool(self, strategy: str = "mean") -> Activations:
        """Reduce token-level activations to ``(n, n_layers, d)``.

        Strategies
        ----------
        ``mean``
            Mean over unmasked tokens.
        ``last``
            The final unmasked token.
        ``bos_masked_mean``
            Mean over unmasked tokens excluding position 0. This matters more
            than it sounds: the BOS residual is an outlier in most models and
            including it can dominate a mean-pooled representation.
        ``max``
            Elementwise max over unmasked tokens.
        """
        if not self.is_token_level:
            raise ValueError("activations are already pooled")
        assert self.mask is not None

        mask = self.mask.copy()
        if strategy == "bos_masked_mean":
            mask[:, 0] = False
            # Guard against one-token sequences becoming all-masked.
            empty = ~mask.any(axis=1)
            if empty.any():
                mask[empty, 0] = True

        weights = mask.astype(self.values.dtype)[:, None, :, None]  # (n, 1, T, 1)

        if strategy in ("mean", "bos_masked_mean"):
            total = (self.values * weights).sum(axis=2)
            count = weights.sum(axis=2)
            pooled = total / np.maximum(count, 1e-12)
        elif strategy == "last":
            last_index = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
            pooled = self.values[np.arange(self.n_examples), :, last_index]
        elif strategy == "max":
            neutral = np.where(weights > 0, self.values, -np.inf)
            pooled = neutral.max(axis=2)
        else:
            raise ValueError(
                f"unknown pooling strategy {strategy!r}; "
                "expected mean, bos_masked_mean, last or max"
            )

        return Activations(
            values=pooled,
            layers=list(self.layers),
            pooling=strategy,
            meta={**self.meta, "pooled_from": "token_level"},
        )

    def __repr__(self) -> str:
        kind = "token-level" if self.is_token_level else f"pooled[{self.pooling}]"
        return (
            f"Activations({kind}, n={self.n_examples}, layers={len(self.layers)}, d={self.d_model})"
        )
