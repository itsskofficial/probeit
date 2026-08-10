"""The extraction entry point."""

from __future__ import annotations

from typing import Any

from probeit.activations import Activations
from probeit.data.dataset import ContrastiveDataset
from probeit.extraction.cache import cache_key, load_cached, save_cached

__all__ = ["extract"]


def extract(
    model: Any,
    dataset: ContrastiveDataset,
    *,
    layers: Any = "all",
    pooling: str = "mean",
    token_level: bool = False,
    max_length: int = 128,
    batch_size: int = 8,
    cache: bool = True,
    verbose: bool = False,
) -> Activations:
    """Cache residual-stream activations for a dataset.

    Parameters
    ----------
    layers:
        ``"all"`` (every transformer block), an int, a range, ``"0-11"``,
        ``"0,4,8"``, or ``"embed"`` for the embedding output. Note that
        ``"all"`` never includes the embedding -- see
        :mod:`probeit.backends.base` on layer indexing.
    pooling:
        How tokens are reduced. ``"mean"`` is the default; ``"bos_masked_mean"``
        excludes position 0, which matters more than it sounds because the BOS
        residual is an outlier in most models and can dominate a mean.
        ``"last"`` takes the final real token.
    token_level:
        Keep the token axis. Needed for attention probes and for
        position-restricted patching, and considerably larger in memory.
    cache:
        Reuse a previous extraction with an identical key. The key covers the
        model, revision, dtype, backend, layers, pooling, max_length and the
        dataset content hash.
    """
    from probeit.backends.base import resolve_layers

    resolved = resolve_layers(layers, model.n_layers)
    effective_pooling = "none" if token_level else pooling

    key = cache_key(
        model=getattr(model, "name", str(model)),
        revision=getattr(model, "revision", "main"),
        dtype=getattr(model, "dtype_name", "float32"),
        backend=type(model).__name__,
        layers=resolved,
        pooling=effective_pooling,
        max_length=max_length,
        dataset_hash=dataset.content_hash(),
    )

    if cache:
        cached = load_cached(key)
        if cached is not None:
            if verbose:
                print(f"probeit: cache hit {key}")
            return cached

    if verbose:
        print(
            f"probeit: extracting {len(dataset)} texts x {len(resolved)} layers "
            f"from {getattr(model, 'name', model)}"
        )

    activations = model.cache(
        list(dataset.texts),
        resolved,
        token_level=bool(token_level or pooling != "mean"),
        max_length=max_length,
        batch_size=batch_size,
    )

    # The backends mean-pool natively; anything else is applied here so every
    # strategy goes through one implementation.
    if not token_level and pooling != "mean" and activations.is_token_level:
        activations = activations.pool(pooling)

    activations.meta["dataset"] = dataset.meta.get("name", "<unnamed>")
    activations.meta["dataset_hash"] = dataset.content_hash()
    activations.meta["cache_key"] = key

    if cache:
        save_cached(key, activations)
    return activations
