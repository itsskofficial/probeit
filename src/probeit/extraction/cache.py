"""Content-addressed activation cache.

Extraction is the slow, expensive part of every probing workflow; the analysis
that follows is fast. Caching turns "re-run the whole study" from an afternoon
into a second, which is what makes ``probeit verify`` and one-command
reproduction practical.

The cache key covers everything that can change the numbers::

    model id + revision + dtype + backend + layer set + pooling
      + max_length + dataset content hash

Leaving any of those out is how stale activations silently contaminate results
-- particularly ``revision``, since Hugging Face repositories are mutable.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from probeit.activations import Activations

__all__ = ["cache_key", "cache_root", "load_cached", "save_cached"]


def cache_root() -> Path:
    """Cache directory. Override with ``PROBEIT_CACHE``."""
    override = os.environ.get("PROBEIT_CACHE")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "probeit"


def cache_key(
    model: str,
    revision: str,
    dtype: str,
    backend: str,
    layers: list[Any],
    pooling: str,
    max_length: int,
    dataset_hash: str,
    extra: dict[str, Any] | None = None,
) -> str:
    payload = {
        "model": model,
        "revision": revision,
        "dtype": dtype,
        "backend": backend,
        "layers": [str(layer) for layer in layers],
        "pooling": pooling,
        "max_length": max_length,
        "dataset": dataset_hash,
        "extra": extra or {},
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def _paths(key: str) -> tuple[Path, Path]:
    directory = cache_root()
    return directory / f"{key}.npz", directory / f"{key}.json"


def save_cached(key: str, activations: Activations) -> Path:
    """Write activations plus their metadata sidecar."""
    array_path, meta_path = _paths(key)
    array_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {"values": activations.values}
    if activations.mask is not None:
        arrays["mask"] = activations.mask
    np.savez_compressed(array_path, **arrays)  # type: ignore[arg-type]

    meta_path.write_text(
        json.dumps(
            {
                "layers": [str(layer) for layer in activations.layers],
                "layers_are_int": all(isinstance(layer, int) for layer in activations.layers),
                "pooling": activations.pooling,
                "meta": activations.meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return array_path


def load_cached(key: str) -> Activations | None:
    """Read activations back, or ``None`` on any miss or corruption."""
    array_path, meta_path = _paths(key)
    if not (array_path.exists() and meta_path.exists()):
        return None

    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(array_path) as stored:
            values = stored["values"]
            mask = stored.get("mask")
    except Exception:
        return None

    layers: list[Any] = [
        int(layer) if payload.get("layers_are_int") else layer for layer in payload["layers"]
    ]
    return Activations(
        values=values,
        layers=layers,
        pooling=payload["pooling"],
        mask=mask,
        meta={**payload.get("meta", {}), "from_cache": True},
    )


def clear_cache() -> int:
    """Delete every cached entry. Returns how many files were removed."""
    directory = cache_root()
    if not directory.exists():
        return 0
    removed = 0
    for path in list(directory.glob("*.npz")) + list(directory.glob("*.json")):
        path.unlink()
        removed += 1
    return removed
