"""The dataset registry.

Datasets are looked up by name and built lazily, so importing ``probeit`` never
pulls data. Nothing in this registry is privileged: the bundled datasets and a
dataset you register yourself are the same kind of object.

Task-specific datasets that belong to a *study* are registered by that study at
import time, not here -- the engine must never import ``studies/`` (see
DECISIONS.md #8)::

    from probeit.data.registry import register

    @register("my-task", description="...", licence="CC-BY")
    def _load_my_task() -> ContrastiveDataset:
        ...
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from probeit.data.dataset import ContrastiveDataset

__all__ = ["DatasetEntry", "describe_all", "is_registered", "list_datasets", "load", "register"]


@dataclass
class DatasetEntry:
    name: str
    loader: Callable[..., ContrastiveDataset]
    description: str = ""
    licence: str = "unknown"
    task: str = "unspecified"
    source: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


_REGISTRY: dict[str, DatasetEntry] = {}


def register(
    name: str,
    *,
    description: str = "",
    licence: str = "unknown",
    task: str = "unspecified",
    source: str = "",
    tags: tuple[str, ...] = (),
    overwrite: bool = False,
) -> Callable[[Callable[..., ContrastiveDataset]], Callable[..., ContrastiveDataset]]:
    """Register a dataset loader under ``name``."""

    def decorator(loader: Callable[..., ContrastiveDataset]) -> Callable[..., ContrastiveDataset]:
        if name in _REGISTRY and not overwrite:
            raise ValueError(
                f"dataset {name!r} is already registered; pass overwrite=True to replace it"
            )
        _REGISTRY[name] = DatasetEntry(
            name=name,
            loader=loader,
            description=description or (loader.__doc__ or "").strip().split("\n")[0],
            licence=licence,
            task=task,
            source=source,
            tags=tags,
        )
        return loader

    return decorator


def load(name: str, **kwargs: Any) -> ContrastiveDataset:
    """Build a registered dataset by name."""
    _ensure_bundled_loaded()
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(f"unknown dataset {name!r}. Registered: {available}")
    dataset = _REGISTRY[name].loader(**kwargs)
    dataset.meta.setdefault("name", name)
    dataset.meta.setdefault("licence", _REGISTRY[name].licence)
    return dataset


def list_datasets(include_diagnostic: bool = True) -> list[DatasetEntry]:
    """Every registered dataset, sorted by name.

    ``include_diagnostic=False`` drops datasets tagged ``"diagnostic"`` --
    synthetic ground-truth sets that exist to test the library. Running them
    through a real model produces numbers that look like results but mean
    nothing, so bulk operations such as ``probeit audit --datasets all``
    exclude them.
    """
    _ensure_bundled_loaded()
    entries = [_REGISTRY[name] for name in sorted(_REGISTRY)]
    if include_diagnostic:
        return entries
    return [entry for entry in entries if "diagnostic" not in entry.tags]


def is_registered(name: str) -> bool:
    _ensure_bundled_loaded()
    return name in _REGISTRY


def describe_all() -> str:
    rows = [f"{'name':<28} {'task':<18} {'licence':<14} description"]
    rows.append("-" * 100)
    for entry in list_datasets():
        rows.append(
            f"{entry.name:<28} {entry.task:<18} {entry.licence:<14} {entry.description[:48]}"
        )
    return "\n".join(rows)


_BUNDLED_LOADED = False


def _ensure_bundled_loaded() -> None:
    """Import the bundled loaders once, on first registry access."""
    global _BUNDLED_LOADED
    if _BUNDLED_LOADED:
        return
    _BUNDLED_LOADED = True
    from probeit.data import loaders  # noqa: F401  (import registers as a side effect)
