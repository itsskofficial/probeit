"""Model backends: raw Hugging Face and TransformerLens, behind one protocol."""

from __future__ import annotations

from typing import Any

from probeit.backends.base import EMBED, Backend, resolve_layers

__all__ = ["EMBED", "Backend", "HFBackend", "TransformerLensBackend", "resolve_layers"]


def __getattr__(name: str) -> Any:
    """Import a backend only when it is used, so torch stays optional."""
    if name == "HFBackend":
        from probeit.backends.hf import HFBackend

        return HFBackend
    if name == "TransformerLensBackend":
        from probeit.backends.tlens import TransformerLensBackend

        return TransformerLensBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
