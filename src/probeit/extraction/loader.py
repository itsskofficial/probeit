"""Model loading.

One entry point that picks a backend. ``backend="auto"`` prefers raw Hugging
Face, because it runs the model exactly as ``transformers`` implements it and
therefore produces numbers comparable with the rest of the ecosystem.
TransformerLens is chosen explicitly when its per-component hook surface is
needed -- and its LayerNorm folding is then recorded in the result, since it
changes the residual values being measured.
"""

from __future__ import annotations

from typing import Any

__all__ = ["load"]

_TLENS_FRIENDLY = ("gpt2", "pythia", "gpt-neo", "solu", "attn-only", "tiny-stories")


def load(
    model_id: str,
    *,
    backend: str = "auto",
    revision: str = "main",
    device: str | None = None,
    dtype: str = "float32",
    **kwargs: Any,
):
    """Load a model behind the :class:`~probeit.backends.base.Backend` protocol.

    Parameters
    ----------
    model_id:
        A Hugging Face id (``"gpt2"``, ``"EleutherAI/pythia-160m"``,
        ``"Qwen/Qwen2.5-1.5B"``) or a TransformerLens alias.
    backend:
        ``"auto"`` (raw Hugging Face), ``"hf"``, or ``"tlens"``.
    revision:
        Pinned explicitly, and recorded in every result. Hugging Face
        repositories are mutable, so ``"main"`` is not a reproducible pin --
        pass a commit sha for anything you intend to publish.
    dtype:
        ``"float32"`` by default. Half precision saves memory but adds noise to
        activations; for probing work the memory is usually the cheaper thing
        to spend.
    """
    if backend == "auto":
        backend = "hf"

    if backend == "hf":
        from probeit.backends.hf import HFBackend

        return HFBackend(model_id, revision=revision, device=device, dtype=dtype, **kwargs)

    if backend in ("tlens", "transformer_lens", "transformerlens"):
        from probeit.backends.tlens import TransformerLensBackend

        return TransformerLensBackend(
            model_id, revision=revision, device=device, dtype=dtype, **kwargs
        )

    raise ValueError(f"unknown backend {backend!r}; expected 'auto', 'hf' or 'tlens'")


def suggest_backend(model_id: str) -> str:
    """Which backend is likely to work best for a model id."""
    lowered = model_id.lower()
    return "tlens" if any(tag in lowered for tag in _TLENS_FRIENDLY) else "hf"
