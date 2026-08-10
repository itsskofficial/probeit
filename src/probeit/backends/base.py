"""The backend protocol.

Everything that touches a model goes through this interface, so the analysis
layers never import torch and adding a new substrate is a file rather than a
rewrite. Two implementations ship: raw Hugging Face with forward hooks, and
TransformerLens.

Layer indexing
--------------
``layer i`` means **the residual stream after transformer block i** -- the same
thing TransformerLens calls ``blocks.{i}.hook_resid_post``. A model with 12
blocks therefore has layers ``0..11``.

The embedding output, which Hugging Face returns as ``hidden_states[0]``, is
addressed separately as ``"embed"``. Conflating the two is a common source of
off-by-one confusion when comparing results across libraries, so this library
refuses to be ambiguous about it: ``layers="all"`` never silently includes the
embedding.

Note that the two backends do not always produce identical numbers.
TransformerLens folds LayerNorm into adjacent weights and can centre the
writing weights, which changes residual values. That is a real difference, not
a bug in either -- so the backend name and its options are recorded in every
result. See DECISIONS.md #1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover
    from probeit.activations import Activations

__all__ = ["Backend", "resolve_layers"]

EMBED = "embed"


@runtime_checkable
class Backend(Protocol):
    """What ``probeit`` needs from a model."""

    name: str
    n_layers: int
    d_model: int

    def cache(
        self,
        texts: list[str],
        layers: list[int | str],
        *,
        token_level: bool = False,
        max_length: int = 128,
        batch_size: int = 8,
    ) -> Activations:
        """Residual-stream activations for ``texts`` at ``layers``."""
        ...

    def run_with_patch(
        self,
        texts: list[str],
        patches: dict[int, Any],
        *,
        max_length: int = 128,
    ) -> Any:
        """Forward pass with residual-stream replacements applied."""
        ...

    def token_strings(self, text: str, max_length: int = 128) -> list[str]:
        """Decoded tokens, for position-restricted interventions and plots."""
        ...


def resolve_layers(layers: Any, n_layers: int) -> list[int | str]:
    """Normalise a layer specification into a concrete list.

    Accepts ``"all"``, ``"embed"``, an int, a range, a list of ints, or a
    string like ``"0-11"`` or ``"0,4,8"``. Negative indices count from the end.
    """
    if layers is None or layers == "all":
        return list(range(n_layers))
    if layers == EMBED:
        return [EMBED]
    if isinstance(layers, int):
        return [_check(layers, n_layers)]
    if isinstance(layers, range):
        return [_check(i, n_layers) for i in layers]
    if isinstance(layers, str):
        if "-" in layers and "," not in layers:
            start, _, stop = layers.partition("-")
            return [_check(i, n_layers) for i in range(int(start), int(stop) + 1)]
        return [
            EMBED if part.strip() == EMBED else _check(int(part), n_layers)
            for part in layers.split(",")
        ]
    if isinstance(layers, list | tuple):
        return [EMBED if item == EMBED else _check(int(item), n_layers) for item in layers]
    raise TypeError(f"cannot interpret layers={layers!r}")


def _check(index: int, n_layers: int) -> int:
    resolved = index if index >= 0 else n_layers + index
    if not 0 <= resolved < n_layers:
        raise IndexError(
            f"layer {index} is out of range for a model with {n_layers} blocks "
            f"(valid: 0..{n_layers - 1}, or 'embed' for the embedding output)"
        )
    return resolved
