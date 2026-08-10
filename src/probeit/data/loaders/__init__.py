"""Bundled dataset loaders.

Importing this package registers every bundled dataset. The registry does that
lazily on first access, so ``import probeit`` stays cheap.

Each bundled dataset is offline, deterministic and openly licensed, and every
one carries ``group_ids`` and ``lexical_keys`` -- without those two fields a
dataset cannot be probed honestly by this library.
"""

from __future__ import annotations

from probeit.data.loaders import agreement, refusal, truthfulness

__all__ = ["agreement", "refusal", "truthfulness"]
