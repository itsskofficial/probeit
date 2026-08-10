"""TransformerLens backend.

Gives access to the per-component hook surface -- attention heads, MLP outputs,
individual residual sites -- that raw ``transformers`` does not expose.

One thing to be explicit about: TransformerLens by default folds LayerNorm into
adjacent weights and centres the writing weights. That is mathematically
equivalent for the model's *output*, but it changes the residual-stream values
you read out, so CKA scores and probe accuracies can differ from the raw-HF
backend on the same checkpoint. Neither is wrong; they are different
measurements. ``probeit`` records the backend in every result so the comparison
is never made silently. See DECISIONS.md #1.
"""

from __future__ import annotations

import numpy as np

from probeit.activations import Activations
from probeit.backends.base import EMBED, resolve_layers

__all__ = ["TransformerLensBackend"]


def _load_tlens():
    try:
        import transformer_lens
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "the TransformerLens backend needs transformer-lens: pip install 'probeit[tlens]'"
        ) from exc
    return transformer_lens


class TransformerLensBackend:
    """A ``HookedTransformer`` wrapped for probing and patching."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: str = "float32",
        fold_ln: bool = True,
        center_writing_weights: bool = True,
        center_unembed: bool = True,
        revision: str = "main",
    ) -> None:
        import torch

        transformer_lens = _load_tlens()

        self.name = model_id
        self.revision = revision
        self.dtype_name = dtype
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fold_ln = fold_ln

        self.model = transformer_lens.HookedTransformer.from_pretrained(
            model_id,
            device=self.device,
            dtype=getattr(torch, dtype),
            fold_ln=fold_ln,
            center_writing_weights=center_writing_weights,
            center_unembed=center_unembed,
        )
        self.model.eval()

        self.n_layers = int(self.model.cfg.n_layers)
        self.d_model = int(self.model.cfg.d_model)
        self.tokenizer = self.model.tokenizer

    def token_strings(self, text: str, max_length: int = 128) -> list[str]:
        return self.model.to_str_tokens(text)[:max_length]

    @staticmethod
    def _site(layer: int | str) -> str:
        return "hook_embed" if layer == EMBED else f"blocks.{int(layer)}.hook_resid_post"

    def cache(
        self,
        texts: list[str],
        layers: list[int | str] | str | None = "all",
        *,
        token_level: bool = False,
        max_length: int = 128,
        batch_size: int = 8,
    ) -> Activations:
        import torch

        resolved = resolve_layers(layers, self.n_layers)
        sites = [self._site(layer) for layer in resolved]

        pooled: list[np.ndarray] = []
        token_chunks: list[np.ndarray] = []
        masks: list[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = self.model.to_tokens(batch, prepend_bos=True)[:, :max_length]
            pad_id = self.tokenizer.pad_token_id if self.tokenizer else None
            mask = (
                np.ones(tokens.shape, dtype=bool)
                if pad_id is None
                else (tokens != pad_id).cpu().numpy()
            )
            mask[:, 0] = True  # BOS is always real

            with torch.no_grad():
                _, cache = self.model.run_with_cache(tokens, names_filter=sites)

            stacked = torch.stack([cache[site] for site in sites], dim=1)
            hidden = stacked.float().cpu().numpy()

            if token_level:
                token_chunks.append(hidden)
            else:
                weights = mask[:, None, :, None]
                total = (hidden * weights).sum(axis=2)
                count = weights.sum(axis=2)
                pooled.append(total / np.maximum(count, 1e-12))
            masks.append(mask)

        meta = {
            "model": self.name,
            "revision": self.revision,
            "backend": "transformer_lens",
            "dtype": self.dtype_name,
            "device": self.device,
            "fold_ln": self.fold_ln,
            "max_length": max_length,
            "n_model_layers": self.n_layers,
        }

        if token_level:
            width = max(a.shape[2] for a in token_chunks)
            padded = [
                np.pad(a, ((0, 0), (0, 0), (0, width - a.shape[2]), (0, 0))) for a in token_chunks
            ]
            padded_masks = [np.pad(m, ((0, 0), (0, width - m.shape[1]))) for m in masks]
            return Activations(
                values=np.concatenate(padded, axis=0),
                layers=list(resolved),
                pooling="none",
                mask=np.concatenate(padded_masks, axis=0),
                meta=meta,
            )

        return Activations(
            values=np.concatenate(pooled, axis=0),
            layers=list(resolved),
            pooling="mean",
            meta=meta,
        )

    def run_with_patch(
        self,
        texts: list[str],
        patches: dict[int, object] | None = None,
        *,
        max_length: int = 128,
        positions: np.ndarray | None = None,
    ):
        import torch

        patches = patches or {}
        tokens = self.model.to_tokens(texts, prepend_bos=True)[:, :max_length]

        def make_hook(replacement):
            def hook(activation, hook):
                value = torch.as_tensor(
                    np.asarray(replacement), dtype=activation.dtype, device=activation.device
                )
                if value.ndim == 2:
                    value = value.unsqueeze(0).expand(activation.shape[0], -1, -1)
                width = min(value.shape[1], activation.shape[1])
                patched = activation.clone()
                if positions is None:
                    patched[:, :width] = value[:, :width]
                else:
                    selected = torch.as_tensor(
                        positions[:width], dtype=torch.bool, device=activation.device
                    )
                    index = torch.nonzero(selected, as_tuple=True)[0]
                    patched[:, index] = value[:, index]
                return patched

            return hook

        hooks = [(self._site(layer), make_hook(value)) for layer, value in patches.items()]
        with torch.no_grad():
            logits = self.model.run_with_hooks(tokens, fwd_hooks=hooks)
        return logits, {"input_ids": tokens}

    def __repr__(self) -> str:
        return (
            f"TransformerLensBackend({self.name!r}, layers={self.n_layers}, "
            f"d={self.d_model}, fold_ln={self.fold_ln})"
        )
