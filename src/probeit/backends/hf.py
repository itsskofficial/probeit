"""Raw Hugging Face backend.

Uses the model exactly as ``transformers`` implements it -- no rewriting, no
weight folding -- and reads the residual stream through ``output_hidden_states``
for extraction and through forward hooks for intervention. That keeps numbers
comparable with anything else built on ``transformers``, at the cost of not
having TransformerLens's per-component hook surface.

Covers any decoder-only architecture that exposes its blocks as a
``ModuleList``: GPT-2, Pythia/NeoX, Llama, Qwen, Gemma, Mistral, Phi, OLMo, OPT.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from probeit.activations import Activations
from probeit.backends.base import EMBED, resolve_layers

__all__ = ["HFBackend"]

_BLOCK_PATHS = (
    "model.layers",  # llama, qwen, mistral, gemma, phi3, olmo
    "transformer.h",  # gpt2, gptj, falcon
    "gpt_neox.layers",  # pythia, neox
    "model.decoder.layers",  # opt
    "transformer.blocks",  # mpt
    "layers",
)


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "the Hugging Face backend needs torch: pip install 'probeit[hf]'"
        ) from exc
    return torch


class HFBackend:
    """A ``transformers`` model wrapped for probing and patching."""

    def __init__(
        self,
        model_id: str,
        *,
        revision: str = "main",
        device: str | None = None,
        dtype: str = "float32",
        trust_remote_code: bool = False,
    ) -> None:
        torch = _torch()
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "the Hugging Face backend needs transformers: pip install 'probeit[hf]'"
            ) from exc

        self.name = model_id
        self.revision = revision
        self.dtype_name = dtype
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval().to(self.device)

        self.blocks, self.block_path = self._find_blocks()
        self.n_layers = len(self.blocks)
        self.d_model = int(self._infer_d_model())

    # -- introspection ------------------------------------------------------

    def _find_blocks(self):
        for path in _BLOCK_PATHS:
            target: Any = self.model
            for part in path.split("."):
                target = getattr(target, part, None)
                if target is None:
                    break
            if target is not None and hasattr(target, "__len__") and len(target) > 0:
                return target, path
        raise RuntimeError(
            f"could not locate the transformer blocks of {self.name!r}. "
            f"Tried: {', '.join(_BLOCK_PATHS)}. Pass a TransformerLens model instead, "
            "or open an issue with the architecture name."
        )

    def _infer_d_model(self) -> int:
        config = self.model.config
        for attribute in ("hidden_size", "n_embd", "d_model", "hidden_dim"):
            value = getattr(config, attribute, None)
            if value:
                return value
        raise RuntimeError(f"could not infer d_model for {self.name!r}")

    def token_strings(self, text: str, max_length: int = 128) -> list[str]:
        ids = self.tokenizer(text, truncation=True, max_length=max_length)["input_ids"]
        return [str(self.tokenizer.decode([i])) for i in ids]

    # -- extraction ---------------------------------------------------------

    def cache(
        self,
        texts: list[str],
        layers: list[int | str] | str | None = "all",
        *,
        token_level: bool = False,
        max_length: int = 128,
        batch_size: int = 8,
    ) -> Activations:
        torch = _torch()
        resolved = resolve_layers(layers, self.n_layers)
        # hidden_states[0] is the embedding output; block i is hidden_states[i+1].
        indices = [0 if layer == EMBED else int(layer) + 1 for layer in resolved]

        pooled_batches: list[np.ndarray] = []
        token_batches: list[np.ndarray] = []
        mask_batches: list[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoded, output_hidden_states=True)

            hidden = torch.stack([outputs.hidden_states[i] for i in indices], dim=1)
            hidden = hidden.float().cpu().numpy()  # (b, n_layers, T, d)
            mask = encoded["attention_mask"].cpu().numpy().astype(bool)

            if token_level:
                token_batches.append(hidden)
                mask_batches.append(mask)
            else:
                weights = mask[:, None, :, None]
                total = (hidden * weights).sum(axis=2)
                count = weights.sum(axis=2)
                pooled_batches.append(total / np.maximum(count, 1e-12))
                mask_batches.append(mask)

        meta = {
            "model": self.name,
            "revision": self.revision,
            "backend": "hf",
            "dtype": self.dtype_name,
            "device": self.device,
            "max_length": max_length,
            "n_model_layers": self.n_layers,
        }

        if token_level:
            width = max(a.shape[2] for a in token_batches)
            padded = [
                np.pad(a, ((0, 0), (0, 0), (0, width - a.shape[2]), (0, 0))) for a in token_batches
            ]
            masks = [np.pad(m, ((0, 0), (0, width - m.shape[1]))) for m in mask_batches]
            return Activations(
                values=np.concatenate(padded, axis=0),
                layers=list(resolved),
                pooling="none",
                mask=np.concatenate(masks, axis=0),
                meta=meta,
            )

        return Activations(
            values=np.concatenate(pooled_batches, axis=0),
            layers=list(resolved),
            pooling="mean",
            meta=meta,
        )

    # -- intervention -------------------------------------------------------

    def run_with_patch(
        self,
        texts: list[str],
        patches: dict[int, Any] | None = None,
        *,
        max_length: int = 128,
        positions: np.ndarray | None = None,
    ):
        """Forward pass with residual replacements at chosen blocks.

        ``patches`` maps a block index to an array shaped ``(batch, T, d)`` or
        ``(T, d)``. ``positions`` optionally restricts the replacement to a
        boolean mask over token positions -- the control that separates a
        genuine effect from wholesale lexical transfer.
        """
        torch = _torch()
        patches = patches or {}

        encoded = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to(self.device)
        length = encoded["input_ids"].shape[1]

        handles = []
        try:
            for layer, replacement in patches.items():
                handles.append(
                    self.blocks[layer].register_forward_hook(
                        self._make_hook(replacement, length, positions)
                    )
                )
            with torch.no_grad():
                outputs = self.model(**encoded)
        finally:
            for handle in handles:
                handle.remove()

        return outputs, encoded

    def _make_hook(self, replacement: Any, length: int, positions: np.ndarray | None):
        torch = _torch()

        def hook(_module, _inputs, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output

            value = torch.as_tensor(
                np.asarray(replacement), dtype=hidden.dtype, device=hidden.device
            )
            if value.ndim == 2:
                value = value.unsqueeze(0).expand(hidden.shape[0], -1, -1)

            width = min(value.shape[1], hidden.shape[1], length)
            patched = hidden.clone()
            if positions is None:
                patched[:, :width] = value[:, :width]
            else:
                selected = torch.as_tensor(
                    positions[:width], dtype=torch.bool, device=hidden.device
                )
                index = torch.nonzero(selected, as_tuple=True)[0]
                patched[:, index] = value[:, index]

            return (patched, *output[1:]) if is_tuple else patched

        return hook

    def __repr__(self) -> str:
        return (
            f"HFBackend({self.name!r}, layers={self.n_layers}, d={self.d_model}, "
            f"device={self.device}, dtype={self.dtype_name})"
        )
