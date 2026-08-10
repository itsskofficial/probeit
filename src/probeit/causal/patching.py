"""Activation patching, with the lexical-transfer control built in.

Patching replaces part of a model's residual stream on one input with the
values it took on another, and measures what happens to an outcome. It is the
standard tool for asking whether a representation is *used* rather than merely
present.

The failure mode this module is built around: replacing the whole residual
stream at a layer transfers everything at once -- the property you care about,
but also the words, the syntax and the positions. A big effect at layer 0 is
then entirely expected, because layer 0 is mostly token identity, and it is not
evidence of a mechanism.

So ``scope`` is a required part of the story, not a footnote:

``whole``
    Every position. The usual thing, and the most confounded.
``non_cue``
    Every position **except** the ones carrying the surface cue recorded in
    ``dataset.lexical_keys``. If the effect survives here, it is not simple
    lexical transfer.
``cue``
    Only the cue positions. The complement of ``non_cue``; run both and compare.
``last``
    The final token only.

Reporting ``whole`` alone is how a lexical effect gets published as a circuit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from probeit.causal.metrics import Metric, logit_diff
from probeit.data.dataset import ContrastiveDataset
from probeit.stats.tests import benjamini_hochberg, bootstrap_ci, sign_flip_null

__all__ = ["PatchingResult", "patch"]

SCOPES = ("whole", "non_cue", "cue", "last")


@dataclass
class PatchingResult:
    layers: list[int]
    effects: np.ndarray
    effect_stds: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    per_pair: np.ndarray
    baseline: float
    scope: str
    metric_name: str
    source_class: str
    target_class: str
    n_pairs: int
    dataset_name: str
    model_name: str
    p_values: np.ndarray | None = None
    q_values: np.ndarray | None = None
    significant: np.ndarray | None = None
    n_permutations: int = 0
    alpha: float = 0.05
    correction: str = "fdr_bh"

    @property
    def has_statistics(self) -> bool:
        return self.p_values is not None

    @property
    def peak_layer(self) -> int:
        return self.layers[int(np.argmax(np.abs(self.effects)))]

    @property
    def peak_effect(self) -> float:
        return float(self.effects[int(np.argmax(np.abs(self.effects)))])

    @property
    def significant_layers(self) -> list[int]:
        """Layers whose effect survives the sign-flip null and FDR correction."""
        if self.significant is None:
            return []
        return [layer for layer, flag in zip(self.layers, self.significant, strict=True) if flag]

    @property
    def early_layer_dominant(self) -> bool:
        """Whether the largest effect sits in the first quarter of the network.

        If it does, and the scope is ``whole``, the most likely explanation is
        lexical transfer rather than a downstream mechanism -- early layers are
        largely token identity.
        """
        peak_index = int(np.argmax(np.abs(self.effects)))
        return peak_index < max(1, len(self.layers) // 4)

    def table(self):
        import pandas as pd

        frame = pd.DataFrame(
            {
                "layer": self.layers,
                "effect": self.effects,
                "std": self.effect_stds,
                "ci_low": self.ci_low,
                "ci_high": self.ci_high,
            }
        )
        if self.has_statistics:
            frame["p"] = self.p_values
            frame["q"] = self.q_values
            frame["sig"] = self.significant
        return frame

    def summary(self) -> str:
        lines = [
            f"patching[{self.scope}]  {self.dataset_name}  on  {self.model_name}",
            f"  {self.source_class} -> {self.target_class}, {self.n_pairs} matched pairs",
            f"  metric   {self.metric_name}  (baseline {self.baseline:+.5f})",
            f"  peak     {self.peak_effect:+.5f} at layer {self.peak_layer}",
        ]
        if self.has_statistics:
            surviving = self.significant_layers
            lines.append(
                f"  null     {self.n_permutations} sign flips, {self.correction} "
                f"at alpha={self.alpha}"
            )
            lines.append(
                f"  survive  {len(surviving)}/{len(self.layers)} layers"
                + (f"  {surviving}" if surviving else "")
            )
            if not surviving:
                lines.append(
                    "  ! no layer's effect is distinguishable from zero across pairs. "
                    "With this few pairs that is a statement about power as much as "
                    "about the model."
                )
        if self.early_layer_dominant and self.scope == "whole":
            lines.append(
                "  ! the largest effect is in the earliest layers under scope='whole'. "
                "Re-run with scope='non_cue' before reading this as a mechanism."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"PatchingResult({self.scope}, peak={self.peak_effect:+.4f} "
            f"@L{self.peak_layer}, n={self.n_pairs})"
        )


def patch(
    model: Any,
    dataset: ContrastiveDataset,
    *,
    source: int | str = 1,
    target: int | str = 0,
    metric: Metric | None = None,
    scope: str = "whole",
    layers: Any = "all",
    n_pairs: int = 20,
    max_length: int = 64,
    n_boot: int = 1000,
    n_permutations: int = 10_000,
    alpha: float = 0.05,
    correction: str = "fdr_bh",
    seed: int = 0,
) -> PatchingResult:
    """Replace target-run residuals with source-run residuals, layer by layer.

    Pairs are drawn from ``dataset.group_ids``: a group containing both a
    source-class and a target-class example is a matched pair. That is what
    makes the comparison controlled -- patching between unrelated sentences
    measures the difference between the sentences, not the property.

    Parameters
    ----------
    n_permutations:
        Sign flips for the null. Under the null that the intervention did
        nothing, the sign of each pair's effect is arbitrary, so randomly
        flipping signs gives the null distribution of the mean. Assumes only
        symmetry about zero, not normality -- which matters, because a
        patching study typically has 8 to 20 pairs and a t-test on that is
        doing a lot of unstated work. ``0`` skips the test.
    correction:
        Applied across layers. A 12-layer sweep is 12 tests, and "the effect
        was significant at layer 9" means very little uncorrected.
    """
    from probeit.backends.base import resolve_layers

    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES}")
    if metric is None:
        metric = logit_diff(" yes", " no")

    source_index = dataset.label_names.index(source) if isinstance(source, str) else int(source)
    target_index = dataset.label_names.index(target) if isinstance(target, str) else int(target)

    pairs = _matched_pairs(dataset, source_index, target_index, n_pairs, seed)
    if not pairs:
        raise ValueError(
            f"no group contains both {dataset.label_names[source_index]!r} and "
            f"{dataset.label_names[target_index]!r}. Patching needs matched pairs; "
            "check that group_ids link the two classes."
        )

    resolved = [int(layer) for layer in resolve_layers(layers, model.n_layers)]

    per_pair = np.zeros((len(pairs), len(resolved)))
    baselines = np.zeros(len(pairs))

    for pair_index, (source_row, target_row) in enumerate(pairs):
        source_text = dataset.texts[source_row]
        target_text = dataset.texts[target_row]

        source_acts = model.cache(
            [source_text], resolved, token_level=True, max_length=max_length, batch_size=1
        )

        clean_logits, clean_encoded = model.run_with_patch([target_text], {}, max_length=max_length)
        baseline = float(metric(clean_logits.logits, clean_encoded, model.tokenizer)[0])
        baselines[pair_index] = baseline

        positions = _scope_mask(model, dataset, target_row, scope, max_length)

        for layer_index, layer in enumerate(resolved):
            replacement = source_acts.values[0, layer_index]  # (T, d)
            patched_logits, patched_encoded = model.run_with_patch(
                [target_text],
                {layer: replacement},
                max_length=max_length,
                positions=positions,
            )
            value = float(metric(patched_logits.logits, patched_encoded, model.tokenizer)[0])
            per_pair[pair_index, layer_index] = value - baseline

    effects = per_pair.mean(axis=0)
    stds = per_pair.std(axis=0)
    ci_low = np.empty(len(resolved))
    ci_high = np.empty(len(resolved))
    for layer_index in range(len(resolved)):
        interval = bootstrap_ci(per_pair[:, layer_index], n_resamples=n_boot, seed=seed)
        ci_low[layer_index] = interval.low
        ci_high[layer_index] = interval.high

    p_values = q_values = significant = None
    if n_permutations > 0 and len(pairs) >= 2:
        p_values = np.array(
            [
                sign_flip_null(
                    per_pair[:, layer_index],
                    n_permutations=n_permutations,
                    seed=seed + layer_index,
                    alternative="two-sided",
                ).p_value
                for layer_index in range(len(resolved))
            ]
        )
        if correction == "fdr_bh":
            significant, q_values = benjamini_hochberg(p_values, alpha=alpha)
        elif correction == "none":
            q_values = p_values.copy()
            significant = q_values <= alpha
        else:
            raise ValueError(f"unknown correction {correction!r}; expected 'fdr_bh' or 'none'")

    return PatchingResult(
        layers=resolved,
        effects=effects,
        effect_stds=stds,
        ci_low=ci_low,
        ci_high=ci_high,
        per_pair=per_pair,
        baseline=float(baselines.mean()),
        scope=scope,
        metric_name=metric.name,
        source_class=dataset.label_names[source_index],
        target_class=dataset.label_names[target_index],
        n_pairs=len(pairs),
        dataset_name=str(dataset.meta.get("name", "<unnamed>")),
        model_name=str(getattr(model, "name", "<unknown>")),
        p_values=p_values,
        q_values=q_values,
        significant=significant,
        n_permutations=n_permutations if p_values is not None else 0,
        alpha=alpha,
        correction=correction,
    )


def _matched_pairs(
    dataset: ContrastiveDataset, source: int, target: int, n_pairs: int, seed: int
) -> list[tuple[int, int]]:
    """One (source_row, target_row) per group that contains both classes."""
    rng = np.random.default_rng(seed)
    pairs: list[tuple[int, int]] = []
    for group in np.unique(dataset.group_ids):
        rows = np.flatnonzero(dataset.group_ids == group)
        source_rows = rows[dataset.labels[rows] == source]
        target_rows = rows[dataset.labels[rows] == target]
        if len(source_rows) and len(target_rows):
            pairs.append((int(source_rows[0]), int(target_rows[0])))
    if len(pairs) > n_pairs:
        chosen = rng.choice(len(pairs), size=n_pairs, replace=False)
        pairs = [pairs[i] for i in sorted(chosen)]
    return pairs


def _scope_mask(
    model: Any, dataset: ContrastiveDataset, row: int, scope: str, max_length: int
) -> np.ndarray | None:
    """Boolean mask over token positions selecting what may be replaced."""
    if scope == "whole":
        return None

    tokens = model.token_strings(dataset.texts[row], max_length=max_length)
    length = len(tokens)

    if scope == "last":
        mask = np.zeros(length, dtype=bool)
        if length:
            mask[-1] = True
        return mask

    cue = np.zeros(length, dtype=bool)
    if dataset.lexical_keys is not None:
        parts = {
            part.strip().lower()
            for chunk in dataset.lexical_keys[row].split("+")
            for part in chunk.split()
            if part.strip()
        }
        for position, token in enumerate(tokens):
            if token.strip().lower().strip(".,!?") in parts:
                cue[position] = True

    return cue if scope == "cue" else ~cue
