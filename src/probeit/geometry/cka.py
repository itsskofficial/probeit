"""Centered kernel alignment, with a null and an interval.

CKA compares the *similarity structure* of two representations without needing
neurons to correspond. It is invariant to orthogonal transformation and to
isotropic scaling, which is what makes it usable across layers and models.

CKA is normally reported as a bare number, which leaves two questions
unanswered: how much of the score is structure rather than the gross geometry
any two activation matrices share, and how much would it move on a different
sample of the same size? This module answers both by default.

**The null.** :func:`cka` compares one class against another *example by
example*, aligned by group. The null permutes that correspondence: same two sets
of activations, random re-pairing. A p-value therefore answers "is the matched
alignment more similar than an arbitrary one?", not "is CKA greater than zero" --
which is nearly always true and nearly always uninformative.

**The interval.** Jackknife rather than bootstrap. Resampling with replacement
puts duplicate rows into the sample, and a duplicate is perfectly similar to
itself, so a bootstrapped CKA is biased upward by the resampling scheme.

Both run off precomputed ``n x n`` kernel matrices, so 1000 permutations cost
about as much as computing CKA twice. Two further cautions kept from before:

* **Linear CKA is dominated by a few high-variance directions** at the sample
  sizes typical of probing work. ``method="debiased"`` uses the unbiased HSIC
  estimator (Song et al., 2012; Nguyen et al., 2021); a large gap between the
  two is a warning sign.
* **CKA is associational.** Two representations being geometrically similar says
  nothing about whether the model uses either of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from probeit.activations import Activations
from probeit.data.dataset import ContrastiveDataset
from probeit.stats.tests import benjamini_hochberg, jackknife_ci

__all__ = ["CKAResult", "cka", "debiased_cka", "linear_cka", "rbf_cka"]

_METHODS = ("linear", "debiased", "rbf")


# -- kernels ----------------------------------------------------------------


def _center_examples(matrix: np.ndarray) -> np.ndarray:
    return matrix - matrix.mean(axis=0, keepdims=True)


def _center_gram(gram: np.ndarray) -> np.ndarray:
    """``H G H`` with ``H = I - 11^T/n``, done without forming ``H``."""
    row = gram.mean(axis=0, keepdims=True)
    col = gram.mean(axis=1, keepdims=True)
    return gram - row - col + gram.mean()


def _raw_gram(x: np.ndarray, method: str, threshold: float = 1.0) -> np.ndarray:
    """Uncentred ``n x n`` kernel, so subsets can be re-centred by indexing.

    For the linear and debiased variants this is ``X X^T``: centring the
    features of a subset equals centring the corresponding sub-Gram, which is
    what makes the jackknife an ``n x n`` operation rather than an ``n x d`` one.

    For the RBF variant the kernel depends only on pairwise distances, and
    distances are translation invariant, so the raw and feature-centred kernels
    coincide. The bandwidth is fixed from the full sample; recomputing it per
    subset would change the estimator between resamples.
    """
    x = np.asarray(x, dtype=float)
    if method in ("linear", "debiased"):
        return x @ x.T
    if method == "rbf":
        squared = np.sum(x**2, axis=1)
        distances = squared[:, None] + squared[None, :] - 2 * x @ x.T
        np.maximum(distances, 0.0, out=distances)
        positive = distances[distances > 0]
        median = np.median(positive) if positive.size else 1.0
        return np.exp(-distances / (2 * max(threshold**2 * median, 1e-12)))
    raise ValueError(f"unknown method {method!r}; expected one of {_METHODS}")


def _unbiased_hsic(k: np.ndarray, ell: np.ndarray) -> float:
    """Unbiased HSIC estimator; ``k`` and ``ell`` are Gram matrices."""
    n = k.shape[0]
    if n < 4:
        raise ValueError("the unbiased HSIC estimator needs at least 4 examples")
    k = k.copy()
    ell = ell.copy()
    np.fill_diagonal(k, 0.0)
    np.fill_diagonal(ell, 0.0)

    term_trace = float(np.sum(k * ell))
    term_totals = float(k.sum() * ell.sum()) / ((n - 1) * (n - 2))
    term_cross = 2.0 * float(k.sum(axis=0) @ ell.sum(axis=0)) / (n - 2)
    return (term_trace + term_totals - term_cross) / (n * (n - 3))


def _cka_from_grams(kc: np.ndarray, lc: np.ndarray, method: str) -> float:
    if method == "debiased":
        numerator = _unbiased_hsic(kc, lc)
        denominator = np.sqrt(max(_unbiased_hsic(kc, kc), 0.0) * max(_unbiased_hsic(lc, lc), 0.0))
    else:
        numerator = float(np.sum(kc * lc))
        denominator = float(np.linalg.norm(kc, "fro") * np.linalg.norm(lc, "fro"))
    return 0.0 if denominator == 0 else float(numerator / denominator)


# -- public pairwise functions ----------------------------------------------


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Plug-in linear CKA in ``[0, 1]``.

    ``CKA(X, Y) = ||X^T Y||_F^2 / (||X^T X||_F ||Y^T Y||_F)`` on column-centred
    matrices, which is algebraically identical to the centred-Gram form used
    internally.
    """
    return _pairwise(x, y, "linear")


def debiased_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA built on the unbiased HSIC estimator.

    Unlike :func:`linear_cka` this is not bounded to ``[0, 1]`` and can go
    slightly negative when the true alignment is near zero -- that is the
    estimator being honest, not a bug.
    """
    return _pairwise(x, y, "debiased")


def rbf_cka(x: np.ndarray, y: np.ndarray, threshold: float = 1.0) -> float:
    """CKA with an RBF kernel; bandwidth is ``threshold`` x the median distance."""
    return _pairwise(x, y, "rbf", threshold)


def _pairwise(x: np.ndarray, y: np.ndarray, method: str, threshold: float = 1.0) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"need the same number of examples, got {x.shape[0]} and {y.shape[0]}")
    xc, yc = _center_examples(x), _center_examples(y)
    kc = _center_gram(_raw_gram(xc, method, threshold))
    lc = _center_gram(_raw_gram(yc, method, threshold))
    return _cka_from_grams(kc, lc, method)


# -- layerwise result -------------------------------------------------------


@dataclass
class CKAResult:
    """Layerwise CKA between one reference class and every other class."""

    layers: list[int]
    reference: str
    comparisons: list[str]
    values: dict[str, np.ndarray]
    method: str
    dataset_name: str
    n_examples: int

    ci_low: dict[str, np.ndarray] = field(default_factory=dict)
    ci_high: dict[str, np.ndarray] = field(default_factory=dict)
    p_values: dict[str, np.ndarray] = field(default_factory=dict)
    q_values: dict[str, np.ndarray] = field(default_factory=dict)
    significant: dict[str, np.ndarray] = field(default_factory=dict)
    null_mean: dict[str, np.ndarray] = field(default_factory=dict)

    n_permutations: int = 0
    alpha: float = 0.05
    correction: str = "fdr_bh"

    @property
    def has_statistics(self) -> bool:
        return bool(self.p_values)

    def table(self):
        import pandas as pd

        frame = pd.DataFrame({"layer": self.layers})
        for name in self.comparisons:
            prefix = f"{self.reference}_vs_{name}"
            frame[f"{prefix}"] = self.values[name]
            if self.has_statistics:
                frame[f"{prefix}_ci_low"] = self.ci_low[name]
                frame[f"{prefix}_ci_high"] = self.ci_high[name]
                frame[f"{prefix}_null"] = self.null_mean[name]
                frame[f"{prefix}_q"] = self.q_values[name]
                frame[f"{prefix}_sig"] = self.significant[name]
        return frame

    def summary(self) -> str:
        lines = [f"CKA[{self.method}]  reference={self.reference!r}  {self.dataset_name}"]
        if self.has_statistics:
            lines.append(
                f"  {self.n_permutations} permutations of the example pairing, "
                f"{self.correction} at alpha={self.alpha}, jackknife intervals"
            )
        for name in self.comparisons:
            series = self.values[name]
            line = (
                f"  vs {name:<12} {series[0]:.5f} (L{self.layers[0]}) "
                f"-> {series[-1]:.5f} (L{self.layers[-1]})"
            )
            if self.has_statistics:
                n_significant = int(self.significant[name].sum())
                line += (
                    f"   null~{self.null_mean[name].mean():.3f}, "
                    f"{n_significant}/{len(self.layers)} layers beat it"
                )
            lines.append(line)
        if self.has_statistics and not any(v.any() for v in self.significant.values()):
            lines.append(
                "  ! no layer exceeds the re-pairing null: these scores reflect the gross "
                "geometry the two sets share, not their matched structure"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CKAResult({self.method}, ref={self.reference!r}, {len(self.layers)} layers, "
            f"{'with' if self.has_statistics else 'no'} statistics)"
        )


def cka(
    activations: Activations,
    dataset: ContrastiveDataset,
    *,
    reference: int | str = 0,
    method: str = "linear",
    layers: list[int] | None = None,
    max_per_class: int | None = None,
    n_permutations: int = 1000,
    confidence_interval: bool = True,
    alpha: float = 0.05,
    correction: str = "fdr_bh",
    seed: int = 0,
) -> CKAResult:
    """Compare the reference class's geometry against every other class, layer by layer.

    Classes are aligned by position: the ``i``-th reference example is paired
    with the ``i``-th example of the comparison class, after both are ordered by
    group. This is only meaningful for datasets built from matched groups --
    which is exactly what ``group_ids`` records.

    Parameters
    ----------
    n_permutations:
        Permutations of the example pairing for the null. ``0`` skips the test
        and returns bare values.
    confidence_interval:
        Jackknife interval over examples. Costs ``n`` extra kernel evaluations
        per layer and comparison, all on precomputed ``n x n`` matrices.
    correction:
        ``"fdr_bh"`` (default) or ``"none"``, applied across layers.
    """
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {_METHODS}")
    if activations.is_token_level:
        raise ValueError("cka() needs pooled activations; call Activations.pool() first")

    reference_index = (
        dataset.label_names.index(reference) if isinstance(reference, str) else int(reference)
    )
    reference_name = dataset.label_names[reference_index]

    indices = _aligned_class_indices(dataset, max_per_class, seed)
    reference_rows = indices[reference_index]
    comparison_names = [n for i, n in enumerate(dataset.label_names) if i != reference_index]

    target_layers = layers if layers is not None else list(activations.layers)
    rng = np.random.default_rng(seed)

    n_used = min(
        len(reference_rows),
        *(len(indices[i]) for i in range(dataset.n_classes) if i != reference_index),
    )

    values = {name: np.empty(len(target_layers)) for name in comparison_names}
    ci_low = {name: np.empty(len(target_layers)) for name in comparison_names}
    ci_high = {name: np.empty(len(target_layers)) for name in comparison_names}
    p_values = {name: np.empty(len(target_layers)) for name in comparison_names}
    null_mean = {name: np.empty(len(target_layers)) for name in comparison_names}

    for position, layer in enumerate(target_layers):
        features = activations.layer(layer)
        reference_block = _center_examples(features[reference_rows[:n_used]].astype(float))
        reference_gram = _raw_gram(reference_block, method)
        reference_centred = _center_gram(reference_gram)

        for class_index, name in enumerate(dataset.label_names):
            if class_index == reference_index:
                continue
            other_block = _center_examples(features[indices[class_index][:n_used]].astype(float))
            other_gram = _raw_gram(other_block, method)
            other_centred = _center_gram(other_gram)

            values[name][position] = _cka_from_grams(reference_centred, other_centred, method)

            if confidence_interval and n_used >= 5:

                def cka_on(
                    idx: np.ndarray,
                    k: np.ndarray = reference_gram,
                    ell: np.ndarray = other_gram,
                ) -> float:
                    return _cka_from_grams(
                        _center_gram(k[np.ix_(idx, idx)]),
                        _center_gram(ell[np.ix_(idx, idx)]),
                        method,
                    )

                interval = jackknife_ci(cka_on, n_used)
                ci_low[name][position] = interval.low
                ci_high[name][position] = interval.high
            else:
                ci_low[name][position] = np.nan
                ci_high[name][position] = np.nan

            if n_permutations > 0:
                null = np.empty(n_permutations)
                for i in range(n_permutations):
                    order = rng.permutation(n_used)
                    null[i] = _cka_from_grams(
                        reference_centred, other_centred[np.ix_(order, order)], method
                    )
                observed = values[name][position]
                p_values[name][position] = (int((null >= observed).sum()) + 1) / (
                    n_permutations + 1
                )
                null_mean[name][position] = float(null.mean())
            else:
                p_values[name][position] = np.nan
                null_mean[name][position] = np.nan

    q_values: dict[str, np.ndarray] = {}
    significant: dict[str, np.ndarray] = {}
    if n_permutations > 0:
        for name in comparison_names:
            if correction == "fdr_bh":
                rejected, q = benjamini_hochberg(p_values[name], alpha=alpha)
            elif correction == "none":
                q = p_values[name].copy()
                rejected = q <= alpha
            else:
                raise ValueError(f"unknown correction {correction!r}; expected 'fdr_bh' or 'none'")
            q_values[name], significant[name] = q, rejected

    return CKAResult(
        layers=list(target_layers),
        reference=reference_name,
        comparisons=comparison_names,
        values=values,
        method=method,
        dataset_name=str(dataset.meta.get("name", "<unnamed>")),
        n_examples=n_used,
        ci_low=ci_low if confidence_interval else {},
        ci_high=ci_high if confidence_interval else {},
        p_values=p_values if n_permutations > 0 else {},
        q_values=q_values,
        significant=significant,
        null_mean=null_mean if n_permutations > 0 else {},
        n_permutations=n_permutations,
        alpha=alpha,
        correction=correction,
    )


def _aligned_class_indices(
    dataset: ContrastiveDataset, max_per_class: int | None, seed: int
) -> dict[int, np.ndarray]:
    """Row indices per class, ordered by group so classes line up example-wise."""
    rng = np.random.default_rng(seed)
    out: dict[int, np.ndarray] = {}
    for class_index in range(dataset.n_classes):
        rows = np.flatnonzero(dataset.labels == class_index)
        rows = rows[np.argsort(dataset.group_ids[rows], kind="stable")]
        if max_per_class is not None and len(rows) > max_per_class:
            keep = np.sort(rng.choice(len(rows), size=max_per_class, replace=False))
            rows = rows[keep]
        out[class_index] = rows
    return out
