"""Low-dimensional projections and cluster separation, with a null and an interval.

PCA scatter plots of activations are the most persuasive and least informative
figure in interpretability. Two components of a 768-dimensional space chosen to
maximise variance will often look beautifully clustered whether or not the
classes are separable, because the eye reads any visible structure as strong
structure.

So this module never returns a projection without three numbers beside it:

* the **silhouette**, computed in the full space rather than in the
  variance-maximising 2-D view, because scoring separation on the components
  chosen to maximise it would be circular;
* a **permutation p-value** from shuffled labels, so "is 0.06 more than nothing?"
  has an answer. A silhouette has no natural zero -- its null depends on the
  number of classes, the class sizes and the dimensionality -- so the only
  honest reference is the label-shuffled distribution on this same data;
* a **jackknife interval**, so a difference between layers can be judged.

Everything runs off one precomputed pairwise distance matrix per layer, which
is what makes a permutation test affordable here at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from probeit.activations import Activations
from probeit.data.dataset import ContrastiveDataset
from probeit.stats.tests import benjamini_hochberg, jackknife_ci

__all__ = ["LayerProjection", "ProjectionResult", "project", "separation"]


@dataclass
class LayerProjection:
    layer: int
    coordinates: np.ndarray
    explained_variance_ratio: np.ndarray
    silhouette: float
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    p_value: float = float("nan")
    q_value: float = float("nan")
    significant: bool = False
    null_mean: float = float("nan")

    @property
    def total_explained(self) -> float:
        return float(self.explained_variance_ratio.sum())


@dataclass
class ProjectionResult:
    layers: list[int]
    projections: list[LayerProjection]
    labels: np.ndarray
    label_names: list[str]
    n_components: int
    metric: str
    dataset_name: str
    n_permutations: int = 0
    alpha: float = 0.05
    correction: str = "fdr_bh"

    def by_layer(self, layer: int) -> LayerProjection:
        for projection in self.projections:
            if projection.layer == layer:
                return projection
        raise KeyError(f"layer {layer} not projected; available: {self.layers}")

    @property
    def silhouettes(self) -> np.ndarray:
        return np.array([p.silhouette for p in self.projections])

    @property
    def has_statistics(self) -> bool:
        return self.n_permutations > 0

    def table(self):
        import pandas as pd

        frame = pd.DataFrame(
            {
                "layer": self.layers,
                "silhouette": self.silhouettes,
                "explained_variance": [p.total_explained for p in self.projections],
            }
        )
        if self.has_statistics:
            frame["ci_low"] = [p.ci_low for p in self.projections]
            frame["ci_high"] = [p.ci_high for p in self.projections]
            frame["null"] = [p.null_mean for p in self.projections]
            frame["q"] = [p.q_value for p in self.projections]
            frame["sig"] = [p.significant for p in self.projections]
        return frame

    def summary(self) -> str:
        lines = [f"PCA projection ({self.n_components}D, silhouette metric={self.metric})"]
        if self.has_statistics:
            lines.append(
                f"  {self.n_permutations} label permutations, {self.correction} "
                f"at alpha={self.alpha}, jackknife intervals"
            )
        for projection in self.projections:
            line = (
                f"  L{projection.layer:<3} silhouette {projection.silhouette:+.4f}  "
                f"explained {projection.total_explained:.1%}"
            )
            if self.has_statistics:
                mark = "significant" if projection.significant else "n.s."
                line += f"  null {projection.null_mean:+.4f}  q={projection.q_value:.3g}  {mark}"
            lines.append(line)
        if self.has_statistics and not any(p.significant for p in self.projections):
            lines.append(
                "  ! no layer separates classes better than shuffled labels do. "
                "Any visible clustering in the projection is not evidence."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"ProjectionResult({len(self.layers)} layers, {self.n_components}D)"


def project(
    activations: Activations,
    dataset: ContrastiveDataset,
    *,
    layers: list[int] | None = None,
    n_components: int = 2,
    standardize: bool = True,
    metric: str = "cosine",
    n_permutations: int = 1000,
    confidence_interval: bool = True,
    alpha: float = 0.05,
    correction: str = "fdr_bh",
    seed: int = 42,
) -> ProjectionResult:
    """PCA-project each layer and score how separated the classes really are.

    Parameters
    ----------
    n_permutations:
        Label shuffles for the silhouette null. ``0`` skips the test.
    confidence_interval:
        Jackknife interval over examples, from the same distance matrix.
    """
    if activations.is_token_level:
        raise ValueError("project() needs pooled activations; call Activations.pool() first")

    target_layers = layers if layers is not None else list(activations.layers)
    labels = np.asarray(dataset.labels)
    n = len(labels)
    rng = np.random.default_rng(seed)

    projections: list[LayerProjection] = []
    raw_p_values: list[float] = []

    for layer in target_layers:
        features = activations.layer(layer).astype(float)
        scaled = StandardScaler().fit_transform(features) if standardize else features

        pca = PCA(n_components=min(n_components, scaled.shape[1]), random_state=seed)
        coordinates = pca.fit_transform(scaled)

        # One distance matrix per layer; the null and the interval both reuse it.
        distances = squareform(pdist(scaled, metric=metric))
        observed = _silhouette_from_distances(distances, labels)

        low = high = float("nan")
        if confidence_interval and n > len(np.unique(labels)) + 2:

            def silhouette_on(idx: np.ndarray, d: np.ndarray = distances) -> float:
                return _silhouette_from_distances(d[np.ix_(idx, idx)], labels[idx])

            interval = jackknife_ci(silhouette_on, n)
            low, high = interval.low, interval.high

        p_value = null_mean = float("nan")
        if n_permutations > 0:
            null = np.empty(n_permutations)
            for i in range(n_permutations):
                null[i] = _silhouette_from_distances(distances, rng.permutation(labels))
            p_value = (int((null >= observed).sum()) + 1) / (n_permutations + 1)
            null_mean = float(np.nanmean(null))

        raw_p_values.append(p_value)
        projections.append(
            LayerProjection(
                layer=layer,
                coordinates=coordinates,
                explained_variance_ratio=pca.explained_variance_ratio_,
                silhouette=observed,
                ci_low=low,
                ci_high=high,
                p_value=p_value,
                null_mean=null_mean,
            )
        )

    if n_permutations > 0:
        p_array = np.array(raw_p_values, dtype=float)
        if correction == "fdr_bh":
            rejected, q_values = benjamini_hochberg(p_array, alpha=alpha)
        elif correction == "none":
            q_values = p_array.copy()
            rejected = q_values <= alpha
        else:
            raise ValueError(f"unknown correction {correction!r}; expected 'fdr_bh' or 'none'")
        for projection, q, is_significant in zip(projections, q_values, rejected, strict=True):
            projection.q_value = float(q)
            projection.significant = bool(is_significant)

    return ProjectionResult(
        layers=list(target_layers),
        projections=projections,
        labels=labels,
        label_names=list(dataset.label_names),
        n_components=n_components,
        metric=metric,
        dataset_name=str(dataset.meta.get("name", "<unnamed>")),
        n_permutations=n_permutations,
        alpha=alpha,
        correction=correction,
    )


def _silhouette_from_distances(distances: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2 or len(labels) <= len(np.unique(labels)):
        return float("nan")
    return float(silhouette_score(distances, labels, metric="precomputed"))


def separation(features: np.ndarray, labels: np.ndarray, metric: str = "cosine") -> float:
    """Silhouette score of the class assignment in the given feature space.

    Roughly: +1 means tight, well-separated classes, 0 means overlapping,
    negative means examples sit closer to another class than their own. Bare
    number with no null -- use :func:`project` when you intend to report it.
    """
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2 or len(labels) <= len(np.unique(labels)):
        return float("nan")
    return float(silhouette_score(features, labels, metric=metric))
