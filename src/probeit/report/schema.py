"""The result record: a versioned, self-describing JSON document.

Every analysis in ``probeit`` serialises to one schema. That buys three things
that matter more than they sound:

* **Figures regenerate without a model.** Plotting reads records, never
  activations, so a reviewer can redraw every figure in a second on a laptop.
* **Results are diffable.** ``probeit verify`` compares a fresh run against a
  recorded one field by field, which is what makes reproduction a feature
  rather than a claim.
* **Provenance travels with the numbers.** Model revision, dtype, dataset hash,
  seeds, pipeline and library version are all in the file. A record that cannot
  say which model produced it is not a result.

Deliberately plain dataclasses and ``json`` -- no serialisation framework, so
the format stays readable and the core stays dependency-light.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"

__all__ = ["SCHEMA_VERSION", "ResultRecord", "load", "save", "serialize"]


def _jsonable(value: Any) -> Any:
    """Convert numpy, dataclass and callable structures into JSON-safe primitives.

    Configs legitimately contain callables -- a hypothesis RDM builder, an
    outcome metric. Those are recorded by name rather than dropped, so a record
    still says which RDM produced a correlation even though the function itself
    cannot be serialised.
    """
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return None if (np.isnan(value) or np.isinf(value)) else value
    if callable(value):
        return getattr(value, "__name__", None) or f"<callable {type(value).__name__}>"
    if hasattr(value, "__dict__") or hasattr(value, "__slots__"):
        return repr(value)
    return value


@dataclass
class ResultRecord:
    """One run's worth of results, plus everything needed to trust them."""

    results: list[dict[str, Any]] = field(default_factory=list)
    model: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    schema_version: str = SCHEMA_VERSION
    probeit_version: str = ""
    created_utc: str = ""
    environment: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.probeit_version:
            from probeit._version import __version__

            self.probeit_version = __version__
        if not self.created_utc:
            self.created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not self.environment:
            self.environment = {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
            }

    def kinds(self) -> list[str]:
        return [r.get("kind", "unknown") for r in self.results]

    def by_kind(self, kind: str) -> list[dict[str, Any]]:
        return [r for r in self.results if r.get("kind") == kind]

    def first(self, kind: str) -> dict[str, Any] | None:
        matches = self.by_kind(kind)
        return matches[0] if matches else None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def __repr__(self) -> str:
        return (
            f"ResultRecord(v{self.schema_version}, "
            f"model={self.model.get('name', '?')}, "
            f"dataset={self.dataset.get('name', '?')}, "
            f"results={self.kinds()})"
        )


# -- serialisation of analysis objects --------------------------------------


def serialize(obj: Any) -> dict[str, Any]:
    """Turn any ``probeit`` result object into a record entry."""
    name = type(obj).__name__
    handler = _HANDLERS.get(name)
    if handler is None:
        raise TypeError(
            f"don't know how to serialise {name}. Known result types: {sorted(_HANDLERS)}"
        )
    return _jsonable(handler(obj))


def _probe(result) -> dict[str, Any]:
    return {
        "kind": "probe",
        "pipeline": result.config.pipeline,
        "config": result.config.to_dict(),
        "dataset": result.dataset_name,
        "n_examples": result.n_examples,
        "n_classes": result.n_classes,
        "n_groups": result.n_groups,
        "d_model": result.d_model,
        "chance_accuracy": result.chance_accuracy,
        "control_available": result.control_available,
        "control_warning": result.control_warning,
        "diagnostics": result.diagnostics,
        "layers": result.layers,
        "accuracy": result.accuracies,
        "ci_low": [p.ci_low for p in result.per_layer],
        "ci_high": [p.ci_high for p in result.per_layer],
        "balanced_accuracy": [p.balanced_accuracy for p in result.per_layer],
        "control_accuracy": result.control_accuracies,
        "selectivity": result.selectivities,
        "selectivity_ci_low": [p.selectivity_ci_low for p in result.per_layer],
        "selectivity_ci_high": [p.selectivity_ci_high for p in result.per_layer],
        "confusion": [p.confusion for p in result.per_layer],
        "peak_accuracy": result.peak_accuracy,
        "best_layer": result.best_layer,
        "peak_selectivity": result.peak_selectivity,
    }


def _audit(result) -> dict[str, Any]:
    return {
        "kind": "audit",
        "dataset": result.dataset_name,
        "model": result.model_name,
        "n_examples": result.n_examples,
        "n_groups": result.n_groups,
        "n_classes": result.n_classes,
        "chance_accuracy": result.chance_accuracy,
        "legacy_peak": result.legacy_peak,
        "corrected_peak": result.corrected_peak,
        "leak": result.leak,
        "control_peak": result.control_peak,
        "peak_selectivity": result.peak_selectivity,
        "selectivity_at_best_layer": result.selectivity_at_best_layer,
        "verdict": result.verdict,
        "layers": result.corrected.layers,
        "legacy_by_layer": result.legacy.accuracies,
        "corrected_by_layer": result.corrected.accuracies,
        "control_by_layer": result.corrected.control_accuracies,
        "selectivity_by_layer": result.corrected.selectivities,
    }


def _cka(result) -> dict[str, Any]:
    payload = {
        "kind": "cka",
        "method": result.method,
        "dataset": result.dataset_name,
        "reference": result.reference,
        "comparisons": result.comparisons,
        "layers": result.layers,
        "n_examples": result.n_examples,
        "values": {name: result.values[name] for name in result.comparisons},
        "has_statistics": result.has_statistics,
        "n_permutations": result.n_permutations,
        "alpha": result.alpha,
        "correction": result.correction,
    }
    if result.has_statistics:
        payload |= {
            "p_values": result.p_values,
            "q_values": result.q_values,
            "significant": {k: v.astype(bool) for k, v in result.significant.items()},
            "null_mean": result.null_mean,
        }
    if result.ci_low:
        payload |= {"ci_low": result.ci_low, "ci_high": result.ci_high}
    return payload


def _rsa(result) -> dict[str, Any]:
    return {
        "kind": "rsa",
        "dataset": result.dataset_name,
        "metric": result.metric,
        "n_permutations": result.n_permutations,
        "correction": result.correction,
        "alpha": result.alpha,
        "layers": result.layers,
        "rdm_names": result.rdm_names,
        "correlations": result.correlations,
        "p_values": result.p_values,
        "q_values": result.q_values,
        "significant": {k: v.astype(bool) for k, v in result.significant.items()},
    }


def _projection(result) -> dict[str, Any]:
    payload = {
        "kind": "projection",
        "dataset": result.dataset_name,
        "metric": result.metric,
        "n_components": result.n_components,
        "layers": result.layers,
        "silhouette": result.silhouettes,
        "explained_variance": [p.total_explained for p in result.projections],
        "label_names": result.label_names,
        # Coordinates are kept so scatter plots regenerate without a model.
        "coordinates": {str(p.layer): p.coordinates for p in result.projections},
        "labels": result.labels,
        "has_statistics": result.has_statistics,
        "n_permutations": result.n_permutations,
        "alpha": result.alpha,
        "correction": result.correction,
    }
    if result.has_statistics:
        payload |= {
            "ci_low": [p.ci_low for p in result.projections],
            "ci_high": [p.ci_high for p in result.projections],
            "p_values": [p.p_value for p in result.projections],
            "q_values": [p.q_value for p in result.projections],
            "significant": [p.significant for p in result.projections],
            "null_mean": [p.null_mean for p in result.projections],
        }
    return payload


def _patching(result) -> dict[str, Any]:
    payload = {
        "kind": "patching",
        "dataset": result.dataset_name,
        "scope": result.scope,
        "metric": result.metric_name,
        "source_class": result.source_class,
        "target_class": result.target_class,
        "n_pairs": result.n_pairs,
        "layers": result.layers,
        "effect": result.effects,
        "effect_std": result.effect_stds,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "baseline": result.baseline,
        "peak_layer": result.peak_layer,
        "peak_effect": result.peak_effect,
        "early_layer_dominant": result.early_layer_dominant,
        "has_statistics": result.has_statistics,
        "n_permutations": result.n_permutations,
        "alpha": result.alpha,
        "correction": result.correction,
    }
    if result.has_statistics:
        payload |= {
            "p_values": result.p_values,
            "q_values": result.q_values,
            "significant": result.significant.astype(bool),
            "significant_layers": result.significant_layers,
        }
    return payload


def _attention(result) -> dict[str, Any]:
    payload = {
        "kind": "attention_probe",
        "dataset": result.dataset_name,
        "layers": result.layers,
        "test_accuracy": result.test_accuracies,
        "val_accuracy": result.val_accuracies,
        "control_test_accuracy": result.control_test_accuracies,
        "selectivity": result.selectivities,
        "epochs_run": result.epochs_run,
        "n_repeats": result.n_repeats,
        "config": result.config,
    }
    if result.has_intervals:
        payload |= {
            "ci_low": result.ci_low,
            "ci_high": result.ci_high,
            "selectivity_ci_low": result.selectivity_ci_low,
            "selectivity_ci_high": result.selectivity_ci_high,
        }
    return payload


def _learning_curve(result) -> dict[str, Any]:
    return {
        "kind": "learning_curve",
        "layer": result.layer,
        "fractions": result.fractions,
        "sizes": result.sizes,
        "accuracy": result.accuracies,
        "accuracy_std": result.accuracy_std,
    }


_HANDLERS = {
    "ProbeResult": _probe,
    "AuditResult": _audit,
    "CKAResult": _cka,
    "RSAResult": _rsa,
    "ProjectionResult": _projection,
    "PatchingResult": _patching,
    "AttentionProbeResult": _attention,
    "LearningCurve": _learning_curve,
}


# -- io ---------------------------------------------------------------------


def save(
    results: Any,
    path: str | Path,
    *,
    model: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    notes: str = "",
) -> Path:
    """Serialise one result or a list of results to a JSON record."""
    items = results if isinstance(results, list | tuple) else [results]
    record = ResultRecord(
        results=[serialize(item) for item in items],
        model=model or {},
        dataset=dataset or {},
        config=config or {},
        notes=notes,
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(record.to_json(), encoding="utf-8")
    return destination


def load(path: str | Path) -> ResultRecord:
    """Read a record back. Raises on a schema major-version mismatch."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    version = str(payload.get("schema_version", "0"))
    if version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ValueError(
            f"record at {path} uses schema {version}, this probeit expects "
            f"{SCHEMA_VERSION}. Records are not migrated automatically."
        )
    return ResultRecord(**payload)
