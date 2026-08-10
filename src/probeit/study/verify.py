"""Running a study and diffing it against its recorded expectations.

The comparison is deliberately blunt: every pinned key is looked up in the
fresh record and compared to the expectation within tolerance. A key that no
longer exists is a failure, not a skip -- silently dropping an expectation is
how reproduction suites rot.

Expectation keys are dotted paths into the record::

    "audit.corrected_peak"        -> the audit entry's corrected_peak
    "audit.leak"
    "probe.accuracy.3"            -> element 3 of the probe accuracy vector
    "rsa.correlations.hot.11"     -> layer-11 correlation for the 'hot' RDM
    "cka.values.human.0"

Floating-point determinism across BLAS backends, GPUs and library versions is
imperfect, which is why ``tolerance`` is part of the spec and why study
reproduction runs nightly rather than gating every commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from probeit.activations import Activations
from probeit.data.registry import load as load_dataset
from probeit.report.schema import ResultRecord, serialize
from probeit.study.spec import StudySpec

__all__ = ["Deviation", "VerificationResult", "extract_value", "run_study", "verify"]


@dataclass
class Deviation:
    key: str
    expected: float
    actual: float | None
    tolerance: float

    @property
    def passed(self) -> bool:
        if self.actual is None:
            return False
        return abs(self.actual - self.expected) <= self.tolerance

    @property
    def delta(self) -> float | None:
        return None if self.actual is None else self.actual - self.expected

    def __str__(self) -> str:
        if self.actual is None:
            return f"  MISSING  {self.key}: expected {self.expected:.6f}, key not found in record"
        mark = "ok      " if self.passed else "MISMATCH"
        return (
            f"  {mark} {self.key}: expected {self.expected:.6f}, got {self.actual:.6f} "
            f"(delta {self.delta:+.6f}, tol {self.tolerance})"
        )


@dataclass
class VerificationResult:
    spec: StudySpec
    record: ResultRecord
    deviations: list[Deviation] = field(default_factory=list)
    ran: bool = True
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.ran and self.error is None and all(d.passed for d in self.deviations)

    @property
    def n_failed(self) -> int:
        return sum(1 for d in self.deviations if not d.passed)

    @property
    def worst(self) -> Deviation | None:
        failures = [d for d in self.deviations if not d.passed and d.delta is not None]
        return max(failures, key=lambda d: abs(d.delta or 0.0)) if failures else None

    def summary(self) -> str:
        if self.error:
            return f"study {self.spec.name!r} FAILED TO RUN: {self.error}"
        if not self.deviations:
            return (
                f"study {self.spec.name!r} ran ({', '.join(self.record.kinds())}) "
                "but pins no expectations -- nothing was verified"
            )
        header = (
            f"study {self.spec.name!r}: "
            f"{len(self.deviations) - self.n_failed}/{len(self.deviations)} expectations met"
        )
        return "\n".join([header, *[str(d) for d in self.deviations]])

    def __repr__(self) -> str:
        state = "PASS" if self.passed else "FAIL"
        return f"VerificationResult({self.spec.name!r}, {state}, {self.n_failed} failed)"


def extract_value(record: ResultRecord, key: str) -> float | None:
    """Resolve a dotted expectation key against a record."""
    parts = key.split(".")
    if not parts:
        return None

    entries = record.by_kind(parts[0])
    if not entries:
        return None
    current: Any = entries[0]

    for part in parts[1:]:
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list | tuple):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None

    if isinstance(current, bool):
        return float(current)
    if isinstance(current, int | float):
        return float(current)
    return None


def run_study(spec: StudySpec, activations: Activations | None = None) -> ResultRecord:
    """Execute a study's analyses and return the record."""
    from probeit.geometry import cka as run_cka
    from probeit.geometry import project as run_projection
    from probeit.geometry import rsa as run_rsa
    from probeit.probe import audit as run_audit
    from probeit.probe import linear as run_probe

    dataset = load_dataset(spec.dataset, **spec.dataset_kwargs)

    if activations is None:
        activations = _build_activations(spec, dataset)

    runners: dict[str, Any] = {
        "probe": run_probe,
        "audit": run_audit,
        "cka": run_cka,
        "rsa": run_rsa,
        "projection": run_projection,
    }

    results = []
    for analysis in spec.analyses:
        if analysis == "patching":
            results.append(_run_patching(spec, dataset))
            continue
        runner = runners.get(analysis)
        if runner is None:
            raise ValueError(f"no runner for analysis {analysis!r}")
        kwargs = dict(spec.analysis_kwargs.get(analysis, {}))
        results.append(runner(activations, dataset, **kwargs))

    return ResultRecord(
        results=[serialize(r) for r in results],
        model={"name": spec.model, "revision": spec.revision},
        dataset={
            "name": spec.dataset,
            "hash": dataset.content_hash(),
            "n": len(dataset),
            "licence": dataset.meta.get("licence", "unknown"),
        },
        config=spec.to_dict(),
        notes=spec.notes,
    )


def _build_activations(spec: StudySpec, dataset) -> Activations:
    """Produce activations for a study.

    A study may supply its own ``build_activations`` -- useful for stubs, for
    cached arrays, or for a model this library does not wrap. Otherwise the
    model id is resolved through the normal backend path, which needs the
    ``torch``/``hf`` extras.
    """
    if spec.activation_builder is not None:
        return spec.activation_builder(spec, dataset)

    if spec.model == "synthetic":
        raise ValueError(
            f"study {spec.name!r} declares model='synthetic' but provides no "
            "build_activations(spec, dataset) hook, so there is nothing to analyse."
        )

    from probeit.extraction.activations import extract
    from probeit.extraction.loader import load as load_model

    model = load_model(spec.model, revision=spec.revision)
    return extract(model, dataset, **spec.extract_kwargs)


def _run_patching(spec: StudySpec, dataset):
    from probeit.causal.patching import patch
    from probeit.extraction.loader import load as load_model

    kwargs = dict(spec.analysis_kwargs.get("patching", {}))
    model = load_model(spec.model, revision=spec.revision)
    return patch(model, dataset, **kwargs)


def verify(
    spec: StudySpec | str,
    activations: Activations | None = None,
    tolerance: float | None = None,
) -> VerificationResult:
    """Run a study and compare it against its pinned expectations."""
    if isinstance(spec, str):
        from probeit.study.spec import load_spec

        spec = load_spec(spec)

    resolved_tolerance = tolerance if tolerance is not None else spec.tolerance

    try:
        record = run_study(spec, activations=activations)
    except Exception as exc:
        return VerificationResult(
            spec=spec, record=ResultRecord(), ran=False, error=f"{type(exc).__name__}: {exc}"
        )

    deviations = [
        Deviation(
            key=key,
            expected=float(expected),
            actual=extract_value(record, key),
            tolerance=resolved_tolerance,
        )
        for key, expected in spec.expected.items()
    ]
    return VerificationResult(spec=spec, record=record, deviations=deviations)


def record_expectations(spec: StudySpec, keys: list[str], activations=None) -> dict[str, float]:
    """Run a study once and harvest the values for ``keys``.

    How a study's ``expected_results`` are first produced. Recording is a
    separate, explicit step -- a verifier that can rewrite its own expectations
    on failure verifies nothing.
    """
    record = run_study(spec, activations=activations)
    harvested = {}
    for key in keys:
        value = extract_value(record, key)
        if value is None:
            raise KeyError(f"key {key!r} not present in the record for study {spec.name!r}")
        harvested[key] = round(float(value), 6)
    return harvested
