"""Study specifications: pinning a result so it cannot drift.

A *study* is a named, pinned configuration -- dataset, model, revision,
analyses, seeds -- together with the numbers it produced. ``probeit verify``
re-runs it and diffs. That turns "this library reproduces X" from a claim in a
README into something CI can check, and it is the mechanism by which a
published result becomes reusable rather than merely described.

Nothing about this is specific to any one piece of research. A study can pin
your own probing result so a refactor, a torch upgrade or a scikit-learn
release cannot silently move it, which is the more common use.

Studies live outside the engine, in a ``studies/`` directory, as either:

``study.py``
    A module exposing ``SPEC: StudySpec``. Use this when the study needs to
    register its own dataset, hypothesis RDMs or outcome metrics -- the usual
    case for anything task-specific.
``study.json``
    A pure-data spec, when the study only combines things that already exist.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["StudySpec", "discover", "load_spec"]

ANALYSES = {"probe", "audit", "cka", "rsa", "projection", "patching"}


@dataclass
class StudySpec:
    """A pinned, re-runnable analysis configuration."""

    name: str
    dataset: str
    model: str = "synthetic"
    revision: str = "main"
    analyses: tuple[str, ...] = ("audit",)

    dataset_kwargs: dict[str, Any] = field(default_factory=dict)
    extract_kwargs: dict[str, Any] = field(default_factory=dict)
    analysis_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)

    expected: dict[str, float] = field(default_factory=dict)
    tolerance: float = 0.005

    description: str = ""
    citation: str = ""
    licence: str = ""
    notes: str = ""

    # Set when the spec came from a ``study.py``; lets a study override how its
    # activations are produced (a cached array, a bespoke pooling, a stub).
    activation_builder: Any = None

    def __post_init__(self) -> None:
        unknown = set(self.analyses) - ANALYSES
        if unknown:
            raise ValueError(
                f"unknown analyses {sorted(unknown)}; expected from {sorted(ANALYSES)}"
            )
        if not 0 < self.tolerance < 1:
            raise ValueError(f"tolerance must be in (0, 1), got {self.tolerance}")

    @property
    def has_expectations(self) -> bool:
        return bool(self.expected)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("activation_builder", None)
        payload["analyses"] = list(self.analyses)
        return payload

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return destination

    def with_expectations(self, expected: dict[str, float]) -> StudySpec:
        payload = self.to_dict()
        payload["expected"] = expected
        payload["analyses"] = tuple(payload["analyses"])
        spec = StudySpec(**payload)
        spec.activation_builder = self.activation_builder
        return spec

    def __repr__(self) -> str:
        pinned = f"{len(self.expected)} pinned values" if self.expected else "no expectations"
        return f"StudySpec({self.name!r}, {self.dataset}@{self.model}, {pinned})"


def load_spec(path: str | Path) -> StudySpec:
    """Load a study from a directory, a ``study.py`` or a ``study.json``."""
    target = Path(path)

    if target.is_dir():
        for candidate in ("study.py", "study.json"):
            if (target / candidate).exists():
                return load_spec(target / candidate)
        raise FileNotFoundError(f"no study.py or study.json in {target}")

    if target.suffix == ".json":
        payload = json.loads(target.read_text(encoding="utf-8"))
        payload["analyses"] = tuple(payload.get("analyses", ("audit",)))
        payload.pop("activation_builder", None)
        return StudySpec(**payload)

    if target.suffix == ".py":
        return _load_python_spec(target)

    raise ValueError(f"cannot load a study from {target} (expected .py, .json or a directory)")


def _load_python_spec(path: Path) -> StudySpec:
    """Import a ``study.py`` and pull ``SPEC`` out of it.

    The study directory is imported as a real package -- its parent goes on
    ``sys.path`` -- so a study can split itself across ``dataset.py``,
    ``rdms.py`` and ``metrics.py`` and use ordinary relative imports. Executing
    the module is what lets a study register its dataset and hypothesis RDMs as
    a side effect. Studies are code you are choosing to run, exactly like a test
    file.
    """
    import importlib
    import sys

    package_dir = path.parent
    root = package_dir.parent

    if not (package_dir / "__init__.py").exists():
        return _load_standalone_spec(path)

    root_str = str(root.resolve())
    added = root_str not in sys.path
    if added:
        sys.path.insert(0, root_str)
    try:
        module = importlib.import_module(f"{package_dir.name}.{path.stem}")
        module = importlib.reload(module) if getattr(module, "__file__", None) else module
    finally:
        if added:
            sys.path.remove(root_str)

    return _extract_spec(module, path)


def _load_standalone_spec(path: Path) -> StudySpec:
    """Load a single-file study that has no ``__init__.py``."""
    import importlib.util
    import sys

    module_name = f"probeit_study_{path.parent.name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not import a study from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return _extract_spec(module, path)


def _extract_spec(module: Any, path: Path) -> StudySpec:
    if not hasattr(module, "SPEC"):
        raise AttributeError(f"{path} does not define SPEC: StudySpec")
    study_spec: StudySpec = module.SPEC
    if getattr(module, "build_activations", None) is not None:
        study_spec.activation_builder = module.build_activations
    return study_spec


def discover(root: str | Path = "studies") -> list[StudySpec]:
    """Find every study under ``root``. Broken studies are skipped, not fatal."""
    directory = Path(root)
    if not directory.exists():
        return []

    found: list[StudySpec] = []
    for child in sorted(directory.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        if not ((child / "study.py").exists() or (child / "study.json").exists()):
            continue
        try:
            found.append(load_spec(child))
        except Exception as exc:
            import warnings

            warnings.warn(f"skipping study at {child}: {exc}", UserWarning, stacklevel=2)
    return found
