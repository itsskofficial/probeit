"""probeit -- probing classifiers you can trust.

Layerwise probes, representational geometry and causal patching for language
models, with the methodological controls that make the numbers mean something
turned on by default: control tasks and selectivity, group-aware
cross-validation, in-fold preprocessing, permutation tests and FDR correction.

Quickstart, with no model and no downloads::

    import probeit as pb

    bundle = pb.data.synthetic.lexical_only()
    result = pb.probe.linear(bundle.activations, bundle.dataset)
    print(result.summary())      # high accuracy, ~zero selectivity

With a real model::

    ds    = pb.datasets.load("agreement-minimal-pairs")
    model = pb.load("gpt2")
    acts  = pb.extract(model, ds, layers="all")
    print(pb.probe.audit(acts, ds).summary())

The engine never imports task-specific code. Datasets, theory RDMs and
outcome metrics that belong to a particular research question live in
``studies/`` and register themselves. See DECISIONS.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# Submodules that are pure numpy/sklearn and always importable.
from probeit import data, geometry, probe, report, stats, study
from probeit._version import __version__
from probeit.activations import Activations
from probeit.data import registry as datasets
from probeit.data.dataset import ContrastiveDataset

if TYPE_CHECKING:  # pragma: no cover
    from probeit import backends, causal
    from probeit import extraction as extraction
    from probeit.backends.base import Backend
    from probeit.extraction.activations import extract
    from probeit.extraction.loader import load

__all__ = [
    "Activations",
    "Backend",
    "ContrastiveDataset",
    "__version__",
    "backends",
    "causal",
    "data",
    "datasets",
    "extract",
    "geometry",
    "load",
    "probe",
    "report",
    "stats",
    "study",
]

# Torch-backed pieces are resolved on first use, so `import probeit` works in a
# numpy-only environment and the invariant test suite needs no model.
_LAZY = {
    "load": ("probeit.extraction.loader", "load"),
    "extract": ("probeit.extraction.activations", "extract"),
    "Backend": ("probeit.backends.base", "Backend"),
    "backends": ("probeit.backends", None),
    "causal": ("probeit.causal", None),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        module_path, attribute = _LAZY[name]
        import importlib

        module = importlib.import_module(module_path)
        return module if attribute is None else getattr(module, attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
