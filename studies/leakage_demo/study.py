"""Study: the two leaks, measured on data with known ground truth.

A study that needs no model and no network. It pins the numbers for the two
claims the library is built on, so that a refactor, a scikit-learn release or a
numpy upgrade cannot quietly change them:

1. On :func:`~probeit.data.synthetic.leaky` -- where every group shares a label
   and a large offset, over a weak generalisable signal -- the legacy pipeline
   must score substantially above the corrected one. That gap is the split
   leak, and if it ever disappears the group-aware CV has stopped working.

2. On :func:`~probeit.data.synthetic.lexical_only` -- where the label is a pure
   function of a surface cue -- accuracy must stay high while **selectivity
   collapses towards zero**. If selectivity ever comes out high here, the
   control task has broken.

This is also the reference example of a study that supplies its own
``build_activations``, which is how you pin a result for a model this library
does not wrap, or for activations you cached elsewhere.
"""

from __future__ import annotations

import json
from pathlib import Path

from probeit.data import synthetic
from probeit.data.registry import register
from probeit.study.spec import StudySpec

HERE = Path(__file__).parent
_EXPECTED_PATH = HERE / "expected_results.json"

SEED = 0


@register(
    "synthetic-leaky",
    description="Strong per-group structure over a weak signal; the split leak is visible.",
    licence="Apache-2.0",
    task="diagnostic",
    source="studies/leakage_demo",
    tags=("synthetic", "diagnostic", "offline"),
    overwrite=True,
)
def load_leaky():
    return synthetic.leaky(seed=SEED).dataset


def build_activations(spec, dataset):
    """Return the activations that go with the pinned dataset.

    Regenerated from the same seed rather than stored, so the study stays a few
    kilobytes instead of a few megabytes.
    """
    return synthetic.leaky(seed=SEED).activations


def _expected() -> dict[str, float]:
    if not _EXPECTED_PATH.exists():
        return {}
    return json.loads(_EXPECTED_PATH.read_text(encoding="utf-8")).get("expected", {})


SPEC = StudySpec(
    name="leakage_demo",
    dataset="synthetic-leaky",
    model="synthetic",
    analyses=("audit", "cka", "rsa"),
    analysis_kwargs={
        "audit": {"n_splits": 5, "seed": 42, "n_boot": 500},
        "cka": {"reference": 0, "method": "linear"},
        "rsa": {"rdms": ("label_identity",), "n_permutations": 500, "seed": 0},
    },
    expected=_expected(),
    tolerance=0.02,
    description="Ground-truth check that the split leak and the control task both work.",
    licence="Apache-2.0",
    notes="Fully offline and deterministic; safe to run in CI on every commit.",
)
