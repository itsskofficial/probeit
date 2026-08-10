"""Layer B: fixed-fixture golden numbers.

A pinned, deterministic configuration whose outputs were recorded once. This
catches numerical drift from a refactor, a scikit-learn release or a numpy
upgrade -- the kind of change that alters results without failing anything.

The important design point: **golden numbers do not need to come from a
publication.** They need a pinned, deterministic config. A synthetic fixture is
strictly better here than a real model -- no download, no GPU, no licence
question, and it runs in a couple of seconds on every commit.

Regenerate deliberately, never automatically::

    python scripts/record_goldens.py

A test suite that rewrites its own expectations when they fail verifies nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from probeit.data import synthetic
from probeit.geometry import cka, project, rsa
from probeit.probe import audit, linear

GOLDEN_PATH = Path(__file__).parent / "golden_synthetic.json"
TOLERANCE = 1e-6


def compute_goldens() -> dict[str, float]:
    """The pinned computation. Keep in step with ``scripts/record_goldens.py``."""
    bundle = synthetic.contrast(seed=42)
    activations, dataset = bundle.activations, bundle.dataset

    probe_result = linear(activations, dataset, seed=42, n_boot=500)
    audit_result = audit(activations, dataset, seed=42, n_boot=500)
    cka_result = cka(activations, dataset, reference=0, method="linear")
    debiased_result = cka(activations, dataset, reference=0, method="debiased")
    rsa_result = rsa(activations, dataset, rdms=("label_identity",), n_permutations=500, seed=0)
    projection_result = project(activations, dataset, seed=42)

    return {
        "probe.accuracy.0": float(probe_result.accuracies[0]),
        "probe.accuracy.3": float(probe_result.accuracies[3]),
        "probe.peak_accuracy": float(probe_result.peak_accuracy),
        "probe.selectivity.3": float(probe_result.selectivities[3]),
        "probe.balanced_accuracy.0": float(probe_result.per_layer[0].balanced_accuracy),
        "audit.legacy_peak": float(audit_result.legacy_peak),
        "audit.corrected_peak": float(audit_result.corrected_peak),
        "audit.leak": float(audit_result.leak),
        "audit.control_peak": float(audit_result.control_peak),
        "cka.linear.class_1.0": float(cka_result.values["class_1"][0]),
        "cka.linear.class_1.3": float(cka_result.values["class_1"][3]),
        "cka.debiased.class_1.3": float(debiased_result.values["class_1"][3]),
        "rsa.label_identity.r.3": float(rsa_result.correlations["label_identity"][3]),
        "rsa.label_identity.p.3": float(rsa_result.p_values["label_identity"][3]),
        "projection.silhouette.3": float(projection_result.silhouettes[3]),
        "projection.explained.3": float(projection_result.projections[3].total_explained),
    }


@pytest.fixture(scope="module")
def goldens() -> dict[str, float]:
    if not GOLDEN_PATH.exists():
        pytest.skip(f"no golden file at {GOLDEN_PATH}; run scripts/record_goldens.py")
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["values"]


@pytest.fixture(scope="module")
def actual() -> dict[str, float]:
    return compute_goldens()


def test_golden_file_covers_every_computed_key(goldens, actual):
    """A key that stopped being produced must fail, not silently vanish."""
    assert set(goldens) == set(actual), (
        f"golden file and computation disagree on which keys exist. "
        f"Only in file: {sorted(set(goldens) - set(actual))}. "
        f"Only computed: {sorted(set(actual) - set(goldens))}."
    )


@pytest.mark.parametrize(
    "key",
    [
        "probe.accuracy.0",
        "probe.accuracy.3",
        "probe.peak_accuracy",
        "probe.selectivity.3",
        "probe.balanced_accuracy.0",
        "audit.legacy_peak",
        "audit.corrected_peak",
        "audit.leak",
        "audit.control_peak",
        "cka.linear.class_1.0",
        "cka.linear.class_1.3",
        "cka.debiased.class_1.3",
        "rsa.label_identity.r.3",
        "rsa.label_identity.p.3",
        "projection.silhouette.3",
        "projection.explained.3",
    ],
)
def test_value_has_not_drifted(goldens, actual, key):
    assert actual[key] == pytest.approx(goldens[key], abs=TOLERANCE), (
        f"{key} moved from {goldens[key]!r} to {actual[key]!r}. If this change is "
        "intended, regenerate with scripts/record_goldens.py and say why in the commit."
    )


def test_recomputation_is_deterministic():
    """Two runs in the same process must agree exactly."""
    first, second = compute_goldens(), compute_goldens()
    for key in first:
        assert first[key] == pytest.approx(second[key], abs=1e-12), f"{key} is not deterministic"


def test_fixture_dataset_is_stable():
    """If the generator changes, every golden above is meaningless."""
    bundle = synthetic.contrast(seed=42)
    assert bundle.dataset.content_hash() == synthetic.contrast(seed=42).dataset.content_hash()
    assert len(bundle.dataset) == 200
    assert bundle.activations.n_layers == 4
    assert bundle.activations.d_model == 24
    np.testing.assert_allclose(
        bundle.activations.values[0, 0, :3],
        synthetic.contrast(seed=42).activations.values[0, 0, :3],
    )
