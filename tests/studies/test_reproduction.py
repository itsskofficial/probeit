"""Layer C: study reproductions.

Marked ``reproduction`` and excluded from the default run::

    pytest -m reproduction

Kept off the per-commit path on purpose. These download models and depend on
float determinism across BLAS backends, GPU vs CPU, and library versions --
none of which is reliable enough to gate a commit on. Running them nightly
catches real drift without turning every unrelated PR red.

The one exception is :class:`TestOfflineStudies`, which needs no model and is
deterministic, so it runs with the normal suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from probeit.study.spec import discover, load_spec
from probeit.study.verify import verify

STUDIES = Path(__file__).resolve().parents[2] / "studies"


class TestOfflineStudies:
    """Runs on every commit: no model, no network, fully deterministic."""

    def test_leakage_demo_reproduces(self):
        result = verify(load_spec(STUDIES / "leakage_demo"))
        assert result.passed, result.summary()

    def test_leakage_demo_pins_both_promises(self):
        """The pinned values must include the leak and the selectivity floor."""
        spec = load_spec(STUDIES / "leakage_demo")
        assert "audit.leak" in spec.expected
        assert "audit.peak_selectivity" in spec.expected
        assert spec.expected["audit.leak"] > 0.05
        assert spec.expected["audit.peak_selectivity"] < 0.1

    def test_tampering_with_an_expectation_is_caught(self):
        spec = load_spec(STUDIES / "leakage_demo")
        tampered = dict(spec.expected)
        tampered["audit.leak"] = tampered["audit.leak"] + 0.5

        result = verify(spec.with_expectations(tampered))
        assert not result.passed
        assert result.worst is not None


class TestStudyHygiene:
    """Structural checks on every study, model or not."""

    @pytest.mark.parametrize("spec", discover(STUDIES), ids=lambda s: s.name)
    def test_study_declares_expectations(self, spec):
        assert spec.has_expectations, (
            f"study {spec.name!r} pins nothing, so `probeit verify` would report "
            "success without checking anything. Run scripts/record_expectations.py."
        )

    @pytest.mark.parametrize("spec", discover(STUDIES), ids=lambda s: s.name)
    def test_study_declares_a_licence_and_notes(self, spec):
        assert spec.licence, f"study {spec.name!r} has no licence"
        assert spec.description, f"study {spec.name!r} has no description"

    @pytest.mark.parametrize("spec", discover(STUDIES), ids=lambda s: s.name)
    def test_tolerance_is_stated_and_sane(self, spec):
        assert 0 < spec.tolerance <= 0.05, (
            f"study {spec.name!r} uses tolerance {spec.tolerance}, which is either "
            "impossible to meet or loose enough to hide a real change"
        )


@pytest.mark.reproduction
class TestModelStudies:
    """Needs a model download. Nightly, not per-commit."""

    def test_self_reference_reproduces_on_gpt2(self):
        result = verify(load_spec(STUDIES / "self_reference_4way"))
        assert result.passed, result.summary()

    def test_self_reference_selectivity_is_substantive(self):
        """The study's headline: this result is not a lexical shortcut."""
        spec = load_spec(STUDIES / "self_reference_4way")
        assert spec.expected["audit.peak_selectivity"] > 0.2

    def test_self_reference_geometry_matches_the_agency_reading(self):
        """self should sit closer to human than to a non-agent, at every depth."""
        spec = load_spec(STUDIES / "self_reference_4way")
        assert spec.expected["cka.values.human.0"] > spec.expected["cka.values.object.0"]
        assert spec.expected["cka.values.human.11"] > spec.expected["cka.values.object.11"]


@pytest.mark.reproduction
class TestPatchingScopes:
    """The scope controls must actually separate lexical transfer from mechanism.

    On ``agreement-minimal-pairs`` with GPT-2, whole-residual patching peaks at
    layer 0 -- which is token identity, not a mechanism. Restricting to non-cue
    positions moves the peak into the late layers. If those two ever agree, the
    cue masking has stopped working and the control is silently vacuous.
    """

    @pytest.fixture(scope="class")
    def patched(self):
        import probeit as pb

        model = pb.load("gpt2")
        dataset = pb.datasets.load("agreement-minimal-pairs", max_pairs=12)
        metric = pb.causal.logit_diff(" is", " are")
        common = {
            "source": 1,
            "target": 0,
            "metric": metric,
            "layers": "0-11",
            "n_pairs": 8,
            "max_length": 32,
            "n_boot": 200,
        }
        return {
            scope: pb.causal.patch(model, dataset, scope=scope, **common)
            for scope in ("whole", "cue", "non_cue")
        }

    def test_whole_scope_peaks_early_and_is_flagged(self, patched):
        result = patched["whole"]
        assert result.early_layer_dominant
        assert "scope='non_cue'" in result.summary()

    def test_non_cue_effect_moves_to_late_layers(self, patched):
        assert patched["non_cue"].peak_layer >= 6, (
            "excluding cue positions should shift the peak away from the embedding; "
            "if it does not, the cue mask is not selecting anything"
        )

    def test_cue_and_non_cue_disagree(self, patched):
        """The whole point of the decomposition."""
        assert patched["cue"].peak_layer < patched["non_cue"].peak_layer

    def test_scopes_are_not_all_identical(self, patched):
        import numpy as np

        whole = patched["whole"].effects
        non_cue = patched["non_cue"].effects
        assert not np.allclose(whole, non_cue, atol=1e-6), (
            "scope='non_cue' produced the same numbers as scope='whole', so the "
            "position mask is being ignored"
        )
