"""Result records, the study harness and the CLI.

The record format is the contract between analysis, figures and verification,
so round-tripping and schema-version enforcement are load-bearing.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from probeit.geometry import cka, rsa
from probeit.probe import audit, linear
from probeit.report import schema
from probeit.study.spec import StudySpec, load_spec
from probeit.study.verify import extract_value, record_expectations, run_study, verify


class TestRecordRoundTrip:
    def test_probe_round_trips(self, separable, tmp_path):
        result = linear(separable.activations, separable.dataset, n_boot=50)
        path = schema.save(result, tmp_path / "r.json")
        loaded = schema.load(path)

        entry = loaded.first("probe")
        assert entry is not None
        assert entry["peak_accuracy"] == pytest.approx(result.peak_accuracy)
        np.testing.assert_allclose(entry["accuracy"], result.accuracies)

    def test_multiple_results_in_one_record(self, separable, tmp_path):
        results = [
            audit(separable.activations, separable.dataset, n_boot=50),
            cka(separable.activations, separable.dataset),
            rsa(separable.activations, separable.dataset, n_permutations=100),
        ]
        loaded = schema.load(schema.save(results, tmp_path / "r.json"))
        assert set(loaded.kinds()) == {"audit", "cka", "rsa"}

    def test_record_carries_provenance(self, separable, tmp_path):
        result = linear(separable.activations, separable.dataset, n_boot=20)
        loaded = schema.load(schema.save(result, tmp_path / "r.json", model={"name": "test-model"}))
        assert loaded.model["name"] == "test-model"
        assert loaded.probeit_version
        assert loaded.created_utc
        assert loaded.environment["numpy"]

    def test_schema_major_version_mismatch_is_refused(self, separable, tmp_path):
        path = schema.save(
            linear(separable.activations, separable.dataset, n_boot=20), tmp_path / "r.json"
        )
        payload = json.loads(path.read_text())
        payload["schema_version"] = "99.0"
        path.write_text(json.dumps(payload))

        with pytest.raises(ValueError, match="schema"):
            schema.load(path)

    def test_callables_in_config_are_recorded_by_name(self, separable, tmp_path):
        """Hypothesis RDMs are functions; a record must not choke on them."""
        from probeit.geometry import label_identity_rdm

        record = schema.ResultRecord(results=[], config={"rdms": {"identity": label_identity_rdm}})
        (tmp_path / "r.json").write_text(record.to_json())
        payload = json.loads((tmp_path / "r.json").read_text())
        assert payload["config"]["rdms"]["identity"] == "label_identity_rdm"

    def test_nan_becomes_null(self):
        record = schema.ResultRecord(results=[], config={"value": float("nan")})
        assert json.loads(record.to_json())["config"]["value"] is None

    def test_unserialisable_result_type_raises_clearly(self):
        with pytest.raises(TypeError, match="Known result types"):
            schema.serialize(object())


class TestExtractValue:
    @pytest.fixture
    def record(self, separable):
        return schema.ResultRecord(
            results=[schema.serialize(audit(separable.activations, separable.dataset, n_boot=20))]
        )

    def test_scalar_path(self, record):
        assert extract_value(record, "audit.corrected_peak") is not None

    def test_indexed_path(self, record):
        assert extract_value(record, "audit.corrected_by_layer.0") is not None

    def test_missing_kind_returns_none(self, record):
        assert extract_value(record, "nonexistent.field") is None

    def test_missing_field_returns_none(self, record):
        assert extract_value(record, "audit.not_a_field") is None

    def test_out_of_range_index_returns_none(self, record):
        assert extract_value(record, "audit.corrected_by_layer.9999") is None


class TestStudyHarness:
    @pytest.fixture
    def offline_spec(self, tmp_path):
        from probeit.data import synthetic
        from probeit.data.registry import is_registered, register

        if not is_registered("test-synthetic"):
            register("test-synthetic", licence="Apache-2.0")(
                lambda: synthetic.separable(seed=11).dataset
            )

        spec = StudySpec(
            name="offline_test",
            dataset="test-synthetic",
            model="synthetic",
            analyses=("audit",),
            analysis_kwargs={"audit": {"n_boot": 20}},
            tolerance=0.02,
        )
        spec.activation_builder = lambda s, d: synthetic.separable(seed=11).activations
        return spec

    def test_runs_and_produces_a_record(self, offline_spec):
        record = run_study(offline_spec)
        assert record.kinds() == ["audit"]

    def test_recorded_expectations_then_verify_passes(self, offline_spec):
        keys = ["audit.corrected_peak", "audit.leak"]
        expected = record_expectations(offline_spec, keys)
        result = verify(offline_spec.with_expectations(expected))
        assert result.passed, result.summary()

    def test_tampered_expectation_fails(self, offline_spec):
        expected = record_expectations(offline_spec, ["audit.corrected_peak"])
        expected["audit.corrected_peak"] += 0.5
        result = verify(offline_spec.with_expectations(expected))

        assert not result.passed
        assert result.n_failed == 1
        assert "MISMATCH" in result.summary()

    def test_missing_key_is_a_failure_not_a_skip(self, offline_spec):
        """Silently dropping an expectation is how reproduction suites rot."""
        result = verify(offline_spec.with_expectations({"audit.invented_field": 1.0}))
        assert not result.passed
        assert "MISSING" in result.summary()

    def test_no_expectations_is_reported_as_verifying_nothing(self, offline_spec):
        result = verify(offline_spec)
        assert "pins no expectations" in result.summary()

    def test_synthetic_model_without_a_builder_errors_clearly(self):
        spec = StudySpec(name="bad", dataset="agreement-minimal-pairs", model="synthetic")
        result = verify(spec)
        assert not result.passed
        assert "build_activations" in (result.error or "")

    def test_unknown_analysis_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="unknown analyses"):
            StudySpec(name="x", dataset="y", analyses=("not_an_analysis",))

    def test_spec_json_round_trip(self, tmp_path):
        spec = StudySpec(
            name="x",
            dataset="agreement-minimal-pairs",
            analyses=("audit",),
            expected={"audit.leak": 0.1},
            tolerance=0.02,
        )
        loaded = load_spec(spec.save(tmp_path / "study.json"))
        assert loaded.name == spec.name
        assert loaded.expected == spec.expected
        assert loaded.tolerance == spec.tolerance


class TestBundledStudies:
    def test_studies_are_discoverable(self):
        from probeit.study.spec import discover

        names = {spec.name for spec in discover("studies")}
        assert {"leakage_demo", "self_reference_4way"} <= names

    def test_leakage_demo_verifies_offline(self):
        """The ground-truth study must pass on every machine, with no model."""
        result = verify("studies/leakage_demo")
        assert result.passed, result.summary()

    def test_a_study_may_register_its_own_dataset(self):
        from probeit.data import registry
        from probeit.study.spec import discover

        discover("studies")
        assert registry.is_registered("self-reference-4way")


class TestCLI:
    def test_datasets_command(self, capsys):
        from probeit.cli import main

        assert main(["datasets"]) == 0
        assert "agreement-minimal-pairs" in capsys.readouterr().out

    def test_studies_command(self, capsys):
        from probeit.cli import main

        assert main(["studies", "--dir", "studies"]) == 0
        assert "leakage_demo" in capsys.readouterr().out

    def test_verify_command_returns_zero_on_pass(self):
        from probeit.cli import main

        assert main(["verify", "studies/leakage_demo"]) == 0

    def test_cache_info(self, capsys):
        from probeit.cli import main

        assert main(["cache", "info"]) == 0
        assert "cache root" in capsys.readouterr().out

    def test_unknown_command_exits_nonzero(self):
        from probeit.cli import main

        with pytest.raises(SystemExit):
            main(["not-a-command"])


class TestTables:
    def test_audit_table_has_the_argument_columns(self, separable):
        from probeit.report.tables import audit_table

        result = audit(separable.activations, separable.dataset, n_boot=20)
        rendered = audit_table([result])
        for column in ("legacy", "corrected", "leak", "control", "selectivity", "verdict"):
            assert column in rendered

    def test_text_format_also_works(self, separable):
        from probeit.report.tables import audit_table

        result = audit(separable.activations, separable.dataset, n_boot=20)
        assert "legacy" in audit_table([result], fmt="text")
