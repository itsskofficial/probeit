"""Record a study's expected results.

    python scripts/record_expectations.py studies/self_reference_4way

Runs the study once and writes ``expected_results.json`` next to it. Explicit
by design: verification must never be able to update its own expectations.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from probeit.study.spec import load_spec  # noqa: E402
from probeit.study.verify import record_expectations, run_study  # noqa: E402

# Which values each analysis is worth pinning. Peaks and endpoints, not every
# layer -- pinning 32 layers x 4 analyses makes every refactor a wall of noise.
DEFAULT_KEYS = {
    "audit": [
        "audit.legacy_peak",
        "audit.corrected_peak",
        "audit.leak",
        "audit.control_peak",
        "audit.peak_selectivity",
    ],
    "probe": ["probe.peak_accuracy", "probe.best_layer"],
    "cka": [],  # filled in from the record, which knows the class names
    "rsa": [],
    "projection": [],
}


def infer_keys(record) -> list[str]:
    keys: list[str] = []
    for kind in record.kinds():
        keys.extend(DEFAULT_KEYS.get(kind, []))

    cka_entry = record.first("cka")
    if cka_entry:
        last = len(cka_entry["layers"]) - 1
        for name in cka_entry["comparisons"]:
            keys += [f"cka.values.{name}.0", f"cka.values.{name}.{last}"]
            if cka_entry.get("has_statistics"):
                # Pin the null too: a value that drifts *with* its null is a
                # different situation from one that drifts away from it.
                keys += [f"cka.null_mean.{name}.{last}", f"cka.q_values.{name}.{last}"]

    rsa_entry = record.first("rsa")
    if rsa_entry:
        for name in rsa_entry["rdm_names"]:
            keys += [f"rsa.correlations.{name}.0", f"rsa.q_values.{name}.0"]

    projection_entry = record.first("projection")
    if projection_entry:
        last = len(projection_entry["layers"]) - 1
        keys.append(f"projection.silhouette.{last}")
        if projection_entry.get("has_statistics"):
            keys += [f"projection.null_mean.{last}", f"projection.q_values.{last}"]

    patching_entry = record.first("patching")
    if patching_entry:
        keys += ["patching.peak_effect", "patching.peak_layer"]
        if patching_entry.get("has_statistics"):
            keys.append(f"patching.q_values.{patching_entry['peak_layer']}")

    return keys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", help="path to a study directory")
    parser.add_argument("--keys", nargs="*", default=None, help="override the pinned keys")
    args = parser.parse_args()

    spec = load_spec(args.study)
    print(f"running {spec}")

    record = run_study(spec)
    keys = args.keys or infer_keys(record)
    expected = record_expectations(spec, keys)

    import numpy

    destination = Path(args.study) / "expected_results.json"
    destination.write_text(
        json.dumps(
            {
                "study": spec.name,
                "model": spec.model,
                "revision": spec.revision,
                "note": f"Regenerate with: python scripts/record_expectations.py {args.study}",
                "recorded_on": {
                    "python": sys.version.split()[0],
                    "platform": platform.platform(),
                    "numpy": numpy.__version__,
                },
                "tolerance": spec.tolerance,
                "expected": expected,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"wrote {destination}")
    for key, value in expected.items():
        print(f"  {key:36} {value!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
