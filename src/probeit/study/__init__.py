"""Studies: pinned, re-runnable analyses with recorded expectations."""

from __future__ import annotations

from probeit.study.spec import ANALYSES, StudySpec, discover, load_spec
from probeit.study.verify import (
    Deviation,
    VerificationResult,
    extract_value,
    record_expectations,
    run_study,
    verify,
)

__all__ = [
    "ANALYSES",
    "Deviation",
    "StudySpec",
    "VerificationResult",
    "discover",
    "extract_value",
    "load_spec",
    "record_expectations",
    "run_study",
    "verify",
]
