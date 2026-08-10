"""Study: is self-reference represented distinctly from generic agency?

Importing this module registers the ``self-reference-4way`` dataset and makes
its hypothesis RDMs available. ``probeit verify studies/self_reference_4way``
re-runs everything and diffs against ``expected_results.json``.

What this study is for
----------------------
It asks whether a language model keeps ``self`` apart from ``human``, ``ai``
and ``object``, using four analyses that check each other:

* **audit** -- accuracy under a leaky pipeline, under a correct one, and
  against a lexical control. The gap between the second and third is the only
  number here worth quoting.
* **cka** -- is ``self`` geometrically closer to ``human`` than to ``object``?
* **rsa** -- does a self-is-special hypothesis beat a plain agency hypothesis,
  after permutation testing and FDR correction?
* **projection** -- how separated are the classes really, with the silhouette
  reported next to the picture.

What it is not for
------------------
Nothing here bears on machine consciousness, sentience or moral status. The
dataset is matched by theme rather than minimally, so accuracy is inflated by
lexical cues; the whole design of this study is to measure how much.
"""

from __future__ import annotations

import json
from pathlib import Path

from probeit.study.spec import StudySpec

from . import dataset as _dataset  # noqa: F401  -- registers self-reference-4way
from .rdms import RDMS

HERE = Path(__file__).parent
_EXPECTED_PATH = HERE / "expected_results.json"


def _expected() -> dict[str, float]:
    if not _EXPECTED_PATH.exists():
        return {}
    payload = json.loads(_EXPECTED_PATH.read_text(encoding="utf-8"))
    return payload.get("expected", {})


SPEC = StudySpec(
    name="self_reference_4way",
    dataset="self-reference-4way",
    model="gpt2",
    revision="main",
    analyses=("audit", "cka", "rsa", "projection"),
    extract_kwargs={"layers": "all", "pooling": "mean", "max_length": 64},
    analysis_kwargs={
        "audit": {"n_splits": 5, "seed": 42, "n_boot": 1000},
        "cka": {"reference": "self", "method": "linear"},
        "rsa": {"rdms": RDMS, "metric": "cosine", "n_permutations": 2000, "seed": 0},
        "projection": {"n_components": 2, "metric": "cosine"},
    },
    expected=_expected(),
    tolerance=0.01,
    description=(
        "Four-way contrast between model self-reference, a human other, another AI "
        "system and a non-agent source, on GPT-2."
    ),
    licence="Apache-2.0",
    notes=(
        "Sentences are matched by theme, not minimally, so lexical cues are present "
        "by construction. Selectivity, not accuracy, is the reportable number. "
        "No claim is made about consciousness or sentience."
    ),
)
