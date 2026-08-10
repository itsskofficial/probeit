# Studies

A **study** is a pinned, re-runnable analysis: dataset, model, revision, config,
the numbers it produced, and a tolerance. `probeit verify` re-runs it and diffs.

The obvious use is reproducing published work. The more common one is stopping
*your own* numbers from drifting under a refactor, a scikit-learn release or a
torch upgrade — the kind of change that alters results without failing anything.

```bash
probeit studies                              # what's registered
probeit verify studies/self_reference_4way   # re-run and diff
```

```
study 'self_reference_4way': 14/14 expectations met
  ok       audit.corrected_peak: expected 0.937500, got 0.937500 (delta +0.000000, tol 0.01)
  ok       audit.peak_selectivity: expected 0.381250, got 0.381250 (delta +0.000000, tol 0.01)
  ...
```

## Writing one

A study is a directory with `study.py` exposing `SPEC`. It may register its own
dataset, hypothesis RDMs and outcome metrics — the engine never imports it, so
this is where anything task-specific belongs.

```
studies/my_study/
├── __init__.py
├── dataset.py            # registers the dataset
├── rdms.py               # hypothesis RDMs, if any
├── study.py              # exposes SPEC
├── expected_results.json # recorded, never auto-written
└── README.md
```

```python
# study.py
from probeit.study.spec import StudySpec
from . import dataset  # noqa: F401  -- registers as a side effect

SPEC = StudySpec(
    name="my_study",
    dataset="my-dataset",
    model="gpt2",
    revision="main",                       # pin a sha for anything published
    analyses=("audit", "cka", "rsa"),
    extract_kwargs={"layers": "all", "max_length": 64},
    analysis_kwargs={"audit": {"seed": 42, "n_boot": 1000}},
    expected=_expected(),                  # loaded from expected_results.json
    tolerance=0.01,
    licence="Apache-2.0",
    description="...",
)
```

Then record the expectations, deliberately:

```bash
python scripts/record_expectations.py studies/my_study
```

Recording is a separate script on purpose. A verifier that can rewrite its own
expectations when they fail verifies nothing.

## Expectation keys

Dotted paths into the result record:

```
audit.corrected_peak
audit.leak
probe.accuracy.3                  # element 3 of the per-layer vector
cka.values.human.0
rsa.correlations.agent.0
projection.silhouette.11
```

A key that no longer resolves is a **failure**, not a skip. Silently dropping
expectations is how reproduction suites rot.

Pin peaks and endpoints, not every layer. Pinning 32 layers × 4 analyses turns
every unrelated refactor into a wall of red.

## Studies without a model

Supply `build_activations(spec, dataset)` and set `model="synthetic"`. Useful
for cached activations, for a model this library does not wrap, and for
ground-truth checks that run in CI with no download:

```python
def build_activations(spec, dataset):
    return synthetic.leaky(seed=0).activations
```

`studies/leakage_demo` is the reference example, and it runs on every commit.

## Tolerance

Float determinism across BLAS backends, CPU vs GPU and library versions is not
exact. Pick a tolerance that would catch a real change but not a re-link of
OpenBLAS — `0.01` for accuracies, tighter for pure-numpy quantities.

Studies needing a model download are marked `reproduction` in the test suite and
run nightly rather than per-commit, for the same reason.

## Bundled studies

| study | model | what it checks |
|---|---|---|
| [`leakage_demo`](../studies/leakage_demo) | none (synthetic) | the split leak and the control task both still work |
| [`self_reference_4way`](../studies/self_reference_4way) | gpt2 | is self-reference represented distinctly from agency? |
