# probeit

**Probing classifiers you can trust.**

Layerwise probes, representational geometry and causal patching for language models —
with the controls that make the numbers mean something turned **on by default**:
control tasks and selectivity, group-aware cross-validation, in-fold preprocessing,
permutation tests, and FDR correction across layers.

```bash
pip install probeit
```

---

## The problem

Probing is the most widely used technique in interpretability and the easiest to get
wrong. The standard recipe looks like this:

```python
X = StandardScaler().fit_transform(X)                      # leak 1
scores = cross_val_score(LogisticRegression(), X, y, cv=5)  # leak 2
print(scores.mean())   # 0.95 -- "the model encodes this property"
```

**Leak 1** fits the scaler on every fold's test set. Small, but never necessary.

**Leak 2** is the serious one. Probing datasets are built from minimal pairs, contrast
pairs and matched templates — near-duplicate sentences. A random split puts one member
of a pair in training and the other in test, so the probe is scored on sentences it has
effectively already seen.

And neither addresses the deeper question: **would a probe that ignored the model
entirely and just memorised surface forms have scored the same?** Hewitt & Liang
answered that in 2019 with control tasks. Almost nobody runs them, because every project
rewrites its own sklearn loop and adding the controls is another day of work each time.

`probeit` makes them the default return value.

## Quickstart

No model, no download, no GPU — this runs in about a second:

```python
import probeit as pb

# A dataset where the label is a pure function of a surface cue.
bundle = pb.data.synthetic.lexical_only()
result = pb.probe.linear(bundle.activations, bundle.dataset)

print(result.summary())
```

```
probe[corrected]  synthetic.lexical_only
  cv=group  standardize=in_fold  n_splits=5  seed=42
  n=400  classes=4  groups=200  d=32  chance=0.2775
  peak accuracy  0.9375 at layer 5
  peak selectivity 0.0600 at layer 4
```

94% accuracy. **6% selectivity.** The probe learned the cue, not the model — and you
find that out from the same call that gave you the accuracy, rather than from a reviewer.

With a real model:

```python
ds    = pb.datasets.load("self-reference-4way")
model = pb.load("gpt2")
acts  = pb.extract(model, ds, layers="all")

print(pb.probe.audit(acts, ds).summary())
```

```
selectivity audit  self-reference-4way  on  gpt2
  n=160  groups=40  classes=4  chance=0.2500
  legacy peak     0.9187  (random split, global scaling)
  corrected peak  0.9375  (group split, in-fold scaling)
  leak            -0.0188
  control peak    0.6188
  selectivity     0.3813 (peak), 0.3375 (at best-accuracy layer)
  verdict         SUBSTANTIVE - survives both group-aware splitting and the control task
```

## The selectivity audit

`probeit audit --datasets all --models gpt2` on the four bundled tasks. Every number
below is reproducible with that one command.

| dataset | model | n | chance | legacy | corrected | leak | control | selectivity | verdict |
|---|---|---|---|---|---|---|---|---|---|
| agreement-minimal-pairs | gpt2 | 480 | 0.5000 | 1.0000 | 1.0000 | 0.0000 | 0.7500 | 0.2771 | SUBSTANTIVE |
| refusal-benign | gpt2 | 120 | 0.5000 | 1.0000 | 0.9500 | 0.0500 | 0.8750 | 0.1750 | SUBSTANTIVE |
| self-reference-4way | gpt2 | 160 | 0.2500 | 0.9187 | 0.9375 | −0.0188 | 0.6188 | 0.3813 | SUBSTANTIVE |
| truthfulness-ccs | gpt2 | 240 | 0.5000 | 0.3250 | 0.5458 | −0.2208 | 1.0000 | −0.4458 | NO SIGNAL |

Three things in that table are worth more than the accuracies:

**`truthfulness-ccs` scores below chance under the legacy pipeline (0.3250).** The
random split lets the probe memorise completion→label from one fact, and completions
are reused across facts — "Berlin" completes a false statement about France and a true
one about Germany — so the memorised rule is *anti-correlated* on the paired items. A
leak does not always inflate your number; sometimes it inverts it.

**Its control accuracy is 1.0, so selectivity is meaningless there.** With 40 distinct
completion tokens over 240 examples, a 768-dimensional probe memorises the control
perfectly. `probeit` reports `CONTROL SATURATED` rather than calling it a shortcut,
because that is a fact about the measurement, not about the model.

**A negative leak is normal on well-matched data.** `self-reference-4way` groups contain
all four classes, so group-aware splitting removes no information and random splitting
gains nothing.

Figures for any of this regenerate from the saved record with no model loaded:

```bash
probeit figures results/audit_gpt2.json --out figs/
```

## What it does

| | |
|---|---|
| **Probes** | layerwise linear probes, learned attention-pooled probes, control tasks and selectivity, learning curves |
| **Geometry** | CKA (linear, debiased, RBF), RSA against pluggable hypothesis RDMs with permutation tests, PCA + silhouette |
| **Causal** | activation patching — whole-residual, position-restricted, component-restricted |
| **Statistics** | permutation tests, bootstrap and paired-bootstrap CIs, Benjamini–Hochberg across layers |
| **Reproducibility** | versioned result records, figures drawn from records, pinned studies with `probeit verify` |

Works on any decoder-only transformer with hookable layers — GPT-2, Pythia, Llama, Qwen,
Gemma, Mistral, Phi, OLMo — via a raw-HF backend or TransformerLens.

## The five things it does differently

**1. Selectivity by default.** Every probe result carries a control-task baseline. You
can turn it off; you cannot hide that you turned it off — the result serialises
`selectivity: null` and renders `UNCONTROLLED`.

**2. Leakage-proof cross-validation.** Preprocessing lives inside the fold pipeline.
Splits are group-aware, so minimal pairs cannot straddle the train/test boundary.
`pipeline="legacy"` reproduces the leaky recipe on purpose, because the gap between
them is worth measuring.

**3. Statistics that actually hold — for every technique, not just probes.** Nothing
returns a naked point estimate. Each analysis ships a null and an interval, and all
p-values are FDR-corrected across layers:

| technique | null | interval |
|---|---|---|
| linear probe | control task | bootstrap over folds |
| attention probe | control task | percentile over independent splits |
| CKA | random re-pairing of aligned examples | jackknife |
| RSA | permuted example order of the hypothesis RDM | — |
| silhouette | shuffled class labels | jackknife |
| patching | sign flips of per-pair effects | bootstrap over pairs |

Each null asks a specific question, never "is this above zero". CKA's asks whether the
*matching* carries information beyond the gross geometry any two activation matrices
share — on synthetic data with no real correspondence, scores of 0.33 sit exactly on a
null of 0.35 and correctly come out non-significant. A bare 0.33 would have looked like
a finding.

**4. Figures from records, not models.** Analyses serialise to a versioned JSON record;
plotting reads records. Redrawing a full figure set takes a second on a laptop.

**5. Reproduction is a feature.** Pin a study — dataset, model, revision, config,
expected numbers, tolerance — and `probeit verify` re-runs and diffs it. Useful for
reproducing published work, and more often for stopping your *own* numbers from drifting
under a refactor or a library upgrade.

```bash
probeit datasets                       # what's registered
probeit run  --dataset truthfulness-ccs --model gpt2 --all
probeit audit --all-datasets --models gpt2,EleutherAI/pythia-160m
probeit verify studies/self_reference_4way
probeit register ./my_study
```

## Bundled datasets

Four unrelated tasks, all offline, deterministic and openly licensed. Every one carries
`group_ids` (so CV can be honest) and `lexical_keys` (so control tasks are possible) —
without those two fields a dataset cannot be probed honestly by this library.

| name | task | groups from | the shortcut a probe could take |
|---|---|---|---|
| `agreement-minimal-pairs` | syntax | minimal pairs | subject+verb surface combination |
| `refusal-benign` | safety | topic-matched pairs | the leading verb |
| `truthfulness-ccs` | truthfulness | contrast pairs | the completion token |
| `self-reference-4way` | self-reference | matched themes | the subject word |
| `synthetic.*` | ground truth | by construction | varies by generator |

Choosing the granularity of a lexical key is the subtle part. Too fine and the key
identifies each example uniquely, the control saturates at 1.0, and selectivity becomes
a floor rather than a measurement. Too coarse and it measures nothing. Each bundled
loader documents its choice and `probeit` warns in both directions.

Bring your own in four lines:

```python
ds = pb.ContrastiveDataset(
    texts=my_texts,
    labels=my_labels,
    label_names=["truthful", "deceptive"],
    group_ids=my_pair_ids,        # contrast pairs share a group
    lexical_keys=my_surface_cue,  # the head noun, the subject token, ...
)
```

## Testing philosophy

Three layers, and the paper-shaped one is not the important one:

- **Layer A — analytical invariants.** No model, no data, no reference numbers.
  `CKA(X,X)==1`, orthogonal and scaling invariance, uniform permutation p-values under
  the null, bootstrap CI coverage — plus the two that encode the library's actual
  promises: *selectivity ≈ 0 on `synthetic.lexical_only`*, and *legacy > corrected on
  `synthetic.leaky`*. This is the real test suite.
- **Layer B — fixed-fixture goldens.** A pinned deterministic config; outputs recorded
  once. Catches numerical drift from refactors and library upgrades. Golden numbers only
  need determinism, not a publication.
- **Layer C — study reproductions.** `pytest -m reproduction`, off by default, nightly.
  Float determinism across BLAS backends is imperfect; this should never gate a commit.

## Architecture

```
src/probeit/     the engine -- zero task-specific content, enforced by import-linter in CI
studies/         task-specific datasets, hypothesis RDMs and outcome metrics
```

If a symbol mentions a specific research question, it does not live in `src/probeit/`.
Hypothesis RDMs, outcome metrics and datasets that belong to one study are plugins that
register themselves. See [DECISIONS.md](DECISIONS.md).

## Documentation

- [DECISIONS.md](DECISIONS.md) — why each methodological choice was made
- [docs/](docs/) — guides
- [examples/](examples/) — runnable notebooks (start with `01_quickstart.ipynb`)
- [ROADMAP.md](ROADMAP.md) — what's deliberately out of scope for v0.1

## Citing

If `probeit` is useful in published work, please cite the repository and, where relevant,
the methods it builds on: Hewitt & Liang (2019) for control tasks and selectivity,
Kriegeskorte et al. (2008) for RSA, Kornblith et al. (2019) for CKA, Belinkov (2022) for
the limits of probing.

## Licence

Apache-2.0.
