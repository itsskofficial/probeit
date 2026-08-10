# Decisions

Why `probeit` is built the way it is. Each entry records the alternative that
was rejected, because that is usually the more useful half.

---

## 1. Two backends behind one protocol, and the backend is always recorded

**Decision.** `Backend` is a protocol. Two implementations ship: raw Hugging
Face (`backends/hf.py`) with forward hooks, and TransformerLens
(`backends/tlens.py`). `load(..., backend="auto")` resolves to raw HF.

**Why.** TransformerLens folds LayerNorm into adjacent weights and can centre
the writing weights. That is output-equivalent but it *changes the
residual-stream values you read out*, so CKA scores and probe accuracies can
differ between backends on the same checkpoint. Neither is wrong; they are
different measurements. Picking one and hiding the choice would make
cross-library comparisons quietly incomparable, so both are available and the
backend name plus its options go into every result record.

**Rejected.** Standardising on TransformerLens (excludes most recent
architectures). Standardising on raw HF only (loses the per-component hook
surface that circuit work needs).

**Consequence.** Adding `nnsight` later is a new file, not a rewrite.

---

## 2. Preprocessing happens inside the CV fold

**Decision.** `standardize="in_fold"` is the default; the scaler lives in an
sklearn `Pipeline` and is refit per fold. `standardize="global"` exists, is
labelled `legacy`, and is used only for the audit comparison.

**Why.** Fitting a scaler on the full matrix before cross-validation lets every
fold's test set contribute its mean and variance to training. The effect is
small once `n` is large, but it is never necessary and it is never zero.

**Rejected.** Silently fixing it and deleting the old path. The size of the gap
between the two is itself a finding worth measuring, so both stay.

---

## 3. `StratifiedGroupKFold` is the default splitter

**Decision.** `cv="group"` by default, splitting on `ContrastiveDataset.group_ids`.
`group_ids` is a **required** field.

**Why.** Probing datasets are built from minimal pairs, contrast pairs and
matched templates — near-duplicates by construction. A random split puts one
member of a pair in training and the other in test, so the probe is scored on
sentences it has effectively already seen. On `synthetic.leaky` this is worth
**+0.17 accuracy**; on real data it is the difference between a result and an
artefact.

**Rejected.** Making groups optional with a fallback to random splits. An
optional control is one nobody uses.

---

## 4. Control tasks are opt-out, and opting out is recorded

**Decision.** `control_task=True` by default. Without `lexical_keys` the run
still proceeds, but emits a warning, serialises `selectivity: null`, and renders
`UNCONTROLLED` in the summary.

**Why.** Hewitt & Liang (2019) showed a probe can hit high accuracy by
memorising lexical type→label mappings. Everyone cites this; almost nobody runs
the control, because it is extra work every single time. Making it the default
return value is the only thing that changes that.

**Rejected.** Hard-failing without `lexical_keys` (too rigid — sometimes you
genuinely want a quick decodability check). Silently skipping it (defeats the
purpose).

---

## 5. Control labels match the empirical marginal by default

**Decision.** `match_marginal=True`. Hewitt & Liang sample control labels
uniformly; `probeit` draws them to reproduce the real label distribution.

**Why.** With imbalanced classes, a uniform control changes the chance level, so
`task − control` conflates a shift in baseline with a difference in learnability.
Matching the marginal keeps the majority-class baseline fixed. `match_marginal=False`
restores the original behaviour.

---

## 6. Control-task feasibility is checked, and saturation is reported

**Decision.** `data.control.feasibility()` runs before every control task and
warns when keys are nearly collinear with CV groups. Separately,
`AuditResult.control_saturated` fires when control accuracy exceeds 0.95.

**Why.** Two opposite failure modes, both of which silently invalidate
selectivity:

- If each lexical type sits in a single CV group, the control is unlearnable by
  construction, control accuracy collapses, and selectivity is **spuriously high**.
- If a lexical key identifies an example almost uniquely, a high-capacity probe
  memorises the control perfectly, control accuracy pins at 1.0, and selectivity
  is a floor rather than a measurement.

The bundled `truthfulness-ccs` dataset hits the second case on GPT-2 and the
audit says so instead of reporting "shortcut".

**Consequence.** Choosing lexical-key granularity is a real design decision.
Too fine and the control saturates; too coarse and it measures nothing. The
bundled loaders document their choice.

---

## 7. Debiased CKA ships alongside linear CKA

**Decision.** `method="linear"` is the default; `"debiased"` (unbiased HSIC) and
`"rbf"` are available.

**Why.** The plug-in linear CKA estimator is biased upward at small `n`, and
40 examples per class against 768 dimensions is the normal probing regime — the
exact place the bias bites. Two independent Gaussian matrices score ~0.25 under
linear CKA and ~0.00 under debiased. A large gap between them is a warning that
the score is being carried by a few high-variance directions.

**Consequence.** Debiased CKA is not bounded to `[0, 1]` and can go slightly
negative. That is the estimator being honest.

---

## 8. Nothing task-specific may live in the engine

**Decision.** `src/probeit/` contains no dataset, hypothesis RDM or outcome
metric tied to a research question. Those live in `studies/`, which registers
them at import time. Enforced by an `import-linter` contract in CI.

**Why.** A library whose core namespace contains `self_token_logprob` is one
researcher's project with an API on top. The rule has to be mechanical, because
"we'll keep it clean" never survives the second study.

**Consequence.** Hypothesis RDMs are plugins: `rsa(..., rdms={"name": callable_or_matrix})`.
Core ships only `label_identity` and `hierarchical`, which are groupings rather
than theories.

---

## 9. Permutation tests for RSA, never analytic p-values

**Decision.** `geometry.rsa` uses an example-permutation null and applies
Benjamini–Hochberg across layers by default.

**Why.** An RDM over `n` examples has `n(n−1)/2` entries generated by `n`
points, so entries are heavily dependent and the analytic p-value on a Spearman
correlation between two RDMs is anticonservative. Separately, a 32-layer sweep
is 32 tests; reporting "the layers that came out significant" uncorrected
manufactures findings.

**Implementation note.** The naive version calls `spearmanr` inside the
permutation loop and is roughly two orders of magnitude too slow to use, which
is a large part of why layerwise RSA is usually published without a permutation
test. `stats._spearman_rdm_null` exploits three facts — permuting a symmetric
matrix leaves its upper-triangle value multiset invariant, so ranks can be
looked up rather than re-sorted; the permuted rank vector's mean and norm are
therefore constants; and the empirical rank vector is centred — reducing each
permutation to one dot product.

---

## 9b. Every technique gets a null and an interval, not just probes

**Decision.** No analysis returns a bare point estimate. CKA, RSA, the
silhouette and patching each ship a null hypothesis test and an uncertainty
interval, all FDR-corrected across layers.

**Why.** The controls in #2–#4 are probe-specific: selectivity needs a
classifier, group-aware CV needs a train/test split. Applying "controls on by
default" only where it was convenient would have left CKA and the silhouette
returning naked numbers — which is exactly the practice the library exists to
argue against.

**The nulls are not "greater than zero" tests**, because that question is
nearly always trivially yes:

| technique | null | what the p-value means |
|---|---|---|
| CKA | random re-pairing of the aligned examples | does the *matching* carry information beyond the gross geometry two activation sets share? |
| RSA | permuted example order of the hypothesis RDM | is the correspondence with the theory better than chance alignment? |
| silhouette | shuffled class labels | is this separation more than the label distribution alone produces? |
| patching | sign flips of per-pair effects | is the effect *consistent* across pairs? |

The CKA one earns its keep immediately: on `synthetic.separable`, where classes
have no genuine correspondence, CKA scores of ~0.33 sit on a null of ~0.35 and
come out non-significant. Reported bare, 0.33 reads as a finding.

**Rejected.** A "CKA > 0" test (uninformative), and a t-test for patching
(8–20 pairs, and normality is an unstated assumption the sign-flip test does
not need).

---

## 9c. Jackknife, not bootstrap, for similarity statistics

**Decision.** CKA and silhouette intervals use leave-one-out. Probe accuracies
and patching effects keep the bootstrap.

**Why.** Resampling with replacement puts duplicate rows into the sample, and a
duplicated example is perfectly similar to itself. For a similarity statistic
that inflates the estimate through the resampling scheme rather than through
anything in the data. Leave-one-out never duplicates. Accuracy has no such
pathology, so the bootstrap stays where it is appropriate.

**Consequence.** Both run off a precomputed `n × n` kernel or distance matrix,
which is also what makes 1000 permutations affordable — a naive implementation
recomputes an `n × d` matmul per resample and is far too slow to enable by
default. The Gram-form CKA is algebraically identical to the feature-space
formula, and a test asserts they agree to 1e-12.

---

## 10. Chance is the majority-class rate, not `1/n_classes`

**Decision.** `ContrastiveDataset.chance_accuracy` returns the majority-class
frequency.

**Why.** On a 90/10 split, `1/n_classes = 0.5` and a constant predictor gets
0.90. Reporting the former makes a useless probe look like a strong one.

---

## 11. The analysis core is pure numpy, torch is optional

**Decision.** `data`, `stats`, `probe.linear`, `geometry`, `report` and `study`
import only numpy/scipy/sklearn/pandas. Torch appears in `backends`,
`extraction`, `causal` and `probe.attention`, all resolved lazily.

**Why.** It means the entire invariant test suite runs with no model, no GPU and
no download, in seconds, on every commit. That is the difference between tests
that run and tests that are skipped in CI.

**Consequence.** `Activations` is a foundational pure-numpy type at the package
root, not part of the extraction subpackage.

---

## 12. `layer i` means "after block i"; the embedding is `"embed"`

**Decision.** `layers="all"` yields `0..n_blocks-1`, matching TransformerLens's
`blocks.{i}.hook_resid_post`. Hugging Face's `hidden_states[0]` (the embedding
output) is addressed only as `"embed"` and is never included in `"all"`.

**Why.** Hugging Face returns `n_blocks + 1` hidden states and TransformerLens
returns `n_blocks` residual sites. Silently mapping one onto the other is a
persistent off-by-one in cross-library comparisons. Refusing to be ambiguous is
cheaper than documenting the ambiguity.

---

## 13. Patching scope is explicit, and `whole` is flagged

**Decision.** `causal.patch(scope=...)` takes `whole`, `non_cue`, `cue` or
`last`. When the largest effect under `whole` lands in the earliest layers, the
result summary says so.

**Why.** Whole-residual replacement transfers the property you care about *and*
the tokens, the syntax and the positions. Early layers are largely token
identity, so a layer-0-maximal effect under `whole` is the expected consequence
of moving words around, not evidence of a mechanism. `non_cue` — patch
everything except the positions carrying the recorded lexical cue — is the
control that separates them.

**Not implemented.** Component-level patching (attention heads vs MLP
separately) needs the per-component hook surface and is on the roadmap. Shipping
three honest scopes beats shipping four with one that doesn't do what its name
says.

---

## 14. Absolute outcome metrics carry a warning

**Decision.** `causal.metrics` provides `token_set_logprob` (absolute) and
`logit_diff` (differential). The differential one is the default for `patch()`.

**Why.** If the metric reads the log-probability of tokens lexically related to
what was patched in, a large effect follows from moving those logits directly —
causal bypassing (Hahami et al., 2026). A differential metric between two
matched continuations cancels most of a global distribution shift.

---

## 15. Attention probes report held-out test accuracy

**Decision.** Group-aware 60/20/20 split, early stopping on validation, and the
reported number comes from the test split.

**Why.** Reporting the maximum validation accuracy across epochs is selecting on
the number you then report. With 40 epochs and a small validation set that is
worth several points on its own.

---

## 16. Golden numbers come from a pinned config, not from a publication

**Decision.** Three test layers. **A**: analytical invariants — no model, no
data, no reference numbers. **B**: golden values from
`synthetic.contrast(seed=42)`, recorded once. **C**: study reproductions, marked
`reproduction`, off by default, nightly.

**Why.** Correctness regression and reproduction of a published result are
different jobs that got conflated under one name. Only the second needs a paper.
For CI, a synthetic fixture is strictly better than a real model: faster, no
download, no licence question, no GPU. And float determinism across BLAS
backends and library versions is not good enough to gate commits on, so Layer C
does not.

**Consequence.** Recording expectations is a separate explicit script. A suite
that rewrites its own expectations on failure verifies nothing.

---

## 17. Reproduction is a shipped feature, not a claim

**Decision.** `StudySpec` = (dataset, model, revision, config, expected results,
tolerance). `probeit verify` re-runs and diffs. Anyone can register a study.

**Why.** The common use is not reproducing someone else's paper — it is stopping
*your own* numbers from drifting under a refactor, a scikit-learn release or a
torch upgrade. A missing expectation key is a failure, not a skip, because
silently dropping expectations is how reproduction suites rot.

---

## 18. `revision` is explicit everywhere

**Decision.** Every model load takes `revision`, it defaults to `"main"`, and it
is part of the activation cache key and every result record.

**Why.** Hugging Face repositories are mutable. `"main"` is not a reproducible
pin, and cached activations keyed without it will silently serve results from a
different checkpoint.

---

## 19. Secrets come from the environment only

**Decision.** No token, key or credential is ever read from a source file.
`HF_TOKEN` comes from the environment.

**Why.** Research code routinely ships with a hard-coded access token in a
notebook. It is a one-line habit that costs a credential rotation.

---

## 20. `argparse` for the CLI

**Decision.** No CLI framework dependency.

**Why.** `pip install probeit` should give a working `probeit` command with
nothing else pulled in. The CLI is a dozen subcommands, which argparse handles
without help.
