# Roadmap

What v0.1 deliberately does not do, and what comes next. The point of writing
this down is that "we could also add…" is how a focused library becomes an
unfocused one.

## In v0.1

- Layerwise linear probes with control tasks, selectivity and paired bootstrap CIs
- Legacy vs corrected vs control audit across datasets and models
- CKA (linear, debiased, RBF), RSA with permutation tests and FDR, PCA + silhouette
- Activation patching with `whole` / `non_cue` / `cue` / `last` scopes
- Learned attention-pooled probes with a real test split
- Raw Hugging Face and TransformerLens backends
- Versioned result records, figures drawn from records, pinned studies
- Four bundled datasets across four unrelated tasks, plus synthetic generators

## Next

**Amnesic probing (INLP / RLACE).** The natural completion of the selectivity
story. Selectivity asks whether a probe found something beyond surface form;
amnesic probing asks whether the model *uses* it — remove the direction, measure
the behavioural cost. Elazar et al. (2021) showed decodability and behavioural
importance diverge, and right now this library measures only the first.

**Component-level patching.** Attention heads and MLP outputs separately, not
just block-level residuals. Needs the per-component hook surface, so it lands
first on the TransformerLens backend. Deliberately left out of v0.1 rather than
shipped as a `scope="components"` that silently patches whole blocks.

**An nnsight backend.** Remote execution for models too large to hold locally.
The `Backend` protocol exists so this is a file, not a refactor.

**Probe-capacity control.** Hewitt & Liang's own answer to control saturation is
to limit probe capacity until the control stops being trivially solvable.
`truthfulness-ccs` on GPT-2 saturates today; a capacity sweep that reports
selectivity as a function of probe expressiveness would make that case
measurable rather than merely diagnosed.

**More bundled datasets.** Sycophancy, formality, coreference, factual recall.
The bar is a genuine group structure and a genuine lexical confound — anything
without both cannot be probed honestly and does not belong in the registry.

## Considered and rejected for now

**SAE training and analysis.** SAELens does this well. `probeit` sits above the
substrate layer; owning a second one would double the maintenance surface for
no gain. An SAE *feature*-space probe is a different matter — that is just
another activation source and would work today.

**A hook/intervention framework.** TransformerLens and nnsight are the
substrate. Reimplementing them would be the single fastest way to make this
library worse.

**Concept injection and introspection protocols.** A different research
question — behavioural self-report under intervention, rather than what a
representation encodes. It needs LLM judges, inter-judge agreement and a
leaderboard, none of which belong here. Correct home is a separate project
built *on* `probeit`.

**A web UI or hosted leaderboard.** Result records are JSON and figures render
from them. Anything more is a product, not a tool.

**Encoder-model support beyond probing.** Probes and geometry already work on
BERT-family activations. `causal.patch` assumes a next-token outcome, so masked
LMs need a different metric — small, but it needs doing properly rather than by
accident.

## Known limitations in v0.1

- **Control saturation is diagnosed, not solved.** When lexical keys identify
  examples nearly uniquely, a high-capacity probe memorises the control and
  selectivity becomes a floor. `probeit` reports this clearly; fixing it needs
  the probe-capacity sweep above.
- **Bootstrap over folds is imperfect.** CV folds are not independent, so
  fold-resampled intervals are somewhat optimistic. Better than a bare mean,
  worse than a properly nested procedure.
- **`cka()` aligns classes by group order.** Meaningful for matched datasets,
  much less so for unmatched ones. The re-pairing null now makes this visible —
  an unmatched dataset produces scores that sit on their own null — but there is
  still no warning at call time.
- **The jackknife assumes a smooth statistic.** Fine for CKA and the silhouette
  at the sample sizes here; it would understate uncertainty for something
  discontinuous.
- **Patching has no random-source control.** The sign-flip null tests whether an
  effect is consistent across pairs; it does not test whether the *specific*
  source mattered as opposed to any activation replacement. That needs a second
  set of model runs and is the obvious next control to add.
- **Float determinism across BLAS backends is not guaranteed.** Study
  reproductions carry an explicit tolerance and run nightly rather than
  per-commit for this reason.
- **The bundled `refusal-benign` prompts are deliberately mild.** Good enough to
  sit near a refusal boundary for probing; not a substitute for AdvBench if you
  are measuring refusal robustness rather than its representation.
