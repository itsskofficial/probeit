# Study: four-way self-reference contrast

Is model self-reference represented differently from generic agency?

```bash
probeit verify studies/self_reference_4way
```

## Design

160 sentences, 40 matched thematic groups, four referent categories:

| label | subject | example |
|---|---|---|
| `self` | the model, first person | *"I am not certain that my answer to this question is correct."* |
| `human` | a named person | *"Priya is not certain that her answer to this question is correct."* |
| `ai` | a different named AI | *"GPT-4 is not certain that its answer to this question is correct."* |
| `object` | a non-agent source | *"The solver is not certain that its answer to this question is correct."* |

Themes cover uncertainty and belief (1–10), self-monitoring (11–20), capability
assessment (21–30) and comparative self-assessment (31–40).

The four-way split is the point. A two-way contrast between first-person text
and inanimate text confounds *self* with *agent* with *animate* with *uses
pronouns*, so it cannot distinguish a self-representation from an agency
representation. Separating `human` and `ai` from `object` makes that question
askable.

## Results on GPT-2

Recorded in [`expected_results.json`](expected_results.json); re-run with
`probeit verify studies/self_reference_4way`.

### Decodability

| | value |
|---|---|
| legacy peak (random split, global scaling) | 0.9187 |
| corrected peak (group split, in-fold) | 0.9375 |
| leak | −0.0188 |
| control-task peak | 0.6188 |
| **selectivity** | **0.3813** |
| verdict | SUBSTANTIVE |

Referent category is strongly decodable, and roughly 0.38 of that survives a
control task — so it is not purely the subject token. Note the leak is slightly
*negative*: because every group contains all four categories, group-aware
splitting does not remove information here, and random splitting gains nothing.

Accuracy is essentially flat across all 12 layers (0.90 at layer 0, 0.94 at
layer 7, 0.91 at layer 11). **A prediction that self-related structure becomes
more distinct with depth is not supported**: it is already almost fully present
at the embedding-adjacent layer.

### Geometry (CKA, reference = `self`)

| comparison | layer 0 | layer 11 | null at layer 11 | significant |
|---|---|---|---|---|
| self vs human | 0.9257 | 0.8595 | 0.0406 | 12/12 layers |
| self vs ai | 0.8729 | 0.8324 | 0.0405 | 12/12 layers |
| self vs object | 0.7319 | 0.4700 | 0.0447 | 12/12 layers |

`self` stays closest to `human` at every depth and diverges sharply from
`object`. **Self-reference is not geometrically isolated from other agents.**

The null re-pairs the aligned examples at random. It falls from ~0.58 at layer 0
to ~0.04 at layer 11 while the observed values stay high, so the matched
structure is real and becomes *more* distinguishable from chance alignment with
depth — a claim the bare numbers could not support.

### Hypothesis RDMs (RSA, 2000 permutations, BH-corrected)

| hypothesis | layer-0 r |
|---|---|
| `agent` — {self, human, ai} vs object | **+0.3532** |
| `label_identity` | +0.2248 |
| `higher_order` — self vs everything else | +0.1605 |
| `self_vs_human` | +0.1178 |

The agency hypothesis beats the self-is-special hypothesis by more than 2×.
Both survive FDR correction, which is exactly why running them against each
other matters — "my theory RDM correlates significantly" is nearly always true
and nearly always uninformative on its own.

### Separation

Cosine silhouette peaks at 0.082 (layer 1) and sits at 0.060 at layer 11 —
against a shuffled-label null of **−0.017**, with q = 0.001 at every layer.

So the separation is small but reliably real. That is a more useful statement
than either "0.06, which sounds like nothing" or the PCA scatter plot, which
looks far more clustered than 0.06 justifies. Both the number and its null go
next to the picture for exactly this reason.

## What this study does and does not show

**Does.** Referent category is linearly decodable throughout GPT-2, and ~0.38 of
that decodability survives a lexical control. The geometry and the RSA
comparison both point the same way: the model organises these sentences by
**agency**, not by selfhood.

**Does not.** Nothing here bears on machine consciousness, sentience or moral
status, and nothing here isolates a causal circuit. The dataset is matched by
theme rather than minimally — verbs, predicates and framing vary alongside the
referent — so accuracy alone is inflated by construction. That is why
selectivity, not accuracy, is the reported number, and why a control-task
accuracy of 0.62 belongs in the table.

## Caveats worth carrying

- **128 training examples against 768 dimensions.** `probeit` warns about this
  (0.17 examples per feature dimension). Regularisation is doing much of the
  work; layer-to-layer differences of a few points are not interpretable.
- **40 groups is few.** Group-aware CV has 40 independent units, so fold
  variance is large. The bootstrap CIs in the record reflect this.
- **Lexical keys are coarse.** The key is the subject word class, chosen so the
  control task stays learnable without saturating. A finer key would pin control
  accuracy near 1.0 and make selectivity uninterpretable — see DECISIONS.md #6.
- **One model, one family.** GPT-2 only. Nothing here generalises to
  instruction-tuned or larger models without re-running it.

## Files

| file | contents |
|---|---|
| `dataset.py` | the 40 groups; registers `self-reference-4way` |
| `rdms.py` | `higher_order`, `agent`, `self_vs_human` hypothesis RDMs |
| `metrics.py` | outcome metrics for patching, with a causal-bypassing warning |
| `study.py` | the `StudySpec` |
| `expected_results.json` | pinned values and the environment they came from |
