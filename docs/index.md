# probeit documentation

Probing classifiers you can trust.

## Start here

- **[Concepts](concepts.md)** — selectivity, the split leak, RDM statistics and
  patching scope. Read this before interpreting any number the library gives you.
- **[Studies](studies.md)** — pinning a result so it cannot drift, and writing
  your own.
- **[../README.md](../README.md)** — install, quickstart, the audit table.
- **[../DECISIONS.md](../DECISIONS.md)** — why each methodological choice was
  made, and what was rejected.
- **[../ROADMAP.md](../ROADMAP.md)** — what v0.1 deliberately does not do.

## Runnable

```bash
python examples/01_quickstart.py     # no model, no download, a few seconds
```

## The API in one page

```python
import probeit as pb

# -- data -------------------------------------------------------------------
ds = pb.datasets.load("agreement-minimal-pairs")   # or build your own
ds = pb.ContrastiveDataset(
    texts=..., labels=..., label_names=[...],
    group_ids=...,       # what must not be split across a fold
    lexical_keys=...,    # the surface cue a shortcut probe would use
)
pb.data.synthetic.separable() / .noise() / .lexical_only() / .leaky() / .contrast()

# -- model ------------------------------------------------------------------
model = pb.load("gpt2", backend="auto", revision="main", dtype="float32")
acts  = pb.extract(model, ds, layers="all", pooling="mean", token_level=False)

# -- probes -----------------------------------------------------------------
pb.probe.linear(acts, ds, pipeline="corrected", control_task=True)
pb.probe.audit(acts, ds)                    # legacy vs corrected vs control
pb.probe.attention(acts_token_level, ds)    # learned pooling, real test split
pb.probe.learning_curve(acts, ds, layer=6)

# -- geometry ---------------------------------------------------------------
pb.geometry.cka(acts, ds, reference="self", method="linear")   # or debiased/rbf
pb.geometry.rsa(acts, ds, rdms={...}, n_permutations=2000, correction="fdr_bh")
pb.geometry.project(acts, ds)               # PCA + silhouette

# -- causal -----------------------------------------------------------------
pb.causal.patch(model, ds, scope="non_cue", metric=pb.causal.logit_diff(" yes", " no"))

# -- statistics -------------------------------------------------------------
pb.stats.bootstrap_ci(values) / .paired_bootstrap_ci(a, b)
pb.stats.permutation_test_rdm(empirical, theory) / .benjamini_hochberg(p_values)

# -- output -----------------------------------------------------------------
pb.report.save(results, "results/run.json")
pb.report.audit_table(audits)               # markdown
pb.report.figure_set("results/run.json", "figs/")

# -- studies ----------------------------------------------------------------
pb.study.load_spec("studies/my_study")
pb.study.verify(spec)
```

## CLI

```bash
probeit datasets                                    # what's registered
probeit studies                                     # what's pinned
probeit run    --dataset truthfulness-ccs --model gpt2 --all --out results/r.json
probeit audit  --datasets all --models gpt2,EleutherAI/pythia-160m --out results/a.json
probeit verify studies/self_reference_4way
probeit figures results/a.json --out figs/
probeit cache  info | clear
```

## Layer indexing

`layer i` is the residual stream **after transformer block i** — the same thing
TransformerLens calls `blocks.{i}.hook_resid_post`. A 12-block model has layers
`0..11`.

Hugging Face returns `n_blocks + 1` hidden states, where `hidden_states[0]` is
the embedding output. That is addressed separately as `"embed"` and is **never**
included in `layers="all"`. Conflating the two is a persistent off-by-one when
comparing results across libraries, so `probeit` refuses to be ambiguous.
