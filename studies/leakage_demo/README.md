# Study: leakage demo

A ground-truth check that `probeit`'s two central mechanisms still work. No
model, no network, fully deterministic — it runs on every commit.

```bash
probeit verify studies/leakage_demo
```

## What it pins

**The split leak is real.** `synthetic.leaky` gives every group a shared label
and a large random offset, over a signal that barely generalises. A random split
leaves part of each group in training, so the probe memorises group centroids.

| | value |
|---|---|
| legacy peak (random split) | 0.6950 |
| corrected peak (group-aware split) | 0.5250 |
| **leak** | **+0.1700** |
| chance | 0.5000 |

If that gap ever collapses, group-aware CV has stopped holding groups out and
every "corrected" number the library reports is wrong.

**The control task is real.** Control accuracy sits at 0.60 against a corrected
accuracy of 0.53, so selectivity is −0.05: there is nothing here beyond what a
memorising probe finds. The verdict is `NO SIGNAL`, which is correct — the
generalisable signal in this generator is deliberately near-nil.

## Why a study rather than a unit test

It is both. `tests/unit/test_promises.py` asserts the *properties* (leak > 0.08,
selectivity < 0.15) as invariants. This study pins the *exact values*, which
catches numerical drift that stays inside the invariant bounds — a scikit-learn
solver change, say, or a numpy RNG change.

It also serves as the reference example of a study with no model: it supplies
`build_activations(spec, dataset)` and declares `model="synthetic"`. Use the
same shape to pin results for a model `probeit` does not wrap, or for
activations you cached elsewhere.

## Regenerating

```bash
python scripts/record_expectations.py studies/leakage_demo
```

Only when you intend the numbers to change, and say why in the commit message.
