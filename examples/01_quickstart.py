"""Quickstart: what a probing number is worth.

Run it::

    python examples/01_quickstart.py

Everything up to the last section is synthetic, so it needs no model, no GPU and
no download, and finishes in a few seconds.

The point of the walkthrough: two datasets produce nearly identical probe
accuracy, and one of them is worthless. Accuracy cannot tell them apart.
Selectivity can.
"""

from __future__ import annotations

import probeit as pb


def rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ---------------------------------------------------------------------------
rule("1. Two datasets. One has real signal, one has a lexical shortcut.")

genuine = pb.data.synthetic.separable(seed=0)
shortcut = pb.data.synthetic.lexical_only(seed=0)

genuine_probe = pb.probe.linear(genuine.activations, genuine.dataset)
shortcut_probe = pb.probe.linear(shortcut.activations, shortcut.dataset)

print(f"genuine signal   peak accuracy = {genuine_probe.peak_accuracy:.4f}")
print(f"lexical shortcut peak accuracy = {shortcut_probe.peak_accuracy:.4f}")
print("\nBoth look good. Accuracy alone cannot distinguish them.")

print(f"\ngenuine signal   selectivity = {genuine_probe.peak_selectivity:.4f}")
print(f"lexical shortcut selectivity = {shortcut_probe.peak_selectivity:.4f}")
print(
    "\nThe control task assigns a random label to each lexical type. A probe that\n"
    "learned the property does badly on it; a probe that memorised surface forms\n"
    "does just as well. The difference is selectivity."
)


# ---------------------------------------------------------------------------
rule("2. The other leak: how you split the data.")

leaky = pb.data.synthetic.leaky(seed=0)
audit = pb.probe.audit(leaky.activations, leaky.dataset)
print(audit.summary())
print(
    "\nEvery example in a group shares a label and a large offset. A random split\n"
    "leaves some of each group in training, so the probe memorises group centroids.\n"
    "A group-aware split holds whole groups out. The gap is the leak."
)


# ---------------------------------------------------------------------------
rule("3. Per-layer detail, with intervals.")

print(shortcut_probe.table().round(4).to_string(index=False))


# ---------------------------------------------------------------------------
rule("4. Geometry, with statistics attached.")

cka = pb.geometry.cka(genuine.activations, genuine.dataset, reference=0)
print(cka.summary())

rsa = pb.geometry.rsa(
    genuine.activations, genuine.dataset, rdms=("label_identity",), n_permutations=500
)
print()
print(rsa.summary())

noise = pb.data.synthetic.noise(seed=0)
null_rsa = pb.geometry.rsa(
    noise.activations, noise.dataset, rdms=("label_identity",), n_permutations=500
)
print()
print(null_rsa.summary())
print("\nPure noise: nothing survives FDR correction, which is the correct answer.")


# ---------------------------------------------------------------------------
rule("5. Bring your own data.")

print(
    "A dataset needs two fields beyond texts and labels:\n\n"
    "  group_ids     what must not be split across a fold (minimal pairs,\n"
    "                contrast pairs, matched templates)\n"
    "  lexical_keys  the surface cue a shortcut-taking probe would use\n\n"
    "    ds = pb.ContrastiveDataset(\n"
    "        texts=my_texts,\n"
    "        labels=my_labels,\n"
    "        label_names=['truthful', 'deceptive'],\n"
    "        group_ids=my_pair_ids,\n"
    "        lexical_keys=my_surface_cue,\n"
    "    )\n"
)

for entry in pb.datasets.list_datasets():
    print(f"  bundled: {entry.name:<28} {entry.task}")


# ---------------------------------------------------------------------------
rule("6. With a real model (needs the 'hf' extra and a download).")

print(
    "    ds    = pb.datasets.load('agreement-minimal-pairs')\n"
    "    model = pb.load('gpt2')\n"
    "    acts  = pb.extract(model, ds, layers='all')\n"
    "    print(pb.probe.audit(acts, ds).summary())\n\n"
    "or from the command line:\n\n"
    "    probeit audit --datasets all --models gpt2 --out results/audit.json\n"
    "    probeit figures results/audit.json --out figs/\n"
)

try:
    model = pb.load("sshleifer/tiny-gpt2")
    dataset = pb.datasets.load("agreement-minimal-pairs", max_pairs=40)
    activations = pb.extract(model, dataset, layers="all")
    print(f"loaded a tiny model to prove the path works: {activations}")
    print("(d_model=2, so the numbers are meaningless -- only the plumbing is real)")
except Exception as exc:
    print(f"skipped the live model step: {type(exc).__name__}: {exc}")
