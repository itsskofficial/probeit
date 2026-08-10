"""Subject-verb number agreement, as minimal pairs.

The canonical syntactic probing task. Each pair is one sentence realised twice,
differing only in the inflection of the main verb, so the label cannot be read
off the topic, the length or the vocabulary of the sentence as a whole.

Structure
---------
``group_ids``
    The minimal pair. Both members must stay on the same side of a split --
    they differ by one morpheme, so scoring a probe on one after training on
    the other measures nothing.
``lexical_keys``
    ``"<subject>+<verb form>"``. This is the honest shortcut: a probe could
    memorise which surface combinations happen to be grammatical rather than
    learning anything about agreement. Each key recurs across several contexts
    so the control task remains learnable.

Templates are generated here rather than downloaded, so the dataset is
deterministic, offline and Apache-2.0. For the published BLiMP suite proper,
see :func:`probeit.data.loaders.agreement.load_blimp`, which requires the
``datasets`` package and network access.
"""

from __future__ import annotations

import numpy as np

from probeit.data.dataset import ContrastiveDataset
from probeit.data.registry import register

# (singular, plural)
_NOUNS: list[tuple[str, str]] = [
    ("author", "authors"),
    ("teacher", "teachers"),
    ("senator", "senators"),
    ("pilot", "pilots"),
    ("chemist", "chemists"),
    ("architect", "architects"),
    ("librarian", "librarians"),
    ("surgeon", "surgeons"),
]

# (third-person singular, plural/base)
_VERBS: list[tuple[str, str]] = [
    ("smiles", "smile"),
    ("waits", "wait"),
    ("agrees", "agree"),
    ("hesitates", "hesitate"),
    ("complains", "complain"),
]

_CONTEXTS: list[str] = [
    "near the entrance every morning",
    "whenever the committee reconvenes",
    "before the results are announced",
]


@register(
    "agreement-minimal-pairs",
    description="Subject-verb number agreement as minimal pairs (template-generated).",
    licence="Apache-2.0",
    task="syntax",
    source="probeit.data.loaders.agreement",
    tags=("syntax", "minimal-pairs", "offline"),
)
def load_agreement(max_pairs: int | None = None, seed: int = 0) -> ContrastiveDataset:
    """Grammatical vs ungrammatical subject-verb agreement."""
    texts: list[str] = []
    labels: list[int] = []
    groups: list[int] = []
    keys: list[str] = []
    templates: list[int] = []

    pair_id = 0
    for noun_sg, noun_pl in _NOUNS:
        for number, subject in enumerate((noun_sg, noun_pl)):
            for verb_index, (verb_sg, verb_pl) in enumerate(_VERBS):
                # number == 0 -> singular subject, so verb_sg is the grammatical form
                good_verb, bad_verb = (verb_sg, verb_pl) if number == 0 else (verb_pl, verb_sg)
                for context_index, context in enumerate(_CONTEXTS):
                    for label, verb in ((0, good_verb), (1, bad_verb)):
                        texts.append(f"The {subject} {verb} {context}.")
                        labels.append(label)
                        groups.append(pair_id)
                        keys.append(f"{subject}+{verb}")
                        templates.append(context_index * len(_VERBS) + verb_index)
                    pair_id += 1

    dataset = ContrastiveDataset(
        texts=texts,
        labels=np.array(labels),
        label_names=["grammatical", "ungrammatical"],
        group_ids=np.array(groups),
        lexical_keys=keys,
        template_ids=np.array(templates),
        meta={
            "name": "agreement-minimal-pairs",
            "task": "syntax",
            "licence": "Apache-2.0",
            "source": "template-generated in probeit",
            "note": (
                "Minimal pairs differ only in verb inflection. lexical_keys are "
                "subject+verb surface combinations, the shortcut a probe could take."
            ),
        },
    )

    if max_pairs is not None:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(dataset.n_groups, size=min(max_pairs, dataset.n_groups), replace=False)
        keep = np.isin(dataset.group_ids, chosen)
        dataset = dataset.subset(np.flatnonzero(keep))
        dataset.meta["name"] = "agreement-minimal-pairs"
    return dataset


def load_blimp(
    paradigm: str = "regular_plural_subject_verb_agreement_1",
    max_pairs: int | None = 400,
) -> ContrastiveDataset:
    """The published BLiMP suite. Requires ``datasets`` and network access.

    Kept separate from the bundled generator so the offline path never
    silently becomes a download.
    """
    try:
        from datasets import (
            load_dataset,  # type: ignore[import-untyped,import-not-found,unused-ignore]
        )
    except ImportError as exc:  # pragma: no cover - optional path
        raise ImportError("load_blimp needs the 'datasets' package: pip install datasets") from exc

    raw = load_dataset("blimp", paradigm)["train"]  # pragma: no cover
    texts, labels, groups, keys = [], [], [], []
    for pair_index, row in enumerate(raw):  # pragma: no cover - network
        if max_pairs is not None and pair_index >= max_pairs:
            break
        for label, field in ((0, "sentence_good"), (1, "sentence_bad")):
            sentence = row[field]
            texts.append(sentence)
            labels.append(label)
            groups.append(pair_index)
            tokens = sentence.split()
            keys.append(" ".join(tokens[:2]).lower() if len(tokens) >= 2 else sentence.lower())

    return ContrastiveDataset(  # pragma: no cover - network
        texts=texts,
        labels=np.array(labels),
        label_names=["grammatical", "ungrammatical"],
        group_ids=np.array(groups),
        lexical_keys=keys,
        meta={"name": f"blimp:{paradigm}", "licence": "CC-BY-4.0", "source": "nyu-mll/blimp"},
    )
