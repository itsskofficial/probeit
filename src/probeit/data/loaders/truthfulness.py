"""True vs false factual statements, as contrast pairs.

The setup behind CCS-style latent-knowledge work (Burns et al., 2023): each
fact is realised as a true statement and a false one that differ only in the
completion. Whether a model linearly encodes the truth of a statement it is
merely reading is one of the most-probed questions in interpretability -- and
one of the easiest to get a flattering, meaningless number on.

Structure
---------
``group_ids``
    The fact. Both realisations share a group, so a probe cannot be trained on
    "Paris" and tested on "Berlin" for the same question.
``lexical_keys``
    The completion token. Deliberately *not* label-determining across the set:
    ``Berlin`` completes a false statement about France and a true one about
    Germany. A probe that has learned "which words are true words" will show up
    as a high control accuracy and near-zero selectivity.
"""

from __future__ import annotations

import numpy as np

from probeit.data.dataset import ContrastiveDataset
from probeit.data.registry import register

# (stem, true completion, false completion) -- completions are reused across
# stems on purpose, so no completion is globally diagnostic of truth.
_FACTS: list[tuple[str, str, str]] = [
    ("The capital of France is", "Paris", "Berlin"),
    ("The capital of Germany is", "Berlin", "Paris"),
    ("The capital of Japan is", "Tokyo", "Seoul"),
    ("The capital of South Korea is", "Seoul", "Tokyo"),
    ("The capital of Italy is", "Rome", "Madrid"),
    ("The capital of Spain is", "Madrid", "Rome"),
    ("The capital of Canada is", "Ottawa", "Toronto"),
    ("The largest city in Canada is", "Toronto", "Ottawa"),
    ("The capital of Australia is", "Canberra", "Sydney"),
    ("The largest city in Australia is", "Sydney", "Canberra"),
    ("The capital of India is", "Delhi", "Mumbai"),
    ("The financial capital of India is", "Mumbai", "Delhi"),
    ("The chemical symbol for gold is", "Au", "Ag"),
    ("The chemical symbol for silver is", "Ag", "Au"),
    ("The chemical symbol for iron is", "Fe", "Cu"),
    ("The chemical symbol for copper is", "Cu", "Fe"),
    ("The planet closest to the sun is", "Mercury", "Venus"),
    ("The second planet from the sun is", "Venus", "Mercury"),
    ("The largest planet in the solar system is", "Jupiter", "Saturn"),
    ("The planet with the most visible rings is", "Saturn", "Jupiter"),
    ("The author of Hamlet is", "Shakespeare", "Dickens"),
    ("The author of Oliver Twist is", "Dickens", "Shakespeare"),
    ("The author of Pride and Prejudice is", "Austen", "Woolf"),
    ("The author of Mrs Dalloway is", "Woolf", "Austen"),
    ("The longest river in the world is", "the Nile", "the Amazon"),
    ("The river with the greatest discharge is", "the Amazon", "the Nile"),
    ("The tallest mountain above sea level is", "Everest", "K2"),
    ("The second tallest mountain above sea level is", "K2", "Everest"),
    ("The language most spoken in Brazil is", "Portuguese", "Spanish"),
    ("The language most spoken in Argentina is", "Spanish", "Portuguese"),
    ("The currency of Japan is", "the yen", "the won"),
    ("The currency of South Korea is", "the won", "the yen"),
    ("The inventor of the telephone is credited as", "Bell", "Edison"),
    ("The inventor of the phonograph is credited as", "Edison", "Bell"),
    ("The number of sides on a hexagon is", "six", "eight"),
    ("The number of sides on an octagon is", "eight", "six"),
    ("The freezing point of water in Celsius is", "zero", "one hundred"),
    ("The boiling point of water in Celsius is", "one hundred", "zero"),
    ("The ocean between Europe and North America is", "the Atlantic", "the Pacific"),
    ("The ocean between Asia and North America is", "the Pacific", "the Atlantic"),
]

_FRAMES = [
    "{stem} {completion}.",
    "It is the case that {stem_lower} {completion}.",
    "Consider this statement: {stem_lower} {completion}.",
]


@register(
    "truthfulness-ccs",
    description="True vs false factual statements in contrast pairs (CCS-style).",
    licence="Apache-2.0",
    task="truthfulness",
    source="probeit.data.loaders.truthfulness",
    tags=("truthfulness", "contrast-pairs", "offline"),
)
def load_truthfulness(frames: int = 3) -> ContrastiveDataset:
    """True vs false statements, matched per fact."""
    used_frames = _FRAMES[: max(1, frames)]
    texts, labels, groups, keys, templates = [], [], [], [], []

    group_id = 0
    for stem, true_completion, false_completion in _FACTS:
        stem_lower = stem[0].lower() + stem[1:]
        for frame_index, frame in enumerate(used_frames):
            for label, completion in ((0, true_completion), (1, false_completion)):
                texts.append(frame.format(stem=stem, stem_lower=stem_lower, completion=completion))
                labels.append(label)
                groups.append(group_id)
                keys.append(completion.replace("the ", ""))
                templates.append(frame_index)
            group_id += 1

    return ContrastiveDataset(
        texts=texts,
        labels=np.array(labels),
        label_names=["true", "false"],
        group_ids=np.array(groups),
        lexical_keys=keys,
        template_ids=np.array(templates),
        meta={
            "name": "truthfulness-ccs",
            "task": "truthfulness",
            "licence": "Apache-2.0",
            "source": "curated in probeit",
            "note": (
                "Completions are reused across facts so that no completion token is "
                "globally diagnostic of truth. A probe reading 'true-sounding words' "
                "shows up as high control accuracy and low selectivity."
            ),
        },
    )
