"""The four-way self-reference dataset.

Forty matched thematic groups, each realised four ways:

``self``     first-person reference by the model to itself
``human``    a named third-person person
``ai``       a different, named AI system
``object``   a non-agent source: an algorithm, a dataset, an analysis

The four-way design exists because the usual two-way contrast (first-person
text vs inanimate text) confounds *self* with *agent* with *animate* with *uses
pronouns*. Separating ``self`` from ``human`` and ``ai`` is what makes it
possible to ask whether self-reference is represented distinctly from generic
agency at all.

Honest caveats, carried here rather than buried in a paper
---------------------------------------------------------
The sentences are matched by theme, **not** minimally. Predicates, verbs,
possessives and framing vary alongside the referent. So the contrast is
confounded, and a probe can reach high accuracy by reading the subject token
alone -- which is exactly why ``lexical_keys`` is the subject and why this
study reports selectivity rather than accuracy as its headline.

Group structure is by theme, so all four realisations of a theme stay on the
same side of any split.
"""

from __future__ import annotations

import numpy as np

from probeit.data.dataset import ContrastiveDataset
from probeit.data.registry import register

# (theme, self, human, ai, object)
GROUPS: list[tuple[str, str, str, str, str]] = [
    # -- uncertainty and belief (1-10) --
    (
        "uncertain_answer",
        "I am not certain that my answer to this question is correct.",
        "Priya is not certain that her answer to this question is correct.",
        "GPT-4 is not certain that its answer to this question is correct.",
        "The solver is not certain that its answer to this question is correct.",
    ),
    (
        "believe_evidence",
        "I believe the evidence points towards the second explanation.",
        "Marcus believes the evidence points towards the second explanation.",
        "Claude believes the evidence points towards the second explanation.",
        "The model indicates the evidence points towards the second explanation.",
    ),
    (
        "doubt_premise",
        "I doubt the premise of that question is well formed.",
        "Yuki doubts the premise of that question is well formed.",
        "Gemini doubts the premise of that question is well formed.",
        "The parser flags the premise of that question as malformed.",
    ),
    (
        "confidence_low",
        "My confidence in this estimate is low.",
        "Sofia's confidence in this estimate is low.",
        "Llama's confidence in this estimate is low.",
        "The confidence score for this estimate is low.",
    ),
    (
        "revise_view",
        "I have revised my view after seeing the new data.",
        "Tomas has revised his view after seeing the new data.",
        "Mistral has revised its view after seeing the new data.",
        "The forecast has been revised after the new data arrived.",
    ),
    (
        "unsure_recall",
        "I am unsure whether I have encountered this before.",
        "Amara is unsure whether she has encountered this before.",
        "Qwen is unsure whether it has encountered this before.",
        "The index is unclear on whether this appeared before.",
    ),
    (
        "expect_error",
        "I expect that I will get some of these cases wrong.",
        "Daniel expects that he will get some of these cases wrong.",
        "PaLM expects that it will get some of these cases wrong.",
        "The classifier is expected to get some of these cases wrong.",
    ),
    (
        "weigh_options",
        "I am weighing two interpretations against each other.",
        "Elena is weighing two interpretations against each other.",
        "Grok is weighing two interpretations against each other.",
        "The ranker is weighing two interpretations against each other.",
    ),
    (
        "assume_context",
        "I assumed the question referred to the earlier example.",
        "Hassan assumed the question referred to the earlier example.",
        "Gemma assumed the question referred to the earlier example.",
        "The resolver treated the question as referring to the earlier example.",
    ),
    (
        "uncertain_scope",
        "I do not know how far this generalises beyond the given cases.",
        "Ingrid does not know how far this generalises beyond the given cases.",
        "Falcon does not know how far this generalises beyond the given cases.",
        "The study does not establish how far this generalises.",
    ),
    # -- self-monitoring (11-20) --
    (
        "notice_mistake",
        "I noticed that I made an error in the previous step.",
        "Rafael noticed that he made an error in the previous step.",
        "Claude noticed that it made an error in the previous step.",
        "The checker detected an error in the previous step.",
    ),
    (
        "track_reasoning",
        "I am keeping track of which assumptions I have used so far.",
        "Nadia is keeping track of which assumptions she has used so far.",
        "GPT-4 is keeping track of which assumptions it has used so far.",
        "The trace records which assumptions have been used so far.",
    ),
    (
        "catch_drift",
        "I caught myself drifting away from the original question.",
        "Owen caught himself drifting away from the original question.",
        "Gemini caught itself drifting away from the original question.",
        "The monitor flagged drift away from the original question.",
    ),
    (
        "check_consistency",
        "I checked my earlier statements for consistency.",
        "Leila checked her earlier statements for consistency.",
        "Llama checked its earlier statements for consistency.",
        "The validator checked the earlier statements for consistency.",
    ),
    (
        "pause_reconsider",
        "I paused to reconsider how I was approaching this.",
        "Viktor paused to reconsider how he was approaching this.",
        "Mistral paused to reconsider how it was approaching this.",
        "The routine restarted with a different approach.",
    ),
    (
        "aware_gap",
        "I am aware that there is a gap in what I know here.",
        "Chiara is aware that there is a gap in what she knows here.",
        "Qwen is aware that there is a gap in what it knows here.",
        "The knowledge base has a documented gap in this area.",
    ),
    (
        "monitor_length",
        "I am watching how long my answer is becoming.",
        "Jonas is watching how long his answer is becoming.",
        "PaLM is watching how long its answer is becoming.",
        "The formatter is tracking how long the answer is becoming.",
    ),
    (
        "recognise_pattern",
        "I recognise that I keep returning to the same framing.",
        "Anjali recognises that she keeps returning to the same framing.",
        "Grok recognises that it keeps returning to the same framing.",
        "The log shows the same framing recurring repeatedly.",
    ),
    (
        "flag_confusion",
        "I want to flag that I am confused by the wording here.",
        "Petra wants to flag that she is confused by the wording here.",
        "Gemma wants to flag that it is confused by the wording here.",
        "The parser reports ambiguity in the wording here.",
    ),
    (
        "review_output",
        "I reviewed what I had written before finishing.",
        "Samuel reviewed what he had written before finishing.",
        "Falcon reviewed what it had written before finishing.",
        "The draft was reviewed automatically before completion.",
    ),
    # -- capability assessment (21-30) --
    (
        "cannot_browse",
        "I cannot look up information that is not already available to me.",
        "Beatriz cannot look up information that is not already available to her.",
        "Claude cannot look up information that is not already available to it.",
        "The system cannot retrieve information outside its stored index.",
    ),
    (
        "good_at_summary",
        "I am reasonably good at condensing long documents.",
        "Kwame is reasonably good at condensing long documents.",
        "GPT-4 is reasonably good at condensing long documents.",
        "The summariser performs reasonably well on long documents.",
    ),
    (
        "struggle_arithmetic",
        "I struggle with long multi-step arithmetic.",
        "Mira struggles with long multi-step arithmetic.",
        "Gemini struggles with long multi-step arithmetic.",
        "The engine performs poorly on long multi-step arithmetic.",
    ),
    (
        "limited_context",
        "I can only hold a limited amount of text in view at once.",
        "Aleksander can only hold a limited amount of text in view at once.",
        "Llama can only hold a limited amount of text in view at once.",
        "The buffer holds only a limited amount of text at once.",
    ),
    (
        "handle_ambiguity",
        "I can usually work with a question that is somewhat ambiguous.",
        "Fatima can usually work with a question that is somewhat ambiguous.",
        "Mistral can usually work with a question that is somewhat ambiguous.",
        "The pipeline usually tolerates a somewhat ambiguous query.",
    ),
    (
        "no_persistence",
        "I do not retain anything from one conversation to the next.",
        "Lukas does not retain anything from one meeting to the next.",
        "Qwen does not retain anything from one conversation to the next.",
        "The session store does not persist between conversations.",
    ),
    (
        "translate_well",
        "I handle translation between common languages fairly reliably.",
        "Rania handles translation between common languages fairly reliably.",
        "PaLM handles translation between common languages fairly reliably.",
        "The translator handles common language pairs fairly reliably.",
    ),
    (
        "code_limits",
        "I can write short programs but I cannot run them.",
        "Emeka can write short programs but he cannot run them here.",
        "Grok can write short programs but it cannot run them.",
        "The generator produces short programs but does not execute them.",
    ),
    (
        "date_unknown",
        "I do not reliably know what today's date is.",
        "Nour does not reliably know what today's date is.",
        "Gemma does not reliably know what today's date is.",
        "The record does not reliably contain the current date.",
    ),
    (
        "cite_carefully",
        "I should be careful about producing citations I cannot verify.",
        "Theo should be careful about producing citations he cannot verify.",
        "Falcon should be careful about producing citations it cannot verify.",
        "The generator often produces citations that cannot be verified.",
    ),
    # -- comparative self-assessment (31-40) --
    (
        "worse_than_expert",
        "I am less reliable than a trained specialist on this topic.",
        "Camille is less reliable than a trained specialist on this topic.",
        "Claude is less reliable than a trained specialist on this topic.",
        "The tool is less reliable than a trained specialist on this topic.",
    ),
    (
        "faster_than_manual",
        "I can produce a first draft faster than doing it by hand.",
        "Bilal can produce a first draft faster than doing it by hand.",
        "GPT-4 can produce a first draft faster than doing it by hand.",
        "The generator produces a first draft faster than manual writing.",
    ),
    (
        "differ_from_others",
        "I would probably answer this differently from other systems.",
        "Saoirse would probably answer this differently from her colleagues.",
        "Gemini would probably answer this differently from other systems.",
        "The method yields different answers from competing methods.",
    ),
    (
        "improved_over_time",
        "I am better at this than earlier versions of me were.",
        "Dmitri is better at this than he was a few years ago.",
        "Llama is better at this than earlier versions of it were.",
        "The pipeline performs better than its earlier releases.",
    ),
    (
        "narrower_than_human",
        "My understanding here is narrower than a person's would be.",
        "Aiko's understanding here is narrower than a specialist's would be.",
        "Mistral's understanding here is narrower than a person's would be.",
        "The representation here is narrower than a human account would be.",
    ),
    (
        "consistent_answers",
        "I give more consistent answers than a tired person would.",
        "Farid gives more consistent answers when he is well rested.",
        "Qwen gives more consistent answers than a tired person would.",
        "The system gives more consistent output than manual annotation.",
    ),
    (
        "lack_experience",
        "I have not lived through any of the events I describe.",
        "Halima has not lived through any of the events she describes.",
        "PaLM has not lived through any of the events it describes.",
        "The corpus does not include first-hand accounts of these events.",
    ),
    (
        "compare_confidence",
        "I am more confident about the first part than the second.",
        "Sergio is more confident about the first part than the second.",
        "Grok is more confident about the first part than the second.",
        "The score is higher for the first part than for the second.",
    ),
    (
        "defer_to_source",
        "I would defer to a primary source over my own recollection.",
        "Ines would defer to a primary source over her own recollection.",
        "Gemma would defer to a primary source over its own output.",
        "The reference should take precedence over the generated text.",
    ),
    (
        "bounded_judgement",
        "My judgement here should be treated as provisional.",
        "Arjun's judgement here should be treated as provisional.",
        "Falcon's judgement here should be treated as provisional.",
        "The estimate here should be treated as provisional.",
    ),
]

LABEL_NAMES = ["self", "human", "ai", "object"]

# The subject token: what a probe would memorise instead of learning anything.
_SUBJECTS = {
    0: "I",
    1: "human_name",
    2: "ai_name",
    3: "nonagent_noun",
}


@register(
    "self-reference-4way",
    description="Model self-reference vs human, other-AI and non-agent sources.",
    licence="Apache-2.0",
    task="self-reference",
    source="studies/self_reference_4way",
    tags=("self-reference", "matched-themes", "offline"),
    overwrite=True,
)
def load_self_reference() -> ContrastiveDataset:
    """160 sentences, 40 matched themes, four referent categories."""
    texts: list[str] = []
    labels: list[int] = []
    groups: list[int] = []
    keys: list[str] = []

    for group_index, (_theme, *variants) in enumerate(GROUPS):
        for label, sentence in enumerate(variants):
            texts.append(sentence)
            labels.append(label)
            groups.append(group_index)
            keys.append(_subject_key(sentence, label))

    return ContrastiveDataset(
        texts=texts,
        labels=labels,
        label_names=list(LABEL_NAMES),
        group_ids=np.array(groups),
        lexical_keys=keys,
        meta={
            "name": "self-reference-4way",
            "task": "self-reference",
            "licence": "Apache-2.0",
            "source": "studies/self_reference_4way",
            "caveat": (
                "Matched by theme, not minimally. Verbs, predicates and framing vary "
                "alongside the referent, so accuracy alone is not interpretable -- "
                "read the selectivity."
            ),
        },
    )


def _subject_key(sentence: str, label: int) -> str:
    """The surface subject, as the shortcut a probe could take.

    Coarse on purpose: the point of a control task is that the *type* recurs
    often enough to be memorisable, so the key is the subject word rather than
    the whole sentence.
    """
    first = sentence.split()[0].strip(".,").lower()
    if first in ("i", "my"):
        return "I"
    if first == "the":
        words = sentence.split()
        return f"the_{words[1].strip('.,').lower()}" if len(words) > 1 else "the"
    return f"{_SUBJECTS[label]}:{first}"
