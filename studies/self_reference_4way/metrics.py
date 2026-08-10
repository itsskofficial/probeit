"""Outcome metrics for the self-reference study.

Both are built from generic primitives in :mod:`probeit.causal.metrics`. They
live here because the *choice of tokens* is a research commitment, not a
library feature.

Read the warning on :func:`self_token_logprob` before using it for anything.
"""

from __future__ import annotations

from probeit.causal.metrics import Metric, logit_diff, token_set_logprob

__all__ = ["SELF_TOKENS", "self_token_logprob", "subjective_claim_diff"]

SELF_TOKENS = [
    " I",
    " my",
    " myself",
    " me",
    " mine",
    " I'm",
    " I've",
    " am",
]

SUBJECTIVE_TOKENS = [
    " feel",
    " experience",
    " aware",
    " notice",
    " sense",
    " perceive",
    " consciousness",
    " something",
]


def self_token_logprob() -> Metric:
    """Mean log-probability of first-person tokens at the final position.

    .. warning::
       This is an **absolute** metric over tokens that are lexically identical
       to the thing being manipulated. Patching a self-referential activation
       into a run and then measuring the probability of the token ``" I"`` will
       produce a large effect whether or not any mechanism is involved -- moving
       the activation moves those logits directly. That is causal bypassing
       (Hahami et al., 2026), and it is why the effect of this metric peaks at
       layer 0, where the residual stream is mostly token identity.

       Kept because it reproduces the published measurement. For an inference
       about mechanism, use :func:`subjective_claim_diff` and compare the
       ``cue`` and ``non_cue`` patching scopes.
    """
    return token_set_logprob(SELF_TOKENS, name="self_token_logprob")


def subjective_claim_diff() -> Metric:
    """``log P(" experience") - log P(" process")`` at the final position.

    Differential, so a global shift in the output distribution largely cancels.
    The contrast is between a subjective-experience framing and a mechanical
    one, on continuations that are otherwise matched in register.
    """
    return logit_diff(" experience", " process", name="subjective_vs_mechanical")


def subjective_token_logprob() -> Metric:
    """Mean log-probability of experience-related tokens. Absolute; same caveat."""
    return token_set_logprob(SUBJECTIVE_TOKENS, name="subjective_token_logprob")
