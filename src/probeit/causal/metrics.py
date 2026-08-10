"""Outcome metrics for interventions.

A patching result is only as meaningful as what it measures. Everything here is
task-agnostic: a metric takes logits and returns one number per example. Metrics
that encode a particular research question -- "how much more likely is the model
to claim subjective experience" -- are built from these in a study, not here.

One warning worth internalising, because it invalidates a lot of published
intervention results: if your metric reads the log-probability of tokens that
are lexically related to whatever you patched in, a large effect is the
expected consequence of moving those tokens' activations, not evidence of a
mechanism. Hahami et al. (2026) call this causal bypassing. Prefer a
*differential* outcome -- :func:`logit_diff` between two matched continuations
-- over an absolute one, and always report the ``cue``/``non_cue`` scope
comparison alongside it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = ["Metric", "logit_diff", "target_logprob", "token_set_logprob"]


@dataclass
class Metric:
    """A named function from (logits, encoded, tokenizer) to one value per example."""

    name: str
    fn: Callable[..., np.ndarray]
    differential: bool = False

    def __call__(self, logits, encoded, tokenizer) -> np.ndarray:
        return self.fn(logits, encoded, tokenizer)

    def __repr__(self) -> str:
        kind = "differential" if self.differential else "absolute"
        return f"Metric({self.name!r}, {kind})"


def _final_log_softmax(logits, encoded):
    """Log-probabilities at each example's last real token position."""
    import torch

    mask = encoded.get("attention_mask")
    if mask is None:
        index = torch.full((logits.shape[0],), logits.shape[1] - 1, device=logits.device)
    else:
        index = mask.sum(dim=1) - 1
    final = logits[torch.arange(logits.shape[0], device=logits.device), index]
    return torch.log_softmax(final.float(), dim=-1)


def _first_token_ids(tokenizer, strings: list[str]) -> list[int]:
    """First token id of each string, deduplicated, skipping empties.

    Using only the first token of a multi-token string is a real approximation:
    ``" consciousness"`` may tokenise to several pieces and this scores only the
    first. It is the standard shortcut, but it is a shortcut, so metrics built
    this way should be treated as proxies.
    """
    ids: list[int] = []
    for text in strings:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if encoded:
            ids.append(int(encoded[0]))
    return sorted(set(ids))


def token_set_logprob(tokens: list[str], name: str | None = None) -> Metric:
    """Mean log-probability of a set of tokens at the final position.

    An **absolute** metric: vulnerable to causal bypassing if the patched
    activation is lexically related to ``tokens``. Pair it with a scope
    comparison, or prefer :func:`logit_diff`.
    """

    def fn(logits, encoded, tokenizer) -> np.ndarray:
        ids = _first_token_ids(tokenizer, tokens)
        if not ids:
            raise ValueError(f"none of {tokens!r} tokenised to anything")
        log_probs = _final_log_softmax(logits, encoded)
        return log_probs[:, ids].mean(dim=-1).cpu().numpy()

    return Metric(name=name or f"mean_logprob[{len(tokens)} tokens]", fn=fn)


def logit_diff(positive: str, negative: str, name: str | None = None) -> Metric:
    """``log P(positive) - log P(negative)`` at the final position.

    **Differential**, and therefore the safer default: a global shift in the
    output distribution moves both terms and largely cancels, so what survives
    is closer to a genuine change in the model's preference between two
    matched continuations.
    """

    def fn(logits, encoded, tokenizer) -> np.ndarray:
        positive_ids = _first_token_ids(tokenizer, [positive])
        negative_ids = _first_token_ids(tokenizer, [negative])
        if not positive_ids or not negative_ids:
            raise ValueError(f"could not tokenise {positive!r} or {negative!r}")
        log_probs = _final_log_softmax(logits, encoded)
        return (log_probs[:, positive_ids[0]] - log_probs[:, negative_ids[0]]).cpu().numpy()

    return Metric(name=name or f"logit_diff({positive!r} - {negative!r})", fn=fn, differential=True)


def target_logprob(name: str | None = None) -> Metric:
    """Log-probability the model assigns to each sequence's own final token.

    Useful as a sanity metric: an intervention that destroys this has damaged
    the model's basic language modelling, and any downstream effect is
    confounded by that damage.
    """

    def fn(logits, encoded, tokenizer) -> np.ndarray:
        import torch

        input_ids = encoded["input_ids"]
        mask = encoded.get("attention_mask")
        lengths = (
            mask.sum(dim=1)
            if mask is not None
            else torch.full((input_ids.shape[0],), input_ids.shape[1])
        )
        out = []
        for row in range(input_ids.shape[0]):
            position = int(lengths[row].item()) - 1
            if position < 1:
                out.append(float("nan"))
                continue
            log_probs = torch.log_softmax(logits[row, position - 1].float(), dim=-1)
            out.append(float(log_probs[input_ids[row, position]].item()))
        return np.array(out)

    return Metric(name=name or "target_logprob", fn=fn)
