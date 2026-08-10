"""Probes: linear, attention-pooled, and the selectivity audit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from probeit.probe.curves import LearningCurve, learning_curve, sample_size_report
from probeit.probe.linear import PIPELINES, LayerProbe, ProbeConfig, ProbeResult, linear
from probeit.probe.selectivity import AuditResult, audit

if TYPE_CHECKING:  # pragma: no cover
    from probeit.probe.attention import AttentionProbeResult as AttentionProbeResult
    from probeit.probe.attention import attention as attention

__all__ = [
    "PIPELINES",
    "AuditResult",
    "LayerProbe",
    "LearningCurve",
    "ProbeConfig",
    "ProbeResult",
    "attention",
    "audit",
    "learning_curve",
    "linear",
    "sample_size_report",
]


def __getattr__(name: str) -> Any:
    """Load the torch-backed attention probe only when it is asked for."""
    if name in ("attention", "AttentionProbeResult"):
        from probeit.probe import attention as attention_module

        return getattr(attention_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
