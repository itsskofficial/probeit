"""The selectivity audit: how much of a probing result survives methodology.

Runs the same activations three ways and puts the numbers side by side:

``legacy``
    Random splits, global pre-CV standardisation. What most probing code does.
``corrected``
    Group-aware splits, in-fold standardisation. What it should do.
``control``
    The corrected pipeline on Hewitt & Liang control labels, giving
    ``selectivity = corrected - control``.

Two quantities fall out, and they answer different questions:

``leak``
    ``legacy_peak - corrected_peak``. How much of the headline number was an
    artefact of how the data was split.
``selectivity``
    How much of what remains is about the model rather than about surface
    forms the probe could memorise.

A result is only worth reporting if both survive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from probeit.activations import Activations
from probeit.data.dataset import ContrastiveDataset
from probeit.probe.linear import ProbeResult, linear

__all__ = ["AuditResult", "audit"]


@dataclass
class AuditResult:
    """Legacy vs corrected vs control, for one dataset and one model."""

    dataset_name: str
    model_name: str
    legacy: ProbeResult
    corrected: ProbeResult
    n_examples: int
    n_groups: int
    n_classes: int
    chance_accuracy: float

    # -- headline numbers ---------------------------------------------------

    @property
    def legacy_peak(self) -> float:
        return self.legacy.peak_accuracy

    @property
    def corrected_peak(self) -> float:
        return self.corrected.peak_accuracy

    @property
    def leak(self) -> float:
        """Accuracy attributable to the split, not to the model."""
        return self.legacy_peak - self.corrected_peak

    @property
    def control_peak(self) -> float | None:
        control = self.corrected.control_accuracies
        return None if control is None else float(control.max())

    @property
    def peak_selectivity(self) -> float | None:
        return self.corrected.peak_selectivity

    @property
    def selectivity_at_best_layer(self) -> float | None:
        """Selectivity at the layer with the best *accuracy*.

        Reported alongside peak selectivity because picking the layer that
        maximises selectivity and then quoting it is its own small selection
        effect.
        """
        if not self.corrected.control_available:
            return None
        index = int(np.argmax(self.corrected.accuracies))
        return self.corrected.per_layer[index].selectivity

    @property
    def verdict(self) -> str:
        """A blunt one-line reading of the audit.

        Order matters. "Nothing was decodable" is a more basic fact than "what
        was decodable was a shortcut", and a saturated control is a statement
        about the *measurement* rather than about the model -- reporting it as a
        shortcut would be actively misleading.
        """
        if self.peak_selectivity is None:
            return "UNCONTROLLED - no lexical_keys, so selectivity is unknown"

        if self.corrected_peak <= self.chance_accuracy + 0.05:
            return "NO SIGNAL - corrected accuracy is at chance"

        if self.control_peak is not None and self.control_peak > 0.95:
            return (
                "CONTROL SATURATED - the probe memorises every lexical type, so "
                "selectivity is a floor, not a measurement (use coarser lexical_keys)"
            )

        if self.peak_selectivity < 0.05:
            return "SHORTCUT - accuracy is explained by surface cues"
        if self.leak > 0.10:
            return "LEAK-DOMINATED - most of the headline number came from the split"
        if self.peak_selectivity < 0.15:
            return "WEAK - some signal beyond surface cues, but not much"
        return "SUBSTANTIVE - survives both group-aware splitting and the control task"

    @property
    def control_saturated(self) -> bool:
        """Whether the control task was so learnable that selectivity is bounded.

        When a lexical key identifies an example almost uniquely, a probe with
        enough capacity memorises the control perfectly. Selectivity is then
        ``task - 1.0`` regardless of how good the representation is. The fix is
        a coarser key or a lower-capacity probe, not a different conclusion.
        """
        return self.control_peak is not None and self.control_peak > 0.95

    # -- rendering ----------------------------------------------------------

    def summary_row(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "model": self.model_name,
            "n": self.n_examples,
            "chance": round(self.chance_accuracy, 4),
            "legacy": round(self.legacy_peak, 4),
            "corrected": round(self.corrected_peak, 4),
            "leak": round(self.leak, 4),
            "control": None if self.control_peak is None else round(self.control_peak, 4),
            "selectivity": (
                None if self.peak_selectivity is None else round(self.peak_selectivity, 4)
            ),
            "verdict": self.verdict,
        }

    def table(self):
        """Per-layer comparison as a ``pandas.DataFrame``."""
        import pandas as pd

        rows = []
        for legacy_layer, corrected_layer in zip(
            self.legacy.per_layer, self.corrected.per_layer, strict=True
        ):
            rows.append(
                {
                    "layer": corrected_layer.layer,
                    "legacy": legacy_layer.accuracy,
                    "corrected": corrected_layer.accuracy,
                    "leak": legacy_layer.accuracy - corrected_layer.accuracy,
                    "control": corrected_layer.control_accuracy,
                    "selectivity": corrected_layer.selectivity,
                    "sel_ci_low": corrected_layer.selectivity_ci_low,
                    "sel_ci_high": corrected_layer.selectivity_ci_high,
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> str:
        lines = [
            f"selectivity audit  {self.dataset_name}  on  {self.model_name}",
            f"  n={self.n_examples}  groups={self.n_groups}  classes={self.n_classes}  "
            f"chance={self.chance_accuracy:.4f}",
            f"  legacy peak     {self.legacy_peak:.4f}  (random split, global scaling)",
            f"  corrected peak  {self.corrected_peak:.4f}  (group split, in-fold scaling)",
            f"  leak            {self.leak:+.4f}",
        ]
        if self.control_peak is not None:
            lines += [
                f"  control peak    {self.control_peak:.4f}",
                f"  selectivity     {self.peak_selectivity:.4f} (peak), "
                f"{self.selectivity_at_best_layer:.4f} (at best-accuracy layer)",
            ]
        else:
            lines.append("  selectivity     UNAVAILABLE")
        lines.append(f"  verdict         {self.verdict}")
        if self.control_saturated:
            lines.append(
                "  ! control accuracy is at ceiling: the lexical keys identify examples "
                "almost uniquely. Selectivity cannot be interpreted until they are coarser."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"AuditResult({self.dataset_name}@{self.model_name}: "
            f"legacy={self.legacy_peak:.3f} corrected={self.corrected_peak:.3f} "
            f"leak={self.leak:+.3f} verdict={self.verdict.split(' -')[0]})"
        )


def audit(
    activations: Activations,
    dataset: ContrastiveDataset,
    *,
    model_name: str | None = None,
    n_splits: int = 5,
    seed: int = 42,
    C: float = 0.1,
    n_boot: int = 1000,
    layers: list[int] | None = None,
) -> AuditResult:
    """Run the legacy / corrected / control comparison on one dataset."""
    shared: dict[str, Any] = {
        "n_splits": n_splits,
        "seed": seed,
        "C": C,
        "n_boot": n_boot,
        "layers": layers,
    }
    legacy = linear(activations, dataset, pipeline="legacy", control_task=False, **shared)
    corrected = linear(activations, dataset, pipeline="corrected", control_task=True, **shared)

    resolved_model = model_name or str(activations.meta.get("model", "<unknown>"))
    return AuditResult(
        dataset_name=str(dataset.meta.get("name", "<unnamed>")),
        model_name=resolved_model,
        legacy=legacy,
        corrected=corrected,
        n_examples=len(dataset),
        n_groups=dataset.n_groups,
        n_classes=dataset.n_classes,
        chance_accuracy=dataset.chance_accuracy,
    )
