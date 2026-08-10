"""Rendering results as text and markdown.

The audit table is the artefact this library exists to produce, so it gets a
first-class renderer rather than being left to whoever is writing the paper.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["audit_table", "markdown_table", "probe_table"]


def markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> str:
    """A GitHub-flavoured markdown table from a list of dicts."""
    if not rows:
        return "_(no rows)_"
    columns = list(columns) if columns else list(rows[0])

    def render(value: Any) -> str:
        if value is None:
            return "--"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    lines = ["| " + " | ".join(columns) + " |"]
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        lines.append("| " + " | ".join(render(row.get(c)) for c in columns) + " |")
    return "\n".join(lines)


def audit_table(audits: Sequence[Any], fmt: str = "markdown") -> str:
    """The headline table: one row per (dataset, model).

    Columns are ordered to be read left to right as an argument -- what the
    naive pipeline claimed, what survives correct splitting, what the leak was,
    what a shortcut probe achieves, and what is left over.
    """
    columns = [
        "dataset",
        "model",
        "n",
        "chance",
        "legacy",
        "corrected",
        "leak",
        "control",
        "selectivity",
        "verdict",
    ]
    rows = [audit.summary_row() for audit in audits]
    if fmt == "markdown":
        return markdown_table(rows, columns)
    if fmt == "text":
        widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in columns}
        header = "  ".join(c.ljust(widths[c]) for c in columns)
        body = [
            "  ".join(
                (f"{r[c]:.4f}" if isinstance(r.get(c), float) else str(r.get(c, "--"))).ljust(
                    widths[c]
                )
                for c in columns
            )
            for r in rows
        ]
        return "\n".join([header, "-" * len(header), *body])
    raise ValueError(f"unknown format {fmt!r}; expected 'markdown' or 'text'")


def probe_table(result: Any, fmt: str = "markdown") -> str:
    """Per-layer probe results."""
    rows = []
    for probe in result.per_layer:
        row = {
            "layer": probe.layer,
            "accuracy": probe.accuracy,
            "ci": f"[{probe.ci_low:.3f}, {probe.ci_high:.3f}]",
            "balanced": probe.balanced_accuracy,
        }
        if probe.has_control:
            row["control"] = probe.control_accuracy
            row["selectivity"] = probe.selectivity
            row["sel_ci"] = f"[{probe.selectivity_ci_low:.3f}, {probe.selectivity_ci_high:.3f}]"
        rows.append(row)
    if fmt == "markdown":
        return markdown_table(rows)
    return "\n".join(str(r) for r in rows)
