"""Result records, tables and figures."""

from __future__ import annotations

from typing import Any

from probeit.report.schema import SCHEMA_VERSION, ResultRecord, load, save, serialize
from probeit.report.tables import audit_table, markdown_table, probe_table

__all__ = [
    "SCHEMA_VERSION",
    "ResultRecord",
    "audit_table",
    "figure_set",
    "figures",
    "load",
    "markdown_table",
    "probe_table",
    "save",
    "serialize",
]


def __getattr__(name: str) -> Any:
    """Import the matplotlib-backed figure module only on demand."""
    if name in ("figures", "figure_set"):
        from probeit.report import figures as figures_module

        return figures_module if name == "figures" else figures_module.figure_set
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
