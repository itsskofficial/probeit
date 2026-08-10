"""Datasets, control tasks and the registry."""

from __future__ import annotations

from probeit.data import synthetic
from probeit.data.control import (
    ControlFeasibility,
    build_control_labels,
    control_dataset,
    feasibility,
)
from probeit.data.dataset import ContrastiveDataset
from probeit.data.registry import (
    DatasetEntry,
    describe_all,
    is_registered,
    list_datasets,
    load,
    register,
)

__all__ = [
    "ContrastiveDataset",
    "ControlFeasibility",
    "DatasetEntry",
    "build_control_labels",
    "control_dataset",
    "describe_all",
    "feasibility",
    "is_registered",
    "list_datasets",
    "load",
    "register",
    "synthetic",
]
