"""Resampling statistics: permutation tests, bootstrap CIs, FDR correction."""

from __future__ import annotations

from probeit.stats.tests import (
    BootstrapResult,
    PermutationResult,
    benjamini_hochberg,
    bootstrap_ci,
    jackknife_ci,
    paired_bootstrap_ci,
    permutation_test_paired,
    permutation_test_rdm,
    permutation_test_statistic,
    sign_flip_null,
)

__all__ = [
    "BootstrapResult",
    "PermutationResult",
    "benjamini_hochberg",
    "bootstrap_ci",
    "jackknife_ci",
    "paired_bootstrap_ci",
    "permutation_test_paired",
    "permutation_test_rdm",
    "permutation_test_statistic",
    "sign_flip_null",
]
