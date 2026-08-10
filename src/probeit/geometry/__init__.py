"""Representational geometry: CKA, RSA, and low-dimensional projections."""

from __future__ import annotations

from probeit.geometry.cka import CKAResult, cka, debiased_cka, linear_cka, rbf_cka
from probeit.geometry.lowdim import ProjectionResult, project, separation
from probeit.geometry.rsa import (
    RSAResult,
    empirical_rdm,
    hierarchical_rdm,
    label_identity_rdm,
    rsa,
)

__all__ = [
    "CKAResult",
    "ProjectionResult",
    "RSAResult",
    "cka",
    "debiased_cka",
    "empirical_rdm",
    "hierarchical_rdm",
    "label_identity_rdm",
    "linear_cka",
    "project",
    "rbf_cka",
    "rsa",
    "separation",
]
