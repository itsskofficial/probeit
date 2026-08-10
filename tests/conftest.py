"""Shared fixtures.

Everything here is synthetic and CPU-only. The unit suite must never need a
model, a download or a GPU -- that is what makes it runnable on every commit.
"""

from __future__ import annotations

import numpy as np
import pytest

from probeit.data import synthetic


@pytest.fixture(scope="session")
def separable():
    return synthetic.separable(seed=0)


@pytest.fixture(scope="session")
def noise_bundle():
    return synthetic.noise(seed=0)


@pytest.fixture(scope="session")
def lexical_only():
    return synthetic.lexical_only(seed=0)


@pytest.fixture(scope="session")
def leaky():
    return synthetic.leaky(seed=0)


@pytest.fixture(scope="session")
def contrast():
    return synthetic.contrast(seed=42)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
