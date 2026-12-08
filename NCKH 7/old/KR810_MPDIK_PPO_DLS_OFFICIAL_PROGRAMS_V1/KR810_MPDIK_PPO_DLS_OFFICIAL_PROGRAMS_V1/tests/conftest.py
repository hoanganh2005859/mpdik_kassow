"""Shared pytest fixtures.

Every fixture here is small and self-contained: unit tests never iterate the full Dataset v2.
Tests that genuinely need the dataset take ``dataset_root``, which is skipped unless
``SRPDIK_DATASET_ROOT`` is set or a Dataset v2 root is auto-discoverable.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from srpdik.dls.locked_config import load_locked_dls_config, load_success_tiers
from srpdik.kinematics.model_loader import load_model_context
from srpdik.paths import project_root


@pytest.fixture(scope="session")
def model_context():
    """The compiled KR810 model, loaded once per test session."""
    return load_model_context()


@pytest.fixture(scope="session")
def dls_config():
    """The verified locked pure-DLS solver parameters."""
    return load_locked_dls_config()


@pytest.fixture(scope="session")
def success_tiers():
    return load_success_tiers()


@pytest.fixture(scope="session")
def dls_reference():
    """Reference values recorded from the mpdik_kassow source implementation."""
    path = project_root() / "tests" / "fixtures" / "dls_reference.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def dataset_root():
    """A Dataset v2 root, or skip.

    Resolution order: ``SRPDIK_DATASET_ROOT`` env var, then auto-discovery among the siblings of
    the project root. Never hard-codes a path.
    """
    from srpdik.data.discovery import discover_dataset_root

    explicit = os.environ.get("SRPDIK_DATASET_ROOT")
    if explicit:
        return Path(explicit)
    found = discover_dataset_root(search_roots=[project_root().parent], required=False)
    if found is None:
        pytest.skip("no Dataset v2 root found (set SRPDIK_DATASET_ROOT to run this test)")
    return found


@pytest.fixture
def sample_target(model_context):
    """A reachable target pose derived from FK at a fixed interior configuration."""
    from srpdik.kinematics.forward_kinematics import forward_kinematics

    q_target = np.array([0.35, 0.30, -0.25, 0.42, 0.15, -0.20, 0.10])
    fk = forward_kinematics(model_context, q_target)
    return fk.position.copy(), fk.rotation_matrix.copy()


@pytest.fixture
def q_base():
    """A fixed, comfortably interior base configuration."""
    return np.array([0.20, -0.40, 0.50, 0.30, -0.20, 0.10, 0.00])
