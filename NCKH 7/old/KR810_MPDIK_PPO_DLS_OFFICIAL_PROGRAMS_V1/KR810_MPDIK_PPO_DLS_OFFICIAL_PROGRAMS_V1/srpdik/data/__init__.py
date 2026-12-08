"""Dataset v2 access: discovery, fail-closed split guard, and the public trajectory loader.

Every path into Dataset v2 goes through an explicit, caller-supplied ``dataset_root``. Nothing
in this package hard-codes a dataset location, and nothing here ever returns a protected joint
reference (``q_reference`` and friends) to an observation, an action target, or a solver seed.
"""

from srpdik.data.dataset_v2 import DatasetV2, TrajectoryTargets, TrialRecord
from srpdik.data.discovery import discover_dataset_root, validate_dataset_root
from srpdik.data.split_guard import assert_split_access_allowed, is_split_access_allowed

__all__ = [
    "DatasetV2",
    "TrajectoryTargets",
    "TrialRecord",
    "assert_split_access_allowed",
    "discover_dataset_root",
    "is_split_access_allowed",
    "validate_dataset_root",
]
