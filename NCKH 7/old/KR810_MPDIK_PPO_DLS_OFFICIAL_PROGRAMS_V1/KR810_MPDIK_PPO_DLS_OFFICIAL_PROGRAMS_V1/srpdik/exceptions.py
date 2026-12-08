"""SR-PPO-DLS specific exceptions.

All srpdik verification/guard code is fail-closed: missing files, hash mismatches, unknown
dataset splits, or ambiguous authorization raise one of these rather than silently proceeding.
"""


class SRPDIKError(Exception):
    """Base class for all srpdik-specific errors."""


class SRPDIKConfigError(SRPDIKError):
    """Raised when a config file is missing, malformed, or fails a policy check."""


class ModelConfigurationError(SRPDIKError):
    """Raised when the compiled MuJoCo model does not match the expected robot definition."""


class KinematicsError(SRPDIKError):
    """Base class for kinematics computation failures (FK, Jacobian, pose error)."""


class InvalidJointVectorError(KinematicsError):
    """Raised when a joint vector fails shape, finiteness, or range validation."""


class NumericalKinematicsError(KinematicsError):
    """Raised when a kinematics computation produces a non-finite or invalid numerical result."""


class DLSSolverError(SRPDIKError):
    """Raised for unrecoverable DLS solver failures (distinct from a success=False result)."""


class DatasetError(SRPDIKError):
    """Raised when the Dataset v2 root is invalid, incomplete, or fails manifest verification."""


class SplitAccessDenied(SRPDIKError):
    """Raised when a caller requests a dataset split that policy forbids, or an unknown split."""


class ObservationError(SRPDIKError):
    """Raised when a built observation violates its locked shape/dtype/finiteness contract."""


class RewardError(SRPDIKError):
    """Raised when a reward computation produces a non-finite total (never silently zeroed)."""


class BaselineCacheError(SRPDIKError):
    """Raised on a stale, mis-keyed, or hash-mismatched pure-DLS baseline cache."""


class EnvironmentError_(SRPDIKError):
    """Raised on a fatal environment configuration or state-transition error."""


class TrainingConfigError(SRPDIKConfigError):
    """Raised when a PPO/training/curriculum config is missing, malformed, or inconsistent."""


class NormalizationError(SRPDIKError):
    """Raised on an observation-normalization schema, dimension, or freeze-policy violation."""


class CheckpointError(SRPDIKError):
    """Raised when a checkpoint's artifacts, manifest, or resume preconditions do not match."""


class CurriculumError(SRPDIKError):
    """Raised on an invalid curriculum stage definition or an inconsistent curriculum state."""


class TrainingError(SRPDIKError):
    """Raised on a fatal training-loop condition (non-finite loss, exhausted failure budget)."""
