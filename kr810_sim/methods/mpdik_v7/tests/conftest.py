import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


@pytest.fixture(scope="session")
def model_context():
    from srpdik.kinematics.model_loader import load_model_context

    return load_model_context()


@pytest.fixture(scope="session")
def full_config():
    from srpdik.mpdik_config import load_mpdik_full_config

    return load_mpdik_full_config()


@pytest.fixture(scope="session")
def dls_config():
    from srpdik.dls.locked_config import load_locked_dls_config

    return load_locked_dls_config()


@pytest.fixture(scope="session")
def dataset():
    from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
    from kr810_mpdik.dataset_v5_loader import load_dataset_v5

    return load_dataset_v5(resolve_dataset_path(None))


@pytest.fixture()
def obs_config(full_config):
    from srpdik.features.mpdik_observation import MPDIKObservationConfig

    return MPDIKObservationConfig(
        position_error_scale_m=full_config.observation.position_error_scale_m,
        target_position_scale_m=full_config.observation.target_position_scale_m,
        orientation_error_scale_rad=full_config.observation.orientation_error_scale_rad,
        schema_version=full_config.observation.schema_version,
        config_hash=full_config.observation.config_hash,
    )
