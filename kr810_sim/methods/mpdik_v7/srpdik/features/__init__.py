"""Observation construction: the locked 20-D target-aware MPDIK-V6 schema.

The legacy SR-PPO 62-D schema (``srpdik.features.observation``), V1-V3's 18-D schema, V4's 20-D
schema (no rescue-attempt context, different normalization vintage), and V5's 28-D schema (adds
``previous_ppo_action``/``attempt_progress``, both removed again in V6) are not part of this
package.
"""

from srpdik.features.mpdik_observation import (
    OBSERVATION_FIELDS,
    MPDIKObservationConfig,
    build_mpdik_observation,
    slice_of,
)

__all__ = [
    "OBSERVATION_FIELDS",
    "MPDIKObservationConfig",
    "build_mpdik_observation",
    "slice_of",
]
