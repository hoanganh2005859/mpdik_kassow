"""SR-PPO-DLS (srpdik): safe residual PPO-guided seed correction for the locked pure-DLS KR810 solver.

This package is self-contained. It never imports from ``mpdik_kassow`` at runtime; the
kinematics/DLS math under ``srpdik.kinematics`` and ``srpdik.dls`` is a verified port whose
numerical equivalence to the source is asserted by ``tests/test_dls_regression.py``.

Phase ``core_algorithm`` scope: kinematics + locked DLS port, Dataset v2 loader, 62-D
observation, 7-D residual action, safety filter, paired reward, baseline cache and the
Gymnasium environment. PPO training itself is not implemented here.
"""

from srpdik.constants import ACTION_DIM, METHOD_NAME, OBSERVATION_DIM

__all__ = ["ACTION_DIM", "METHOD_NAME", "OBSERVATION_DIM", "__version__"]

__version__ = "0.1.0"
