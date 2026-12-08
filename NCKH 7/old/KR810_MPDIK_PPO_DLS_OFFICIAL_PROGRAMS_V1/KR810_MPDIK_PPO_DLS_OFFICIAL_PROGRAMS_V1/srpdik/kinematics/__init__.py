"""KR810 kinematics, ported verbatim (math-identical) from the mpdik_kassow reference repo.

Nothing in this package may be re-derived or "improved": the locked DLS experiment depends on
these exact conventions (world-frame pose error, world-frame geometric Jacobian, SO(3) log map,
normalized joint-limit margins). ``tests/test_dls_regression.py`` pins the ported behavior
against recorded reference values.
"""
