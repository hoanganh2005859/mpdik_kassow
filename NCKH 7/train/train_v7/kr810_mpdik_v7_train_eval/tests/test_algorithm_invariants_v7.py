"""V7 algorithm-invariant tests (V7 spec section 13, Tests 5-8, 29-30, 33) -- everything V7 must
NOT change: baseline-first pipeline, one-attempt-one-DLS-solve, the 1000-attempt cap, candidate
ranking, and the failure-propagation policy. These are the same invariants V6 locked; V7 is a
reward-only revision and must not disturb any of them.
"""

import math

import numpy as np
import pytest

from srpdik.dls.solver import DLSResult
from srpdik.envs.mpdik_ppo_dls_env import MPDIKTrajectoryEnv, execute_rescue_attempt
from srpdik.mpdik_candidate_ranking import build_rescue_candidate, candidate_is_better
from srpdik.mpdik_constants import MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT


class _FakeDataset:
    target_position = [np.array([[0.3, 0.1, 0.5]])]
    target_quaternion_wxyz = [np.array([[1.0, 0.0, 0.0, 0.0]])]
    q_initial = [np.zeros(7)]


def _fake_dls_result(q, *, success: bool) -> DLSResult:
    if success:
        pos_err, ori_err_deg, ori_err_rad = 0.00005, 0.05, math.radians(0.05)
    else:
        pos_err, ori_err_deg, ori_err_rad = 0.05, 10.0, math.radians(10.0)
    q = np.asarray(q, dtype=np.float64).copy()
    return DLSResult(
        q_solution=q, success=success, iterations=5, position_error_m=pos_err,
        orientation_error_rad=ori_err_rad, orientation_error_deg=ori_err_deg,
        solve_time_ms=0.05, sigma_min=0.1, condition_number=10.0, damping=0.001,
        joint_limit_violation=False, minimum_joint_limit_margin=0.5,
        failure_reason=None if success else "max_iterations",
        q_best_iterate=q.copy(), best_iterate_index=5, best_position_error_m=pos_err,
        best_orientation_error_rad=ori_err_rad, best_orientation_error_deg=ori_err_deg,
        best_combined_normalized_error=0.5,
    )


class _AlwaysSucceedBaselineSolver:
    """Every solve (baseline or rescue) succeeds immediately."""

    def __call__(self, model_context, q_init, target_position, target_rotation, config, **kwargs):
        return _fake_dls_result(q_init, success=True)


class _BaselineFailsThenRescueSucceedsAt(object):
    def __init__(self, succeed_at_attempt: int):
        self.succeed_at_attempt = succeed_at_attempt
        self.baseline_done = False
        self.attempt_calls = 0

    def __call__(self, model_context, q_init, target_position, target_rotation, config, **kwargs):
        if not self.baseline_done:
            self.baseline_done = True
            return _fake_dls_result(q_init, success=False)
        self.attempt_calls += 1
        return _fake_dls_result(q_init, success=(self.attempt_calls == self.succeed_at_attempt))


@pytest.fixture()
def env_module():
    import srpdik.envs.mpdik_ppo_dls_env as module

    original = module.solve_dls_until_converged
    yield module
    module.solve_dls_until_converged = original


# --- Test 5: baseline success never opens a rescue / never produces a PPO reward ---------------


def test_baseline_success_never_opens_rescue_or_ppo_reward(full_config, model_context, env_module):
    env_module.solve_dls_until_converged = _AlwaysSucceedBaselineSolver()
    env = MPDIKTrajectoryEnv(dataset=_FakeDataset(), config=full_config, model_context=model_context)
    with pytest.raises(Exception):
        # reset() fast-forwards past every baseline-success waypoint and, finding none needing a
        # rescue, hits the safety bound and raises -- proving no rescue/PPO reward was ever
        # produced for this baseline-success-only trial.
        env.reset(options={"trial_index": 0})
    assert env._rescue is None


# --- Test 6: baseline failure opens a rescue --------------------------------------------------


def test_baseline_failure_opens_rescue(full_config, model_context, env_module):
    env_module.solve_dls_until_converged = _BaselineFailsThenRescueSucceedsAt(3)
    env = MPDIKTrajectoryEnv(dataset=_FakeDataset(), config=full_config, model_context=model_context)
    observation, info = env.reset(options={"trial_index": 0})
    assert env._rescue is not None
    assert observation.shape == (20,)
    assert info["rescue_attempt_index"] == 1


# --- Test 7: exactly one full DLS solve per PPO step --------------------------------------------


def test_one_ppo_step_is_exactly_one_full_dls_solve(full_config, model_context, env_module):
    calls = {"n": 0}
    real_fail_then_succeed = _BaselineFailsThenRescueSucceedsAt(3)

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real_fail_then_succeed(*args, **kwargs)

    env_module.solve_dls_until_converged = counting
    env = MPDIKTrajectoryEnv(dataset=_FakeDataset(), config=full_config, model_context=model_context)
    env.reset(options={"trial_index": 0})
    calls_before = calls["n"]
    env.step(np.zeros(7, dtype=np.float32))
    assert calls["n"] == calls_before + 1


# --- Test 8: at most 1000 rescue attempts -------------------------------------------------------


def test_rescue_never_exceeds_1000_attempts(full_config, model_context, env_module):
    solver = _BaselineFailsThenRescueSucceedsAt(MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT + 1)  # never succeeds
    env_module.solve_dls_until_converged = solver
    env = MPDIKTrajectoryEnv(dataset=_FakeDataset(), config=full_config, model_context=model_context)
    env.reset(options={"trial_index": 0})
    zero_action = np.zeros(7, dtype=np.float32)
    terminated = False
    steps = 0
    while not terminated and steps <= MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT + 5:
        _, _, terminated, _, _ = env.step(zero_action)
        steps += 1
    assert steps == MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT
    assert solver.attempt_calls == MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT


# --- Test 29: failure propagation policy unchanged from V6 --------------------------------------


def test_failure_propagation_policy_string_unchanged_from_v6(full_config):
    assert (
        full_config.environment.recovery_policy
        == "dls_first_ppo_rescue_best_finite_result_propagation"
    )


def test_unresolved_waypoint_propagates_best_finite_candidate_not_baseline(full_config, model_context, env_module):
    """A waypoint that never succeeds still propagates the best FINITE rescue candidate (never
    the discarded baseline, never a q_best_iterate) -- V6/V7 spec section 8/9.
    """
    solver = _BaselineFailsThenRescueSucceedsAt(MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT + 1)
    env_module.solve_dls_until_converged = solver
    env = MPDIKTrajectoryEnv(dataset=_FakeDataset(), config=full_config, model_context=model_context)
    env.reset(options={"trial_index": 0})
    zero_action = np.zeros(7, dtype=np.float32)
    terminated = False
    while not terminated:
        _, _, terminated, _, info = env.step(zero_action)
    records = env.drain_waypoint_records()
    assert len(records) == 1
    record = records[0]
    assert record["waypoint_success"] is False
    assert record["waypoint_source"] == "ppo_rescue_best_finite_failure"


# --- Test 30: candidate ranking unchanged from V6 ------------------------------------------------


def test_candidate_ranking_formula_unchanged():
    from srpdik.mpdik_constants import DISTANCE_ERROR_THRESHOLD_M, ORIENTATION_ERROR_THRESHOLD_DEG

    candidate = build_rescue_candidate(np.zeros(7), 0.0002, 0.2, attempt_index=3)
    expected_primary = max(0.0002 / DISTANCE_ERROR_THRESHOLD_M, 0.2 / ORIENTATION_ERROR_THRESHOLD_DEG)
    expected_secondary = 0.0002 / DISTANCE_ERROR_THRESHOLD_M + 0.2 / ORIENTATION_ERROR_THRESHOLD_DEG
    assert candidate.primary_score == pytest.approx(expected_primary)
    assert candidate.secondary_score == pytest.approx(expected_secondary)

    better = build_rescue_candidate(np.zeros(7), 0.0001, 0.1, attempt_index=1)
    worse = build_rescue_candidate(np.zeros(7), 0.001, 1.0, attempt_index=2)
    assert candidate_is_better(better, worse) is True
    assert candidate_is_better(worse, better) is False


# --- Test 33: trajectory-level train log fires exactly once per completed trajectory -----------


def test_trajectory_log_fires_once_per_completed_trajectory(tmp_path, capsys):
    from types import SimpleNamespace
    from kr810_mpdik.train import _TrainingLogCallback

    class FakeEnv:
        def __init__(self, env_rank):
            self.env_rank = env_rank
            self._records = []

        def drain_waypoint_records(self):
            records, self._records = self._records, []
            return records

    class FakeCoordinator:
        num_trials = 630

        def record_waypoints(self, records):
            pass

        def statistics(self):
            return {
                "trials_issued": 0, "dataset_pass_count": 0, "unique_trials_visited": 0,
                "unique_waypoints_visited": 0, "waypoint_visit_count": 0,
            }

    class FakeRescueStats:
        def record(self, records):
            pass

    env = FakeEnv(0)
    for k in range(200):
        env._records.append({
            "trial_index": 7, "waypoint_index": k,
            "waypoint_success": k != 5, "baseline_success": k != 5,
            "ppo_rescue_used": k == 5, "ppo_rescue_success": False,
            "ppo_attempts_used": 1000 if k == 5 else 0,
        })

    callback = _TrainingLogCallback(
        tmp_path / "log.jsonl", [env], FakeCoordinator(), FakeRescueStats(), 1,
        trajectory_map={7: "traj_007"}, trajectory_log_every=1, waypoints_per_trial=200,
    )
    callback.model = SimpleNamespace(num_timesteps=999)
    callback._on_rollout_end()

    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("[train ")]
    assert len(lines) == 1
    assert "trial 8/630" in lines[0]
    assert "traj traj_007" in lines[0]
    assert "wp_success=199/200" in lines[0]
    assert "unresolved=1" in lines[0]
    assert callback._trajectories_completed == 1
    # A second, empty rollout must not re-emit the same trajectory's line.
    callback._on_rollout_end()
    out2 = capsys.readouterr().out
    assert not any(line.startswith("[train ") for line in out2.splitlines())
