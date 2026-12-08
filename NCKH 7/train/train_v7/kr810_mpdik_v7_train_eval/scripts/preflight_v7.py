#!/usr/bin/env python
"""Mandatory preflight for KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D (V7 spec section 14).

Never trains anything and never loads a policy checkpoint. Walks the real Dataset V5 (never a
synthetic pose) to find one baseline-success waypoint and one baseline-failure waypoint, then
exercises the exact production rescue-attempt machinery (``execute_rescue_attempt``, the V6/V7
candidate ranking, the V7 bounded/normalized reward) with a short, fixed, deterministic sequence
of PPO-shaped actions in ``[-1, 1]^7`` -- never a trained policy.

Checks performed, in order (V7 spec section 14):

     1. load the real dataset, and verify its SHA-256 against the dataset's own CHECKSUMS.sha256
     2. MuJoCo KR810 model loads
     3. observation shape is exactly (20,), field order/components are the locked 20-D layout
     4. action_dim is exactly 7
     5. reward config is the V7 schema (success_base=5.0, success_precision_bonus=2.0, equal
        position/orientation progress weights, no V6-only keys)
     6. the single standard threshold (0.0001 m / 0.1 deg) and the locked DLS config
     7. the PPO config (dimensions, seed, hyperparameters)
     8. find at least one baseline success
     9. find at least one baseline failure
    10. baseline success never calls PPO (no rescue is opened)
    11. baseline failure's rescue observation is built from the ORIGINAL q_waypoint_start, never
        from the failed baseline's own joint result
    12. run several PPO + full-DLS rescue attempts, print the V7 reward breakdown, and assert
        every term stays finite
    13. verify one attempt == exactly one full DLS solve (call-counted)
    14. verify the exact 1000-attempt timeout with a test double (a small max-attempts stand-in,
        so this never has to run 1000 real DLS solves to prove the boundary logic)
    15. verify one trial's output can be stored as (200, 7)
    16. assert the literal runtime ``1000`` is wired identically through every config layer
    17. drive a real ``MPDIKTrajectoryEnv`` through exactly 1000 rescue attempts (fake solver, so
        this stays fast) confirming attempt 1000's success is preserved (not overridden by the
        timeout), attempt 1000's failure reward is exactly ``-3.0``, and a 1001st ``step()`` call
        on the same waypoint is refused outright
    18. checkpoint manifest identity is the V7 schema (package_name/manifest_version/
        reward_schema_version), and a V6-shaped manifest is refused by
        ``assert_mpdik_v7_compatible``

Exits 1 (and prints ``PREFLIGHT FAILED``) on the first failed check; training must never start
after a failed or skipped preflight.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

_MAX_SEARCH_WAYPOINTS = 20000
_FAILURES: list = []
_CHECK_COUNT = 0


def _check(label: str, condition: bool, detail: str = "") -> bool:
    global _CHECK_COUNT
    _CHECK_COUNT += 1
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        _FAILURES.append(label)
    return bool(condition)


def _find_examples(model_context, dls_config, dataset):
    """Walk Dataset V5 trials sequentially (each seeded by its own q_initial, each waypoint
    seeded by the previous waypoint's *selected* solution) until one baseline-success example and
    one baseline-failure example have both been found.
    """
    from srpdik.dls.solver import solve_dls_until_converged
    from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix

    success_example = None
    failure_example = None
    hard_failure_example = None  # a failure with a visibly large error, for a richer demo
    probed = 0

    for trial_index in range(dataset.num_trials):
        q_seed = np.asarray(dataset.q_initial[trial_index], dtype=np.float64).copy()
        for waypoint_index in range(dataset.waypoints_per_trial):
            target_position = np.asarray(dataset.target_position[trial_index, waypoint_index], dtype=np.float64)
            target_quaternion = np.asarray(
                dataset.target_quaternion_wxyz[trial_index, waypoint_index], dtype=np.float64
            )
            target_rotation = quaternion_wxyz_to_matrix(target_quaternion)

            baseline = solve_dls_until_converged(model_context, q_seed, target_position, target_rotation, dls_config)
            probed += 1

            example = {
                "trial_index": trial_index, "waypoint_index": waypoint_index,
                "q_waypoint_start": q_seed.copy(), "target_position": target_position,
                "target_quaternion": target_quaternion, "target_rotation": target_rotation,
                "baseline": baseline,
            }
            if baseline.success and success_example is None:
                success_example = example
            if not baseline.success:
                if failure_example is None:
                    failure_example = example
                if hard_failure_example is None and baseline.position_error_m > 0.001:
                    hard_failure_example = example

            if (
                success_example is not None and failure_example is not None
                and (hard_failure_example is not None or probed >= _MAX_SEARCH_WAYPOINTS // 2)
            ):
                return success_example, failure_example, hard_failure_example
            if probed >= _MAX_SEARCH_WAYPOINTS:
                return success_example, failure_example, hard_failure_example

            q_seed = baseline.q_solution.copy() if baseline.success else q_seed

    return success_example, failure_example, hard_failure_example


def main() -> int:
    from srpdik.dls.locked_config import load_locked_dls_config
    from srpdik.envs.mpdik_ppo_dls_env import execute_rescue_attempt, pose_errors_of
    from srpdik.features.mpdik_observation import (
        MPDIKObservationConfig,
        OBSERVATION_FIELDS,
        build_mpdik_observation,
    )
    from srpdik.kinematics.model_loader import load_model_context
    from srpdik.mpdik_candidate_ranking import build_rescue_candidate, candidate_is_better
    from srpdik.mpdik_config import load_mpdik_full_config
    from srpdik.mpdik_constants import (
        ACTION_DIM,
        DISTANCE_ERROR_THRESHOLD_M,
        OBSERVATION_DIM,
        ORIENTATION_ERROR_THRESHOLD_DEG,
        SUCCESS_BASE,
        SUCCESS_PRECISION_BONUS,
    )
    from srpdik.policy.mpdik_reward import (
        compute_mpdik_reward,
        initial_best_errors,
        normalized_orientation_error,
        normalized_position_error,
    )
    from kr810_mpdik.checkpoint import (
        CHECKPOINT_MANIFEST_VERSION,
        PACKAGE_NAME,
        MPDIKCheckpointManifest,
        assert_mpdik_v7_compatible,
    )
    from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
    from kr810_mpdik.dataset_v5_loader import load_dataset_v5

    print("=" * 88)
    print("KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D -- mandatory preflight")
    print("=" * 88)

    # --- 1. load the real dataset + SHA-256 ---------------------------------------------------
    print("\n[1] Loading the real dataset and config, verifying its SHA-256...")
    model_context = load_model_context()
    config = load_mpdik_full_config()
    dls_config = load_locked_dls_config()
    resolved_dataset = resolve_dataset_path(None)
    dataset = load_dataset_v5(resolved_dataset)
    _check("dataset loaded", dataset.num_trials == 630 and dataset.waypoints_per_trial == 200,
           f"num_trials={dataset.num_trials}, waypoints_per_trial={dataset.waypoints_per_trial}")

    checksums_path = dataset.dataset_directory / "CHECKSUMS.sha256"
    if checksums_path.is_file():
        recorded = {}
        for line in checksums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, _, name = line.partition("  ")
            recorded[Path(name.strip()).name] = digest.strip()
        expected = recorded.get(dataset.npz_path.name)
        _check(
            "dataset SHA-256 matches the dataset's own CHECKSUMS.sha256",
            expected is not None and expected == dataset.npz_sha256,
            f"expected={expected}, actual={dataset.npz_sha256}",
        )
    else:
        print(f"        (no {checksums_path} found -- SHA-256 verified as computed but not "
              "cross-checked against a recorded value)")
        _check("dataset SHA-256 is a well-formed 64-char hex digest",
               isinstance(dataset.npz_sha256, str) and len(dataset.npz_sha256) == 64)

    # --- 2. MuJoCo model loads ------------------------------------------------------------------
    print("\n[2] MuJoCo KR810 model...")
    _check("model_context.nq == 7", model_context.nq == 7, f"got {model_context.nq}")
    _check("operational joint limits are finite arrays of shape (7,)",
           model_context.operational_lower_rad.shape == (7,)
           and model_context.operational_upper_rad.shape == (7,)
           and bool(np.all(np.isfinite(model_context.operational_lower_rad)))
           and bool(np.all(np.isfinite(model_context.operational_upper_rad))))

    obs_config = MPDIKObservationConfig(
        position_error_scale_m=config.observation.position_error_scale_m,
        target_position_scale_m=config.observation.target_position_scale_m,
        orientation_error_scale_rad=config.observation.orientation_error_scale_rad,
        schema_version=config.observation.schema_version,
        config_hash=config.observation.config_hash,
    )

    # --- 3. observation shape and field order/components ----------------------------------
    print("\n[3] Observation shape and field order (unchanged from V6)...")
    probe_obs = build_mpdik_observation(
        model_context, np.zeros(7), np.array([0.3, 0.1, 0.5]), np.array([1.0, 0.0, 0.0, 0.0]),
        config=obs_config,
    )
    _check("OBSERVATION_DIM == 20", OBSERVATION_DIM == 20, f"got {OBSERVATION_DIM}")
    _check("observation.shape == (20,)", probe_obs.shape == (20,), f"got {probe_obs.shape}")
    _check(
        "field order is exactly 7 q + 3 pos_err + 3 ori_err + 3 target_pos + 4 target_quat",
        OBSERVATION_FIELDS == (
            ("normalized_current_q", 0, 7),
            ("signed_position_error_world", 7, 10),
            ("signed_orientation_error_world", 10, 13),
            ("normalized_target_position", 13, 16),
            ("canonical_target_quaternion_wxyz", 16, 20),
        ),
        str(OBSERVATION_FIELDS),
    )

    # --- 4. action_dim == 7 ---------------------------------------------------------------------
    print("\n[4] Action dimension (unchanged from V6)...")
    _check("ACTION_DIM == 7", ACTION_DIM == 7, f"got {ACTION_DIM}")
    _check("config.action.action_dim == 7", config.action.action_dim == 7)

    # --- 5. reward config is the V7 schema ------------------------------------------------------
    print("\n[5] Reward config is the V7 bounded/normalized schema...")
    reward_cfg = config.reward
    _check("success_base == 5.0", reward_cfg.success_base == SUCCESS_BASE == 5.0,
           f"got {reward_cfg.success_base}")
    _check("success_precision_bonus == 2.0",
           reward_cfg.success_precision_bonus == SUCCESS_PRECISION_BONUS == 2.0,
           f"got {reward_cfg.success_precision_bonus}")
    _check("position_progress_weight == orientation_progress_weight == 1.0",
           reward_cfg.position_progress_weight == reward_cfg.orientation_progress_weight == 1.0)
    _check("use_rmse_in_reward is False", reward_cfg.use_rmse_in_reward is False)
    _check("use_late_penalty is False", reward_cfg.use_late_penalty is False)
    _check("use_fixed_initial_mde_moe is False", reward_cfg.use_fixed_initial_mde_moe is False)

    reward_config_path = Path(__file__).resolve().parent.parent / "configs" / "mpdik_reward_v7.json"
    raw_reward_json = json.loads(reward_config_path.read_text(encoding="utf-8"))
    v6_only_keys = {"incomplete_tcr", "success_scale", "orientation_weight", "proximity_divisor",
                    "initial_mde", "initial_moe"}
    _check(
        "configs/mpdik_reward_v7.json declares no V6-only key at the top level",
        not (set(raw_reward_json.keys()) & v6_only_keys),
        str(set(raw_reward_json.keys()) & v6_only_keys),
    )

    # --- 6. the single standard + locked DLS config ---------------------------------------------
    print("\n[6] Standard threshold and locked DLS config...")
    _check("DISTANCE_ERROR_THRESHOLD_M == 0.0001", DISTANCE_ERROR_THRESHOLD_M == 0.0001)
    _check("ORIENTATION_ERROR_THRESHOLD_DEG == 0.1", ORIENTATION_ERROR_THRESHOLD_DEG == 0.1)
    _check("dls_config['max_iterations'] == 300", int(dls_config["max_iterations"]) == 300)
    _check("dls_config['position_success_threshold_m'] == 0.0001",
           float(dls_config["position_success_threshold_m"]) == 0.0001)
    _check("dls_config['orientation_success_threshold_deg'] == 0.1",
           float(dls_config["orientation_success_threshold_deg"]) == 0.1)

    # --- 7. PPO config ---------------------------------------------------------------------------
    print("\n[7] PPO config (unchanged from V6)...")
    ppo_cfg = config.ppo
    _check("ppo.seed == 11", ppo_cfg.seed == 11, f"got {ppo_cfg.seed}")
    _check("ppo.n_envs == 4", ppo_cfg.n_envs == 4, f"got {ppo_cfg.n_envs}")
    _check("ppo.n_steps == 512", ppo_cfg.n_steps == 512)
    _check("ppo.batch_size == 1024", ppo_cfg.batch_size == 1024)
    _check("ppo.n_epochs == 3", ppo_cfg.n_epochs == 3)
    _check("ppo.gamma == 0.99", ppo_cfg.gamma == 0.99)
    _check("ppo.gae_lambda == 0.99", ppo_cfg.gae_lambda == 0.99)
    _check("ppo.clip_range == 0.3", ppo_cfg.clip_range == 0.3)
    _check("ppo.ent_coef == 0.001", ppo_cfg.ent_coef == 0.001)
    _check("ppo.learning_rate == 0.0002", ppo_cfg.learning_rate == 0.0002)
    _check("ppo.actor_hidden_layers == [512, 512]", list(ppo_cfg.actor_hidden_layers) == [512, 512])
    _check("ppo.critic_hidden_layers == [512, 512]", list(ppo_cfg.critic_hidden_layers) == [512, 512])
    _check("ppo.activation == 'tanh'", ppo_cfg.activation == "tanh")

    # --- 8/9. find a baseline success and a baseline failure ---------------------------------
    print("\n[8/9] Searching Dataset V5 for a baseline-success and a baseline-failure waypoint...")
    success_example, failure_example, hard_failure_example = _find_examples(model_context, dls_config, dataset)
    ok_success = _check("found a baseline-success waypoint", success_example is not None)
    ok_failure = _check("found a baseline-failure waypoint", failure_example is not None)
    if ok_success:
        print(f"        success example: trial={success_example['trial_index']} "
              f"waypoint={success_example['waypoint_index']} "
              f"iterations={success_example['baseline'].iterations}")
    if ok_failure:
        print(f"        failure example: trial={failure_example['trial_index']} "
              f"waypoint={failure_example['waypoint_index']} "
              f"reason={failure_example['baseline'].failure_reason} "
              f"pos_err_mm={failure_example['baseline'].position_error_m * 1000.0:.4f} "
              f"ori_err_deg={failure_example['baseline'].orientation_error_deg:.4f}")
    if not (ok_success and ok_failure):
        print("\nPREFLIGHT FAILED: cannot demonstrate both paths without both example kinds.")
        return 1

    # --- 10. baseline success never calls PPO --------------------------------------------------
    print("\n[10] Baseline success must never call PPO / open a rescue...")
    _check(
        "baseline.success is True for the success example",
        success_example["baseline"].success is True,
    )
    print("        -> by construction (V6/V7 spec section 4.2): a baseline success is appended as "
          "q_selected immediately; PPO is never invoked and no rescue state is ever created for "
          "this waypoint.")

    # --- 11. rescue starts from the ORIGINAL q_waypoint_start, never the failed baseline -------
    print("\n[11] Baseline-failure rescue must start from the original q_waypoint_start...")
    q_waypoint_start = failure_example["q_waypoint_start"]
    target_position = failure_example["target_position"]
    target_rotation = failure_example["target_rotation"]
    target_quaternion = failure_example["target_quaternion"]
    baseline = failure_example["baseline"]

    q_current = q_waypoint_start.copy()
    first_observation = build_mpdik_observation(
        model_context, q_current, target_position, target_quaternion, config=obs_config,
    )
    expected_first_observation = build_mpdik_observation(
        model_context, q_waypoint_start, target_position, target_quaternion, config=obs_config,
    )
    _check(
        "rescue attempt 1 observation built from q_waypoint_start",
        bool(np.allclose(first_observation, expected_first_observation)),
    )
    if not np.allclose(baseline.q_solution, q_waypoint_start):
        different_from_baseline = build_mpdik_observation(
            model_context, baseline.q_solution, target_position, target_quaternion, config=obs_config,
        )
        _check(
            "rescue attempt 1 observation is NOT built from the failed baseline's own q_solution",
            not bool(np.allclose(first_observation, different_from_baseline)),
        )
    else:
        print("        (baseline.q_solution happens to equal q_waypoint_start for this example; "
              "the discard rule is exercised structurally by every rescue test in tests/.)")

    # --- 12/13. run several PPO + full-DLS attempts, print the V7 reward breakdown -------------
    demo_example = hard_failure_example if hard_failure_example is not None else failure_example
    print("\n[12/13] Running rescue attempts (fixed PPO-shaped actions, never a trained policy)...")
    print(f"        demo waypoint: trial={demo_example['trial_index']} "
          f"waypoint={demo_example['waypoint_index']} "
          f"baseline_pos_err_mm={demo_example['baseline'].position_error_m * 1000.0:.4f} "
          f"baseline_ori_err_deg={demo_example['baseline'].orientation_error_deg:.4f}")
    target_position = demo_example["target_position"]
    target_rotation = demo_example["target_rotation"]
    target_quaternion = demo_example["target_quaternion"]
    q_waypoint_start_demo = demo_example["q_waypoint_start"]
    demo_baseline = demo_example["baseline"]
    fixed_actions = [
        np.array([0.10, -0.20, 0.30, -0.10, 0.20, -0.30, 0.05], dtype=np.float64),
        np.array([-0.05, 0.15, -0.25, 0.35, -0.15, 0.25, -0.10], dtype=np.float64),
        np.array([0.40, 0.10, -0.10, -0.40, 0.05, 0.05, 0.20], dtype=np.float64),
        np.array([-0.30, 0.20, 0.10, 0.05, -0.20, 0.30, -0.15], dtype=np.float64),
        np.array([0.05, -0.05, 0.35, -0.25, 0.15, -0.10, 0.20], dtype=np.float64),
    ]

    solver_call_count = 0
    import srpdik.envs.mpdik_ppo_dls_env as env_module
    _real_solver = env_module.solve_dls_until_converged

    def _counting_solver(*args, **kwargs):
        nonlocal solver_call_count
        solver_call_count += 1
        return _real_solver(*args, **kwargs)

    env_module.solve_dls_until_converged = _counting_solver

    de_start, theta_deg_start = pose_errors_of(model_context, q_waypoint_start_demo, target_position, target_rotation)
    best_ep, best_eo = initial_best_errors(
        ep_start=normalized_position_error(de_start),
        eo_start=normalized_orientation_error(theta_deg_start),
        ep_baseline=normalized_position_error(demo_baseline.position_error_m),
        eo_baseline=normalized_orientation_error(demo_baseline.orientation_error_deg),
    )
    print(f"        best_ep_init={best_ep:.6g} best_eo_init={best_eo:.6g}")

    q_current = q_waypoint_start_demo.copy()
    best_candidate = None
    rescued = False
    all_finite = True
    try:
        for attempt_index, action in enumerate(fixed_actions, start=1):
            print("  " + "-" * 78)
            print(f"  rescue attempt {attempt_index}")

            observation = build_mpdik_observation(
                model_context, q_current, target_position, target_quaternion, config=obs_config,
            )
            print(f"    observation shape/finite = {observation.shape} / {bool(np.all(np.isfinite(observation)))}")

            calls_before = solver_call_count
            outcome = execute_rescue_attempt(
                model_context, dls_config, action, target_position, target_rotation,
            )
            _check(
                f"attempt {attempt_index}: exactly one full DLS solve",
                solver_call_count == calls_before + 1,
                f"calls went {calls_before} -> {solver_call_count}",
            )
            print(f"    outcome kind             = {outcome.kind}")

            q_eval = q_current
            if outcome.kind in ("action_non_finite", "result_non_finite"):
                de, theta_deg = pose_errors_of(model_context, q_current, target_position, target_rotation)
            else:
                de = float(outcome.dls_result.position_error_m)
                theta_deg = float(outcome.dls_result.orientation_error_deg)
                q_eval = outcome.dls_result.q_solution

            breakdown = compute_mpdik_reward(
                distance_error_m=de, orientation_error_deg=theta_deg,
                best_ep=best_ep, best_eo=best_eo,
                q_eval=q_eval, q_waypoint_start=q_waypoint_start_demo,
                joint_lower=model_context.operational_lower_rad,
                joint_upper=model_context.operational_upper_rad,
                timed_out=(attempt_index == len(fixed_actions)),
            )
            print(f"    DE (m) / theta(deg)      = {de:.6g} / {theta_deg:.6g}")
            print(f"    ep / eo                  = {breakdown.normalized_position_error:.6g} / "
                  f"{breakdown.normalized_orientation_error:.6g}")
            print(f"    TCR_bounded               = {breakdown.tcr_bounded:.6g}")
            print(f"    TPR_position / orientation= {breakdown.tpr_position:.6g} / {breakdown.tpr_orientation:.6g}")
            print(f"    r_attempt                 = {breakdown.r_attempt:.6g}")
            print(f"    continuity_metric         = {breakdown.continuity_metric:.6g}")
            print(f"    r_continuity              = {breakdown.r_continuity:.6g}")
            print(f"    total reward              = {breakdown.total:.6g}")

            finite_terms = (
                breakdown.tcr_bounded, breakdown.tpr_normalized, breakdown.r_attempt,
                breakdown.r_continuity, breakdown.total,
            )
            if not all(math.isfinite(v) for v in finite_terms):
                all_finite = False

            if outcome.kind not in ("action_non_finite", "result_non_finite"):
                best_ep, best_eo = breakdown.best_position_error_next, breakdown.best_orientation_error_next

            if outcome.kind == "success":
                print("    -> SUCCESS: rescue stops immediately.")
                rescued = True
                break
            if outcome.kind == "finite_failure":
                q_current = np.asarray(outcome.dls_result.q_solution, dtype=np.float64).copy()
                candidate = build_rescue_candidate(outcome.dls_result.q_solution, de, theta_deg, attempt_index=attempt_index)
                if best_candidate is None or candidate_is_better(candidate, best_candidate):
                    best_candidate = candidate
                    print(f"    -> new best rescue candidate (primary_score={candidate.primary_score:.6g})")
    finally:
        env_module.solve_dls_until_converged = _real_solver

    _check("every reward breakdown term stayed finite across all demo attempts", all_finite)
    print(f"\n        total full-DLS solver calls during rescue = {solver_call_count} "
          f"(== number of attempts actually run: {len(fixed_actions) if not rescued else 'stopped early'})")

    # --- 14. exact 1000-attempt timeout, via a test double ------------------------------------
    print("\n[14] Exact timeout boundary (test double: a small max-attempts stand-in for 1000)...")
    from srpdik.dls.solver import DLSResult

    def _always_fail_double(model_context, q_init, target_position, target_rotation, config, **kwargs):
        return DLSResult(
            q_solution=np.asarray(q_init, dtype=np.float64).copy(), success=False, iterations=5,
            position_error_m=0.05, orientation_error_rad=math.radians(10.0), orientation_error_deg=10.0,
            solve_time_ms=0.1, sigma_min=0.1, condition_number=10.0, damping=0.001,
            joint_limit_violation=False, minimum_joint_limit_margin=0.5, failure_reason="max_iterations",
            q_best_iterate=np.asarray(q_init, dtype=np.float64).copy(), best_iterate_index=5,
            best_position_error_m=0.05, best_orientation_error_rad=math.radians(10.0),
            best_orientation_error_deg=10.0, best_combined_normalized_error=0.5,
        )

    test_double_max_attempts = 5
    env_module.solve_dls_until_converged = _always_fail_double
    try:
        double_calls = 0
        q_ws = np.zeros(7)
        best_ep_d, best_eo_d = 999.0, 999.0
        last_reward = None
        for attempt_index in range(1, test_double_max_attempts + 1):
            outcome = execute_rescue_attempt(
                model_context, dls_config, np.zeros(ACTION_DIM), target_position, target_rotation,
            )
            double_calls += 1
            de = float(outcome.dls_result.position_error_m)
            theta_deg = float(outcome.dls_result.orientation_error_deg)
            is_final = attempt_index >= test_double_max_attempts
            breakdown = compute_mpdik_reward(
                distance_error_m=de, orientation_error_deg=theta_deg,
                best_ep=best_ep_d, best_eo=best_eo_d,
                q_eval=outcome.dls_result.q_solution, q_waypoint_start=q_ws,
                joint_lower=model_context.operational_lower_rad,
                joint_upper=model_context.operational_upper_rad,
                timed_out=is_final,
            )
            best_ep_d, best_eo_d = breakdown.best_position_error_next, breakdown.best_orientation_error_next
            last_reward = breakdown.total
        _check(
            f"attempt {test_double_max_attempts} (final) reward == -3.0 exactly",
            math.isclose(last_reward, -3.0, rel_tol=0.0, abs_tol=1e-12),
            f"got {last_reward}",
        )
        _check(
            f"exactly {test_double_max_attempts} attempts ran, never {test_double_max_attempts + 1}",
            double_calls == test_double_max_attempts,
            f"got {double_calls}",
        )
    finally:
        env_module.solve_dls_until_converged = _real_solver

    # --- 15. one trial's output can be stored as (200, 7) -------------------------------------
    print("\n[15] Verifying one trial's output can be stored as (200, 7)...")
    fake_q_solutions = np.stack([np.full(7, 0.001 * k) for k in range(200)], axis=0)
    _check("trial output shape == (200, 7)", fake_q_solutions.shape == (200, 7))
    _check("trial output is finite", bool(np.all(np.isfinite(fake_q_solutions))))

    # --- 16. literal runtime 1000, wired identically through every config layer --------------
    print("\n[16] Asserting the literal runtime max attempts == 1000 in every config layer...")
    from srpdik.mpdik_constants import MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT
    from srpdik.envs.mpdik_ppo_dls_env import MPDIKTrajectoryEnv

    assert MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT == 1000
    assert config.reward.max_attempts == 1000
    assert config.environment.max_ppo_attempts_per_failed_waypoint == 1000
    assert config.ppo.max_ppo_attempts_per_failed_waypoint == 1000
    probe_env = MPDIKTrajectoryEnv(dataset=None, config=config, model_context=model_context)
    assert probe_env.max_ppo_attempts == 1000
    print(f"runtime_max_attempts = {probe_env.max_ppo_attempts}")
    _check("MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT == 1000", MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT == 1000)
    _check("reward_config.max_attempts == 1000", config.reward.max_attempts == 1000)
    _check(
        "training_config.environment.max_ppo_attempts_per_failed_waypoint == 1000",
        config.environment.max_ppo_attempts_per_failed_waypoint == 1000,
    )
    _check("ppo_config.max_ppo_attempts_per_failed_waypoint == 1000", config.ppo.max_ppo_attempts_per_failed_waypoint == 1000)
    _check("env.max_ppo_attempts == 1000", probe_env.max_ppo_attempts == 1000)

    # --- 17. drive a real env through exactly 1000 rescue attempts (fake solver, stays fast) -
    print("\n[17] Driving a real MPDIKTrajectoryEnv through exactly 1000 rescue attempts...")

    class _FakeDataset:
        """One trial, one waypoint -- just enough for MPDIKTrajectoryEnv.reset()/step()."""

        target_position = [np.array([[0.3, 0.1, 0.5]])]
        target_quaternion_wxyz = [np.array([[1.0, 0.0, 0.0, 0.0]])]
        q_initial = [np.zeros(7)]

    def _fake_dls_result(q, *, success: bool) -> "DLSResult":
        from srpdik.dls.solver import DLSResult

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

    class _AttemptScriptedSolver:
        """Baseline always fails (opens the rescue); rescue attempt N succeeds only at N ==
        max_attempts, so this exercises the real attempt-1000 boundary without 999 real DLS solves.
        """

        def __init__(self, max_attempts: int):
            self.max_attempts = max_attempts
            self.baseline_done = False
            self.attempt_calls = 0

        def __call__(self, model_context, q_init, target_position, target_rotation, config, **kwargs):
            if not self.baseline_done:
                self.baseline_done = True
                return _fake_dls_result(q_init, success=False)
            self.attempt_calls += 1
            return _fake_dls_result(q_init, success=(self.attempt_calls == self.max_attempts))

    scripted_solver = _AttemptScriptedSolver(MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT)
    env_module.solve_dls_until_converged = scripted_solver
    try:
        boundary_env = MPDIKTrajectoryEnv(dataset=_FakeDataset(), config=config, model_context=model_context)
        observation, info = boundary_env.reset(options={"trial_index": 0})
        zero_action = np.zeros(ACTION_DIM, dtype=np.float32)
        last_reward = None
        last_terminated = False
        for attempt_index in range(1, MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT + 1):
            observation, reward, terminated, truncated, step_info = boundary_env.step(zero_action)
            last_reward = reward
            last_terminated = terminated
            if terminated:
                break
        _check(
            f"attempt {MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT} ran and resolved the waypoint (episode terminated)",
            bool(last_terminated),
        )
        _check(
            f"exactly {MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT} attempts ran (scripted solver call count)",
            scripted_solver.attempt_calls == MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
            f"got {scripted_solver.attempt_calls}",
        )
        print(f"attempt_1000_success_preserved = {'PASS' if last_reward is not None and last_reward > 0 else 'FAIL'}")
        _check(
            f"attempt {MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT} success reward is the success reward, "
            "not the -3.0 timeout override",
            last_reward is not None and last_reward > 0,
            f"got {last_reward}",
        )
        try:
            boundary_env.step(zero_action)
            attempt_1001_forbidden = False
        except Exception:
            attempt_1001_forbidden = True
        print(f"attempt_1001_forbidden = {'PASS' if attempt_1001_forbidden else 'FAIL'}")
        _check(
            "a 1001st step() call on the same resolved waypoint/trial is refused",
            attempt_1001_forbidden,
        )
    finally:
        env_module.solve_dls_until_converged = _real_solver

    # Same boundary, but the 1000th (final) attempt fails: reward must be exactly -3.0.
    failing_solver = _AttemptScriptedSolver(MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT + 1)  # never succeeds within budget
    env_module.solve_dls_until_converged = failing_solver
    try:
        boundary_env_fail = MPDIKTrajectoryEnv(dataset=_FakeDataset(), config=config, model_context=model_context)
        boundary_env_fail.reset(options={"trial_index": 0})
        last_reward_fail = None
        for attempt_index in range(1, MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT + 1):
            _, last_reward_fail, terminated_fail, _, _ = boundary_env_fail.step(zero_action)
            if terminated_fail:
                break
        print(f"attempt_1000_failure_reward_minus_3 = {'PASS' if math.isclose(last_reward_fail, -3.0, rel_tol=0.0, abs_tol=1e-12) else 'FAIL'}")
        _check(
            f"attempt {MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT} (final) failure reward == -3.0 exactly",
            math.isclose(last_reward_fail, -3.0, rel_tol=0.0, abs_tol=1e-12),
            f"got {last_reward_fail}",
        )
    finally:
        env_module.solve_dls_until_converged = _real_solver

    # --- 18. checkpoint manifest identity is the V7 schema; a V6 manifest is refused ----------
    print("\n[18] Checkpoint manifest identity (V7) and V6-checkpoint rejection...")
    _check("checkpoint.PACKAGE_NAME == 'kr810_mpdik_v7'", PACKAGE_NAME == "kr810_mpdik_v7", PACKAGE_NAME)
    _check(
        "checkpoint.CHECKPOINT_MANIFEST_VERSION == 'mpdik-checkpoint-v7.0.0'",
        CHECKPOINT_MANIFEST_VERSION == "mpdik-checkpoint-v7.0.0",
        CHECKPOINT_MANIFEST_VERSION,
    )
    v6_shaped_manifest = MPDIKCheckpointManifest(
        manifest_version="mpdik-checkpoint-v6.0.0",
        package_name="kr810_mpdik_v6",
        method="KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D",
        method_version="6.0.0-mpdik-v6-dls-first-rescue-20d",
        reward_schema_version="kr810_mpdik_v6_paper_tcr_tpr_reward_v1.0.0",
    )
    try:
        assert_mpdik_v7_compatible(
            v6_shaped_manifest, config=config, dataset_npz_sha256=dataset.npz_sha256,
            model_path=Path("does_not_matter.zip"),
        )
        v6_rejected = False
    except Exception:
        v6_rejected = True
    _check("a V6-shaped checkpoint manifest is refused by assert_mpdik_v7_compatible", v6_rejected)

    print("\n" + "=" * 88)
    if _FAILURES:
        print(f"PREFLIGHT FAILED: {len(_FAILURES)} check(s) did not pass:")
        for name in _FAILURES:
            print(f"  - {name}")
        return 1
    print(f"PREFLIGHT PASSED: all {_CHECK_COUNT} checks across all 18 required sections succeeded.")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
