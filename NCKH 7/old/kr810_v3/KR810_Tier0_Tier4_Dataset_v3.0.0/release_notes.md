# KR810 Tier0-Tier4 Dataset v3.0.0 -- Release Notes

## What changed from v2.0.0
- V2: 210 trajectories x 400 canonical waypoints x 3 difficulty trials (easy/medium/hard).
- V3: 630 trajectories x 200 canonical waypoints x 1 near-start trial (`near_waypoint_0`).
- Every trajectory now has an exact 1.0 m Cartesian arc length (recomputed independently from
  `target_position`, tolerance 1e-4 m) -- core trajectories via closed-form scale, random-challenge
  trajectories via a bounded amplitude bisection.
- Every trial's `q_initial` has an FK Cartesian position within 0.02 m of the trajectory's own
  first canonical waypoint, derived from the trajectory's protected reference solution by a small
  deterministic per-trajectory perturbation (never a single fixed configuration, never a future
  waypoint's reference).
- The V2 easy/medium/hard trial-difficulty system (independent candidate pools, calibrated
  percentile bands, `difficulty`/`difficulty_id`/`init_class` fields) is removed entirely from the
  active schema; this history is recorded here, not in the shipped data.
- Trajectory counts tripled per structural cell: each (shape, orientation_mode) core cell now has
  6 regular + 3 near_limit + 3 near_singular trajectories per split (was 2/1/1); each
  random-challenge family now has 15 trajectories per split (was 5).
- Tier 0 and Tier 1 (Point-IK, 6,000 samples) are unchanged in scope and count from v2.0.0.
- Input archive (v2.0.0) SHA-256: `a5e53fd8eb67d0c344507759ce76adfdd60954f6100dcb987ea4ad6e16eaf095`

## Contents
- 6000 Point-IK samples ({'development': 1200, 'validation': 1200, 'frozen_test': 3600})
- 630 trajectories, 126000 canonical waypoints
- 630 trials ({'development': 210, 'validation': 210, 'frozen_test': 210}), 1 per trajectory

## Scope
Tier 0-4 kinematics only. Out of scope: PPO, MPDIK, MAPPO, dynamics, actuators, controllers,
torque control, collision, real-robot/TCP calibration, ISO certification claims.
