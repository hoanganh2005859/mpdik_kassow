# OBSERVATION_20D.md -- the locked 20-D MPDIK-V6 observation

`srpdik/features/mpdik_observation.py::build_mpdik_observation` -> `np.ndarray` shape `(20,)`,
dtype `float32`, always finite.

## 1. Field order (locked, never reordered)

| slice | field | width |
| --- | --- | --- |
| `0:7` | `normalized_current_q` | 7 |
| `7:10` | `signed_position_error_world` | 3 |
| `10:13` | `signed_orientation_error_world` | 3 |
| `13:16` | `normalized_target_position` | 3 |
| `16:20` | `canonical_target_quaternion_wxyz` | 4 |

Total: **20**. There is no `previous_ppo_action` field and no `attempt_progress` field, under any
name, anywhere in this module -- verified statically by
`tests/test_static_v6_algorithm.py::test_no_previous_action_or_attempt_progress_identifiers_anywhere`
and by the builder's own signature (`build_mpdik_observation` accepts no rescue-context argument).

## 2. Normalization, per field

### A. `normalized_current_q` (7-D)

```
q_norm_j = clip(2 * (q_current_j - q_min_j) / (q_max_j - q_min_j) - 1, -1, 1)
```

`q_min`/`q_max` are the operational joint limits from `configs/robot.json`, identical to every
prior MPDIK version.

### B. `signed_position_error_world` (3-D)

```
e_pos = p_target - p_current(q_current)
signed_position_error_world = clip(e_pos / 0.85, -1, 1)
```

`p_current` is the forward-kinematics position of `q_current`. The 0.85 m scale is a fixed
physical constant (`POSITION_ERROR_SCALE_M`), never dataset mean/std.

### C. `signed_orientation_error_world` (3-D)

```
e_ori = Log(R_target @ R_current(q_current)^T)^vee
signed_orientation_error_world = clip(e_ori / pi, -1, 1)
```

World-frame SO(3) log-map / rotation-vector convention, identical to V4/V5
(`srpdik.kinematics.pose_error.orientation_error_vector_world`). The frame, multiplication order
and sign convention are the same in the environment, the tests, the preflight script, and the
evaluator -- there is exactly one implementation, shared by all four.

### D. `normalized_target_position` (3-D)

```
normalized_target_position = clip(target_position / 0.85, -1, 1)
```

Same fixed 0.85 m scale as V4/V5's workspace normalization.

### E. `canonical_target_quaternion_wxyz` (4-D)

The target quaternion, exactly as stored in Dataset V5 (`wxyz` order), canonicalized so the sign
is unique:

```
if w < 0: quaternion = -quaternion
```

`q` and `-q` represent the same rotation; this rule picks one representative deterministically so
the observation never flips discontinuously between the two. The `[w, x, y, z]` ordering itself is
unchanged from V5 -- it was verified against the source code before this file was written, never
assumed.

## 3. `current_q` across rescue attempts (V6 spec section 5.2)

```
attempt 1:               q_current = q_waypoint_start
after a finite failure:  q_current = result.q_solution     (this attempt's OWN result)
after a non-finite result: q_current unchanged
```

`q_waypoint_start` is the waypoint's own starting seed: the previous waypoint's *selected*
solution, or `q_initial` at waypoint 0 of a trial. It is **never** the failed baseline's own joint
result -- that result is discarded outright the moment the baseline fails (V6 spec section 4.3),
before any observation for this waypoint is ever built.

Because `q_current` (and therefore the position/orientation error fields) genuinely changes after
every finite attempt, the 20-D observation remains fully informative across a multi-attempt
rescue: PPO can see, from `current_q`'s errors alone, whether the previous seed moved it closer to
or farther from the target. There is no need for `previous_action` (PPO does not need to see its
own last output to know the *effect* it had -- that effect is already encoded in the new
`current_q`), and no need for `attempt_progress` (V6 spec section 9.7: the fixed per-attempt
`-0.003` incomplete-TCR under discount `gamma = 0.99` already makes an earlier success strictly
more valuable than a later one, without any explicit progress signal).

## 4. Checkpoint incompatibility

`OBSERVATION_DIM = 20` and `OBSERVATION_SCHEMA_VERSION = "kr810_mpdik_v6_target_aware_20d"`
(`srpdik/mpdik_constants.py`). `kr810_mpdik.checkpoint.assert_mpdik_v6_compatible` checks both the
dimension *and* the schema string, and rejects any mismatch with an explicit
"observation schema mismatch" message naming both numbers -- so a V5 checkpoint (28-D), a V4
checkpoint (20-D but a different schema/method identity), or a V3 checkpoint (18-D) is never
silently loaded as if it were a V6 checkpoint. See `tests/test_checkpoint_compat.py`.
