# 05 — DLS Implementation

## DLS Formula (Exact Code Implementation)

### Normal Equations Form

Per iteration, `dls_single_update()` (`solver.py:129-292`) solves:

$$\Delta q = \left(J^\top W J + \lambda^2 I_7\right)^{-1} J^\top W e$$

via `np.linalg.solve(A, b)` where:
- $A = J^\top W J + \lambda^2 I_7$  (`solver.py:211`)
- $b = J^\top W e$  (`solver.py:212`)

**NOT** the right/transpose form $J^\top(JJ^\top + \lambda^2 I)^{-1}e$.  
**Never** `np.linalg.inv`.

**Evidence:** `srpdik/dls/solver.py:209-215`

---

## Weight Matrix

$$W = \text{diag}(w_p, w_p, w_p, w_o, w_o, w_o) = \text{diag}(1.0, 1.0, 1.0, 0.2, 0.2, 0.2)$$

- `position_weight` = 1.0  (`configs/dls_locked.json:34`)
- `orientation_weight` = 0.2  (`configs/dls_locked.json:32`)

Code: `solver.py:207-209`
```python
position_weight = float(config.get("position_weight", 1.0))
orientation_weight = float(config.get("orientation_weight", 1.0))
W = np.diag(np.array([position_weight]*3 + [orientation_weight]*3, dtype=np.float64))
```

**Evidence:** `srpdik/dls/solver.py:207-209`, `configs/dls_locked.json:32-34`

---

## Adaptive Damping

$$\lambda(\sigma_{\min}) = \begin{cases} \lambda_{\min} & \text{if } \sigma_{\min} \geq \tau \\ \lambda_{\max} - (\lambda_{\max} - \lambda_{\min})\left(\frac{\sigma_{\min}}{\tau}\right)^2 & \text{if } \sigma_{\min} < \tau \end{cases}$$

| Parameter | Symbol | Value |
|---|---|---|
| Singularity threshold | $\tau$ | 0.03 |
| Minimum damping | $\lambda_{\min}$ | 0.0001 |
| Maximum damping | $\lambda_{\max}$ | 0.2 |

Result clipped to $[\lambda_{\min}, \lambda_{\max}]$.

$\sigma_{\min}$ = smallest singular value of $J$ from `np.linalg.svd(J, compute_uv=False)[-1]`.

**Evidence:** `srpdik/kinematics/adaptive_damping.py:19-41`, `configs/dls_locked.json:16,25-28,35`

---

## Pose Error Definitions

### Position Error
$$e_p = p_{\text{target}} - p_{\text{current}} \in \mathbb{R}^3 \quad \text{(meters, world frame)}$$

Code: `return target_position - current_position`  
**Evidence:** `srpdik/kinematics/pose_error.py:22-28`

### Orientation Error
$$e_o = \operatorname{Log}\!\left(R_{\text{target}}\, R_{\text{current}}^{\mathsf{T}}\right)^{\vee} \in \mathbb{R}^3 \quad \text{(radians, world frame)}$$

Code: `return so3_log(R_target @ R_current.T)`  
**Note:** World-frame convention. **NOT** body-frame $\operatorname{Log}(R_{\text{current}}^\top R_{\text{target}})^{\vee}$.

**Evidence:** `srpdik/kinematics/pose_error.py:36-42`

### Full 6-Vector Pose Error
$$e = [e_p;\, e_o] \in \mathbb{R}^6 \quad \text{ordering: } [p_x, p_y, p_z, \omega_x, \omega_y, \omega_z]$$

**Evidence:** `srpdik/kinematics/pose_error.py:50-59`

---

## Convergence Test

Success when (checked **before first iteration** and after **every iteration**):
$$\|e_p\|_2 \leq 0.0001 \text{ m} \quad \text{AND} \quad \|\tilde{e}_o\|_2 \cdot \frac{180}{\pi} \leq 0.1°$$

Both conditions required (`require_both: true` in `configs/standard.json:9`).

**Evidence:** `srpdik/dls/solver.py:366,425`, `configs/standard.json:4-9`

---

## Solver Parameters (All Locked)

| Parameter | Value | Source |
|---|---|---|
| `max_iterations` | **300** | `configs/dls_locked.json:28` |
| `max_joint_step_rad` | **0.1 rad** (elementwise clip on Δq) | `configs/dls_locked.json:29` |
| `step_scale` | 1.0 (no-op) | `configs/dls_locked.json:36` |
| `position_success_threshold_m` | **0.0001 m (0.1 mm)** | `configs/dls_locked.json:33` |
| `orientation_success_threshold_deg` | **0.1°** | `configs/dls_locked.json:31` |
| `clip_to_operational_limits` | True | `configs/dls_locked.json:22` |
| `joint_limit_avoidance` | **False** | `configs/dls_locked.json:24` |
| `null_space_gain` | **0.0** | `configs/dls_locked.json:30` |
| `damping_mode` | `"adaptive"` | `configs/dls_locked.json:23` |
| `stagnation_window` | **5** | `configs/dls_locked.json:19` |
| `min_relative_improvement` | 0.001 | `configs/dls_locked.json:20` |
| `singularity_sigma_threshold` | **0.03** | `configs/dls_locked.json:35` |

---

## Joint Step Processing

After solving for Δq:

1. Scale: `delta_q = delta_q * step_scale` (= 1.0, no-op)  `solver.py:240-241`
2. **Elementwise clip:** `delta_q = np.clip(delta_q, -0.1, 0.1)` (rad per joint)  `solver.py:243-245`
3. `q_candidate = q + delta_q`  `solver.py:247`
4. If `q_candidate` non-finite → `failure_reason = non_finite_input`  `solver.py:249-263`
5. Check limit violation. If violated AND `clip_to_operational_limits=True`:  
   `q = np.clip(q_candidate, lower, upper)`  `solver.py:280`
6. Run `mj_forward(q)`, compute new errors  `solver.py:411-418`

---

## Null-Space Term (INACTIVE)

The code has a null-space joint-centering term at `solver.py:232-238`:
```python
if config.get("joint_limit_avoidance", False):
    null_space_gain = float(config.get("null_space_gain", 0.0))
    if null_space_gain != 0.0:
        J_pinv = np.linalg.pinv(J)
        null_projector = np.eye(nq) - J_pinv @ J
        z = joint_centering_gradient(q, lower, upper)
        delta_q = delta_q + null_space_gain * (null_projector @ z)
```

Under the locked config: `joint_limit_avoidance = False`, `null_space_gain = 0.0` → **this branch is NEVER executed**.

---

## Failure Reasons (Complete Locked Set)

| Reason | Type | Propagated? |
|---|---|---|
| `non_finite_jacobian` | Fatal (q unchanged) | NO — trial halts |
| `non_finite_input` | Fatal (q unchanged) | NO — trial halts |
| `linear_solve_failure` | Fatal (q unchanged) | NO — trial halts |
| `joint_limit_failure` | Ordinary | YES — last q propagated |
| `stagnation` | Ordinary | YES — last q propagated |
| `max_iterations` | Ordinary | YES — last q propagated |
| `invalid_target` | Fatal (q=q_init) | NO — trial halts |

**Evidence:** `srpdik/dls/solver.py:47-72`

Note: Under `clip_to_operational_limits=True`, `joint_limit_failure` cannot occur (violations are clipped, not rejected). So in practice, only `stagnation` and `max_iterations` are the ordinary failure modes.

---

## Stagnation Detection

After each accepted step, the combined weighted-error norm history is compared:

$$\text{improvement} = \text{history}[-6] - \text{history}[-1]$$

Stop with `failure_reason = stagnation` if:
$$\text{improvement} < 10^{-3} \cdot \max(\text{history}[-6],\, 10^{-9})$$

This is a **relative** improvement test over a 5-step window.

**Evidence:** `srpdik/dls/solver.py:429-435`, module constants `:43-44`
