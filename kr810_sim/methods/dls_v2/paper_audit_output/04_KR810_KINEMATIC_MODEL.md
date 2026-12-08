# 04 — KR810 Kinematic Model

## Robot Identity

- **Name:** Kassow KR810 (MuJoCo model name: `kr2_robot_a810`)
- **Source file:** `assets/kr810.xml`
- **DOF:** 7 revolute (hinge) joints
- **Loaded by:** `mujoco.MjModel.from_xml_path("assets/kr810.xml")` (`model_loader.py:125`)

**Runtime verification** (captured from §19 of evidence doc):
```
nq = 7  nv = 7  model.nu (actuators) = 0
Jacobian shape: (6, 7)
ee position at q=0: [0.0, 0.10935, 1.2081] m
```

---

## Joint Parameters

### Joint Limits Table

| Joint | MuJoCo name | Type | Lower (rad) | Upper (rad) | Lower (deg) | Upper (deg) | Solver note |
|---|---|---|---|---|---|---|---|
| 1 | joint_1 | hinge | −6.2832 | +6.2832 | −360° | +360° | Continuous-joint convention |
| 2 | joint_2 | hinge | −1.2217 | +3.1416 | −70° | +180° | Asymmetric range |
| 3 | joint_3 | hinge | −6.2832 | +6.2832 | −360° | +360° | Continuous-joint convention |
| 4 | joint_4 | hinge | −1.2217 | +3.1416 | −70° | +180° | Asymmetric range |
| 5 | joint_5 | hinge | −6.2832 | +6.2832 | −360° | +360° | Continuous-joint convention |
| 6 | joint_6 | hinge | −6.2832 | +6.2832 | −360° | +360° | Continuous-joint convention |
| 7 | joint_7 | hinge | −6.2832 | +6.2832 | −360° | +360° | Continuous-joint convention |

**Evidence:** `configs/robot.json:16-33` (operational_lower_rad / operational_upper_rad),  
`assets/kr810.xml:19,23,28,32,37,41,45` (range attributes, match exactly)

**IMPORTANT:** The ±2π (±360°) range for joints 1,3,5,6,7 is a **continuous-joint solver convention**, not a confirmed manufacturer hard-stop specification. Source: `joint_limit_utils.py:1-11`.

### Operational Limits Used by Solver

The DLS solver reads limits from `configs/robot.json` via `model_loader.py:143-144`:
```python
operational_lower = np.asarray(config["operational_lower_rad"], dtype=np.float64)
operational_upper = np.asarray(config["operational_upper_rad"], dtype=np.float64)
```

These are cross-validated against the compiled model at load time (`model_loader.py:127-135`).

---

## End-Effector Site

- **Name:** `ee_site` (`assets/kr810.xml:47`, `configs/robot.json:12`, `configs/dls_locked.json:12`)
- **Position:** `pos="0 0 0"` (zero offset on body `end_effector`)
- **Orientation:** `quat="1 0 0 0"` (identity, no rotation from parent body)
- **FK reading:** `data.site_xpos[ee_site_id]` and `data.site_xmat[ee_site_id]` after `mj_forward`
- **No TCP offset:** `forward_kinematics.py:1-6` explicitly states "never with an added TCP offset"

---

## Forward Kinematics

**Source:** Directly from MuJoCo compiled model. NOT from a Denavit-Hartenberg table.

```python
model_context.set_qpos(working_data, q_arr)
model_context.forward(working_data)
position = working_data.site_xpos[site_id]       # (3,), meters, world frame
rotation_matrix = working_data.site_xmat[site_id].reshape(3,3)   # (3,3), world frame
```

**Evidence:** `srpdik/kinematics/forward_kinematics.py:43-51`

No DH table exists anywhere in `kr810_dls_v2`. Any DH-based description is **NOT supported by this codebase**.

---

## Geometric Jacobian

**Source:** `mujoco.mj_jacSite` restricted to DOF addresses of joint_1..joint_7

```python
mujoco.mj_jacSite(model_context.model, working_data, jacp, jacr, model_context.ee_site_id)
dof_idx = list(model_context.dof_addresses)  # resolved at load time
jacobian = np.vstack([jacp[:, dof_idx], jacr[:, dof_idx]])  # shape (6, 7)
```

- **Shape:** (6, 7) — 6 task dims × 7 joints
- **Frame:** World (space) frame
- **Row order:** `[v_x, v_y, v_z, ω_x, ω_y, ω_z]` (linear above angular)
- **Column order:** joint_1 through joint_7 (resolved DOF addresses)

**Evidence:** `srpdik/kinematics/jacobian.py:39-44`

---

## nq and nv

Both are **7**, verified at runtime (`model.nq == model.nv == 7`).

The model has **no actuators** (`model.nu = 0`). No `<actuator>` block exists in `assets/kr810.xml`. The solver writes `qpos` directly and calls only `mj_forward` for kinematics — no `mj_step`, no dynamics integration.

**Evidence:** `assets/kr810.xml` (no `<actuator>` element), `model_loader.py:66-74`

---

## Kinematic Chain Structure (from kr810.xml)

```
worldbody
  └─ geom (base mesh, a810_Base)
  └─ body "link1"  pos="0 0 0.035"
      └─ joint_1  axis="0 0 1"  (z-axis, ±2π)
      └─ body "linkJ2"  pos="0.05 0 0.2737"
          └─ joint_2  axis="0 1 0"  (y-axis, −70°..+180°)
          └─ body "link3"  pos="-0.05 -0.0857 0.274"
              └─ joint_3  axis="0 0 1"  (z-axis, ±2π)
              └─ body "linkJ4"  pos="0.04 0 0.1429"
                  └─ joint_4  axis="0 1 0"  (y-axis, −70°..+180°)
                  └─ body "link5"  pos="-0.04 0.08405 0.271"
                      └─ joint_5  axis="0 0 1"  (z-axis, ±2π)
                      └─ body "linkJ6"  pos="0 0 0.1035"
                          └─ joint_6  axis="0 1 0"  (y-axis, ±2π)  [Note: ±2π, not ±180°]
                          └─ body "end_effector"  pos="0 0.111 0.108"
                              └─ joint_7  axis="0 0 1"  (z-axis, ±2π)
                              └─ site "ee_site"  pos="0 0 0"
```

**Evidence:** `assets/kr810.xml:17-55`
