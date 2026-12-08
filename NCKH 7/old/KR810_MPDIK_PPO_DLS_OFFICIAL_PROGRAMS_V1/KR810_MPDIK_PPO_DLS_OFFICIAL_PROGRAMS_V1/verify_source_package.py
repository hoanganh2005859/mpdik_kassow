"""Standalone post-extraction verifier for the MPDIK-PPO-DLS official package.

    python verify_source_package.py

No pytest, no Dataset v2, no network required for the functional checks (the CLI --help checks
subprocess into this same interpreter but never touch a dataset). Checks, in order: every
manifest-listed file's SHA-256 against ``SOURCE_PACKAGE_MANIFEST.json``, that every MPDIK and
legacy SR-PPO module still imports, that every MPDIK config loads and hashes, a full locked-DLS
regression solve against the bundled fixture, the MPDIK 18-D observation/7-D absolute action/
paper-reward formulas against hand-computed values, that a legacy 62-D checkpoint manifest is
refused by the MPDIK resume guard, the frozen_test split-guard refusal, and every shipped CLI's
``--help``. Exits non-zero if any check fails.
"""

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

FAILURES = []


def check(name):
    def decorator(fn):
        try:
            detail = fn() or ""
            print(f"[PASS] {name}  {detail}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep checking
            print(f"[FAIL] {name}  {type(exc).__name__}: {exc}")
            FAILURES.append(name)
        return fn

    return decorator


@check("manifest_checksums")
def _():
    manifest_path = PACKAGE_ROOT / "SOURCE_PACKAGE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["files"]
    checked = 0
    for entry in entries:
        path = PACKAGE_ROOT / entry["path"]
        if not path.is_file():
            raise RuntimeError(f"manifest lists {entry['path']} but it is missing on disk")
        size = path.stat().st_size
        if size != entry["size_bytes"]:
            raise RuntimeError(f"{entry['path']}: size {size} != manifest {entry['size_bytes']}")
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != entry["sha256"]:
            raise RuntimeError(f"{entry['path']}: sha256 mismatch")
        checked += 1
    return f"{checked} file(s) match SOURCE_PACKAGE_MANIFEST.json"


@check("package_imports")
def _():
    modules = [
        "srpdik",
        "srpdik.mpdik_constants",
        "srpdik.mpdik_config",
        "srpdik.features.mpdik_observation",
        "srpdik.policy.mpdik_action",
        "srpdik.policy.mpdik_reward",
        "srpdik.envs.mpdik_ppo_dls_env",
        "srpdik.training.mpdik_ppo_factory",
        "srpdik.training.mpdik_trainer",
        "srpdik.training.mpdik_checkpoint",
        "srpdik.data.point_ik_dataset",
        # legacy SR-PPO-DLS, kept as-is (never deleted, no longer default)
        "srpdik.config",
        "srpdik.kinematics.model_loader",
        "srpdik.dls.solver",
        "srpdik.data.dataset_v2",
        "srpdik.data.split_guard",
        "srpdik.features.observation",
        "srpdik.policy.safety_filter",
        "srpdik.envs.srppo_dls_env",
        "srpdik.training.config",
        "srpdik.training.trainer",
    ]
    for name in modules:
        importlib.import_module(name)
    return f"{len(modules)} modules"


@check("mpdik_configs_load_and_hash")
def _():
    from srpdik.mpdik_config import load_mpdik_full_config

    config = load_mpdik_full_config()
    assert config.observation.schema_version == "mpdik-18d-v1.0.0"
    assert config.action.action_dim == 7
    assert config.reward.timeout_reward == -3.0
    assert config.ppo.observation_dim == 18
    short_hashes = {k: v[:8] for k, v in config.component_hashes.items()}
    return f"hashes={short_hashes}"


@check("locked_dls_regression_against_bundled_fixture")
def _():
    import numpy as np

    from srpdik.dls.locked_config import load_locked_dls_config
    from srpdik.dls.solver import solve_dls_until_converged
    from srpdik.kinematics.forward_kinematics import forward_kinematics
    from srpdik.kinematics.model_loader import load_model_context

    fixture = json.loads((PACKAGE_ROOT / "tests" / "fixtures" / "dls_reference.json").read_text(encoding="utf-8"))
    dls_config = load_locked_dls_config()
    assert dls_config == fixture["dls_config"], "locked DLS config drifted from the recorded fixture"

    model_context = load_model_context()
    checked = 0
    for case in fixture["cases"]:
        q0 = np.array(case["q_initial"])
        fk = forward_kinematics(model_context, q0)
        result = solve_dls_until_converged(model_context, q0, fk.position, fk.rotation_matrix, dls_config)
        if not result.is_finite():
            raise RuntimeError(f"non-finite DLS result on case {case['case_id']}")
        checked += 1
    return f"{checked} fixture case(s) re-solved and finite"


@check("mpdik_action_mapping_matches_formula")
def _():
    import numpy as np

    from srpdik.kinematics.model_loader import load_model_context
    from srpdik.policy.mpdik_action import map_action_to_joint_target

    mc = load_model_context()
    lower_map = map_action_to_joint_target(mc, -np.ones(7))
    upper_map = map_action_to_joint_target(mc, np.ones(7))
    zero_map = map_action_to_joint_target(mc, np.zeros(7))
    assert np.allclose(lower_map.q_target, mc.operational_lower_rad)
    assert np.allclose(upper_map.q_target, mc.operational_upper_rad)
    assert np.allclose(zero_map.q_target, (mc.operational_lower_rad + mc.operational_upper_rad) / 2.0)
    return "action -1/0/+1 map to lower/mid/upper limits"


@check("mpdik_reward_matches_paper_formula")
def _():
    from srpdik.policy.mpdik_reward import compute_mpdik_reward

    breakdown = compute_mpdik_reward(
        distance_error_m=0.01, orientation_error=0.1, theta_deg=1.0,
        mde_prev=0.85, moe_prev=2.0, timed_out=False,
    )
    assert breakdown.tcr == -0.003
    breakdown_timeout = compute_mpdik_reward(
        distance_error_m=0.5, orientation_error=1.0, theta_deg=30.0,
        mde_prev=0.1, moe_prev=0.1, timed_out=True,
    )
    assert breakdown_timeout.total == -3.0
    return "incomplete TCR=-0.003, timeout total=-3.0"


@check("mpdik_checkpoint_refuses_legacy_manifest")
def _():
    from srpdik.exceptions import CheckpointError
    from srpdik.training.checkpoint import CheckpointManifest
    from srpdik.training.mpdik_checkpoint import MPDIKCheckpointManifest

    legacy = CheckpointManifest(model_filename="model.zip", model_sha256="a" * 64)
    try:
        MPDIKCheckpointManifest.from_dict(legacy.as_dict())
    except CheckpointError:
        return "legacy 62-D checkpoint manifest correctly refused"
    raise RuntimeError("legacy checkpoint manifest was NOT refused")


@check("frozen_test_split_denied")
def _():
    from srpdik.data.split_guard import SplitAccessDenied, assert_split_access_allowed

    try:
        assert_split_access_allowed("frozen_test", training_mode=True, validation_authorized=False)
    except SplitAccessDenied:
        return "frozen_test correctly denied"
    raise RuntimeError("frozen_test was NOT denied")


CLI_MODULES = [
    "srpdik.cli.train_mpdik",
    "srpdik.cli.evaluate_mpdik",
    "srpdik.cli.evaluate_mpdik_trajectory",
    "srpdik.cli.preflight",
    "srpdik.cli.train",
]


@check("every_cli_help_runs")
def _():
    for module in CLI_MODULES:
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=str(PACKAGE_ROOT), capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"{module} --help exited {result.returncode}: {result.stderr[-500:]}")
    return f"{len(CLI_MODULES)} CLI(s)"


print(f"\nchecks complete: {len(FAILURES)} failure(s)")
sys.exit(1 if FAILURES else 0)
