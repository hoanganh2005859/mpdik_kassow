"""Preflight check: verify this installation can actually run an SR-PPO-DLS episode.

    python -m srpdik.cli.preflight --dataset-root PATH

Runs every layer end to end -- imports, dependencies, dataset manifest, required development
files, asset load, model shape, FK, Jacobian, a full locked DLS solve, an environment reset, one
environment step, and output writability -- and reports each as PASS/FAIL. Exits non-zero if any
check fails, so it is usable as a CI gate.

The dataset root is required and never guessed; ``--discover`` is available for local
convenience but still prints the resolved path it used.
"""

import argparse
import importlib
import json
import platform
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

EXIT_OK = 0
EXIT_FAILED = 1


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    error: Optional[str] = None


@dataclass
class PreflightReport:
    checks: List[CheckResult] = field(default_factory=list)

    @property
    def failed(self) -> List[CheckResult]:
        return [check for check in self.checks if not check.passed]

    @property
    def ok(self) -> bool:
        return not self.failed

    def add(self, name: str, fn: Callable[[], str]) -> bool:
        """Run one check. An exception is a failure, not a crash of the whole preflight."""
        try:
            detail = fn() or ""
            self.checks.append(CheckResult(name=name, passed=True, detail=detail))
            return True
        except Exception as exc:  # noqa: BLE001 - preflight reports every failure kind
            self.checks.append(
                CheckResult(name=name, passed=False, error=f"{type(exc).__name__}: {exc}")
            )
            return False

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "python": platform.python_version(),
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail, "error": c.error}
                for c in self.checks
            ],
        }


def run_preflight(
    dataset_root: Path,
    config_name: str = "smoke_env.json",
    output_dir: Optional[Path] = None,
) -> PreflightReport:
    """Run every preflight check against ``dataset_root``. Never raises; failures are recorded."""
    report = PreflightReport()
    state: dict = {}

    # ---- 1. imports & dependencies -------------------------------------------------
    def check_dependencies() -> str:
        versions = []
        for module_name in ("numpy", "mujoco", "gymnasium"):
            module = importlib.import_module(module_name)
            versions.append(f"{module_name}=={getattr(module, '__version__', '?')}")
        return ", ".join(versions)

    report.add("dependencies", check_dependencies)

    def check_imports() -> str:
        modules = [
            "srpdik",
            "srpdik.config",
            "srpdik.kinematics.model_loader",
            "srpdik.dls.solver",
            "srpdik.dls.probe",
            "srpdik.data.dataset_v2",
            "srpdik.features.observation",
            "srpdik.policy.action_projection",
            "srpdik.policy.safety_filter",
            "srpdik.policy.reward",
            "srpdik.baseline.cache",
            "srpdik.envs.srppo_dls_env",
        ]
        for name in modules:
            importlib.import_module(name)
        return f"{len(modules)} modules imported"

    report.add("package_imports", check_imports)

    def check_independence() -> str:
        """The project must not depend on the reference repo at runtime."""
        leaked = sorted(
            name for name in sys.modules if name == "mpdik_kassow" or name.startswith("mpdik_kassow.")
        )
        if leaked:
            raise RuntimeError(f"runtime import from the reference repo detected: {leaked}")
        return "no mpdik_kassow modules imported"

    report.add("independence_from_reference_repo", check_independence)

    # ---- 2. config -------------------------------------------------------------------
    def check_config() -> str:
        from srpdik.config import load_env_config

        config = load_env_config(config_name)
        state["config"] = config
        hashes = {k: v[:8] for k, v in config.component_hashes.items()}
        return f"{config_name}: horizon={config.horizon} hashes={hashes}"

    config_ok = report.add("config_load_and_validate", check_config)

    # ---- 3. asset / model ------------------------------------------------------------
    def check_model() -> str:
        from srpdik.kinematics.model_loader import load_model_context

        mc = load_model_context()
        state["model_context"] = mc
        if mc.nq != 7 or mc.nv != 7:
            raise RuntimeError(f"expected nq=nv=7, got nq={mc.nq} nv={mc.nv}")
        return f"{mc.model_path.name}: nq={mc.nq} nv={mc.nv} site={mc.ee_site_name!r}"

    model_ok = report.add("kr810_model_load", check_model)

    def check_fk() -> str:
        from srpdik.kinematics.forward_kinematics import forward_kinematics

        mc = state["model_context"]
        fk = forward_kinematics(mc, np.zeros(mc.nq))
        if not (np.all(np.isfinite(fk.position)) and np.all(np.isfinite(fk.rotation_matrix))):
            raise RuntimeError("FK produced non-finite values")
        return f"position={np.array2string(fk.position, precision=4)}"

    def check_jacobian() -> str:
        from srpdik.kinematics.jacobian import geometric_jacobian_world

        mc = state["model_context"]
        J = geometric_jacobian_world(mc, np.zeros(mc.nq))
        if J.shape != (6, 7):
            raise RuntimeError(f"expected Jacobian shape (6, 7), got {J.shape}")
        if not np.all(np.isfinite(J)):
            raise RuntimeError("Jacobian contains non-finite values")
        return f"shape={J.shape}, ||J||_F={np.linalg.norm(J, ord='fro'):.4f}"

    if model_ok:
        report.add("forward_kinematics", check_fk)
        report.add("jacobian_6x7", check_jacobian)

    def check_dls_solve() -> str:
        from srpdik.dls.solver import solve_dls_until_converged
        from srpdik.kinematics.forward_kinematics import forward_kinematics

        mc = state["model_context"]
        config = state["config"]
        q0 = np.array([0.20, -0.40, 0.50, 0.30, -0.20, 0.10, 0.00])
        fk_target = forward_kinematics(mc, q0 + np.array([0.15, 0.10, -0.20, 0.12, 0.08, -0.05, 0.03]))
        result = solve_dls_until_converged(
            mc, q0, fk_target.position, fk_target.rotation_matrix, config.dls
        )
        if not result.is_finite():
            raise RuntimeError("locked DLS returned a non-finite solution")
        if not result.success:
            raise RuntimeError(f"locked DLS failed on a reachable smoke target: {result.failure_reason}")
        return (
            f"success in {result.iterations} iterations, "
            f"position_error={result.position_error_m:.2e} m"
        )

    if model_ok and config_ok:
        report.add("locked_dls_solve", check_dls_solve)

    # ---- 4. dataset -------------------------------------------------------------------
    def check_dataset_manifest() -> str:
        from srpdik.data.discovery import validate_dataset_root

        candidate = validate_dataset_root(dataset_root, strict=True)
        return (
            f"version={candidate.version}, "
            f"protected_content_included={candidate.protected_content_included}"
        )

    manifest_ok = report.add("dataset_manifest", check_dataset_manifest)

    def check_dataset_files() -> str:
        from srpdik.data.dataset_v2 import DatasetV2

        dataset = DatasetV2(dataset_root, split="development", training_mode=True)
        summary = dataset.summary()
        state["dataset"] = dataset
        if summary["num_trials"] == 0 or summary["num_trajectories"] == 0:
            raise RuntimeError(f"development split is empty: {summary}")
        # Touch one trajectory so a missing/corrupt file surfaces here, not mid-episode.
        first_trial = dataset.trials()[0]
        targets = dataset.targets_for_trial(first_trial.trial_id)
        return (
            f"{summary['num_trials']} trials, {summary['num_trajectories']} trajectories, "
            f"{targets.num_waypoints} waypoints/trajectory, "
            f"fingerprint={summary['manifest_fingerprint'][:8]}"
        )

    files_ok = manifest_ok and report.add("dataset_development_files", check_dataset_files)

    def check_frozen_denied() -> str:
        from srpdik.data.dataset_v2 import DatasetV2
        from srpdik.exceptions import SplitAccessDenied

        try:
            DatasetV2(dataset_root, split="frozen_test", training_mode=True)
        except SplitAccessDenied:
            return "frozen_test access correctly denied"
        raise RuntimeError("frozen_test was NOT denied by the split guard")

    report.add("frozen_split_denied", check_frozen_denied)

    # ---- 5. environment ---------------------------------------------------------------
    def check_env_reset() -> str:
        from srpdik.constants import OBSERVATION_DIM
        from srpdik.envs.srppo_dls_env import SRPPODLSEnv

        env = SRPPODLSEnv(dataset_root, config=state["config"])
        observation, info = env.reset(seed=0)
        if observation.shape != (OBSERVATION_DIM,):
            raise RuntimeError(f"observation shape {observation.shape} != ({OBSERVATION_DIM},)")
        if observation.dtype != np.float32:
            raise RuntimeError(f"observation dtype {observation.dtype} != float32")
        if not np.all(np.isfinite(observation)):
            raise RuntimeError("reset observation contains non-finite values")
        state["env"] = env
        return f"trial={info['episode']['trial_id']}, mode={info['mode']}"

    env_ok = files_ok and config_ok and report.add("environment_reset", check_env_reset)

    def check_env_step() -> str:
        env = state["env"]
        observation, reward, terminated, truncated, info = env.step(np.zeros(7, dtype=np.float32))
        if not np.all(np.isfinite(observation)):
            raise RuntimeError("step observation contains non-finite values")
        if not np.isfinite(reward):
            raise RuntimeError("step reward is non-finite")
        if truncated:
            raise RuntimeError(f"unexpected truncation on a smoke step: {info}")
        return (
            f"reward={reward:.4f}, safety={info['safety']['reason']}, "
            f"hybrid_iterations={info['hybrid']['iterations']}"
        )

    if env_ok:
        report.add("environment_step", check_env_step)

        def check_zero_action_identity() -> str:
            """A zero action must reproduce pure warm-start DLS exactly."""
            env = state["env"]
            env.reset(seed=1)
            _, _, _, _, info = env.step(np.zeros(7, dtype=np.float32))
            if info["safety"]["seed_displacement"] != 0.0:
                raise RuntimeError(
                    f"zero action displaced the seed by {info['safety']['seed_displacement']}"
                )
            hybrid, baseline = info["hybrid"], info["baseline"]
            if hybrid["iterations"] != baseline["iterations"]:
                raise RuntimeError(
                    f"zero-action hybrid took {hybrid['iterations']} iterations vs baseline "
                    f"{baseline['iterations']}"
                )
            return f"identical to baseline ({hybrid['iterations']} iterations)"

        report.add("zero_action_identity", check_zero_action_identity)

    # ---- 6. output writability ---------------------------------------------------------
    def check_writable() -> str:
        target = Path(output_dir) if output_dir else Path(tempfile.gettempdir()) / "srpdik_preflight"
        target.mkdir(parents=True, exist_ok=True)
        probe_file = target / ".srpdik_write_probe"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink()
        return f"writable: {target}"

    report.add("output_writable", check_writable)

    return report


def _print_report(report: PreflightReport) -> None:
    width = max(len(check.name) for check in report.checks) + 2
    for check in report.checks:
        status = "PASS" if check.passed else "FAIL"
        line = f"[{status}] {check.name.ljust(width)}"
        if check.passed:
            print(f"{line}{check.detail}")
        else:
            print(f"{line}{check.error}")
    total = len(report.checks)
    failed = len(report.failed)
    print(f"\n{total - failed}/{total} checks passed")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.preflight",
        description="Verify that this srpdik installation can run an SR-PPO-DLS episode.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Path to a Dataset v2 root (required unless --discover is passed).",
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Auto-discover a Dataset v2 root among the project's sibling directories.",
    )
    parser.add_argument("--config", default="smoke_env.json", help="Environment config to load.")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Directory to test for writability."
    )
    parser.add_argument("--json", type=Path, default=None, help="Also write the report as JSON.")
    args = parser.parse_args(argv)

    dataset_root = args.dataset_root
    if dataset_root is None:
        if not args.discover:
            parser.error("--dataset-root is required (or pass --discover)")
        from srpdik.data.discovery import discover_dataset_root

        try:
            dataset_root = discover_dataset_root()
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] dataset_discovery  {type(exc).__name__}: {exc}")
            return EXIT_FAILED
        print(f"discovered dataset root: {dataset_root}")

    print(f"dataset root: {dataset_root}")
    print(f"config:       {args.config}\n")

    report = run_preflight(Path(dataset_root), config_name=args.config, output_dir=args.output_dir)
    _print_report(report)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"report written to {args.json}")

    return EXIT_OK if report.ok else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
