"""The preflight CLI must pass on a healthy install and exit non-zero when it cannot."""

import json

import pytest

from srpdik.cli.preflight import EXIT_FAILED, EXIT_OK, main, run_preflight


def test_preflight_passes_on_a_valid_dataset_root(dataset_root, tmp_path):
    report = run_preflight(dataset_root, config_name="smoke_env.json", output_dir=tmp_path)
    failures = {check.name: check.error for check in report.failed}
    assert report.ok, f"preflight failures: {failures}"


def test_preflight_covers_every_required_check(dataset_root, tmp_path):
    report = run_preflight(dataset_root, config_name="smoke_env.json", output_dir=tmp_path)
    names = {check.name for check in report.checks}
    required = {
        "dependencies",
        "package_imports",
        "independence_from_reference_repo",
        "config_load_and_validate",
        "kr810_model_load",
        "forward_kinematics",
        "jacobian_6x7",
        "locked_dls_solve",
        "dataset_manifest",
        "dataset_development_files",
        "frozen_split_denied",
        "environment_reset",
        "environment_step",
        "zero_action_identity",
        "output_writable",
    }
    assert required <= names, f"missing checks: {sorted(required - names)}"


def test_preflight_cli_exit_code_is_zero_on_success(dataset_root, tmp_path, capsys):
    report_path = tmp_path / "preflight.json"
    exit_code = main(
        [
            "--dataset-root", str(dataset_root),
            "--config", "smoke_env.json",
            "--output-dir", str(tmp_path),
            "--json", str(report_path),
        ]
    )
    assert exit_code == EXIT_OK
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert capsys.readouterr().out.count("[PASS]") == len(payload["checks"])


def test_preflight_cli_fails_on_an_invalid_dataset_root(tmp_path, capsys):
    exit_code = main(["--dataset-root", str(tmp_path / "does_not_exist")])
    assert exit_code == EXIT_FAILED
    assert "[FAIL]" in capsys.readouterr().out


def test_preflight_cli_requires_an_explicit_dataset_root():
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code != 0


def test_baseline_cache_cli_builds_a_deterministic_cache(dataset_root, tmp_path):
    from srpdik.cli.build_baseline_cache import build_cache

    output = tmp_path / "baseline.json"
    summary = build_cache(dataset_root, output, max_trials=1, max_waypoints=3)
    assert summary["rows"] == 3
    assert output.is_file()

    rebuilt = tmp_path / "baseline_again.json"
    summary_again = build_cache(dataset_root, rebuilt, max_trials=1, max_waypoints=3)
    assert summary_again["standard_success_rate"] == summary["standard_success_rate"]
    assert json.loads(output.read_text(encoding="utf-8")) == json.loads(
        rebuilt.read_text(encoding="utf-8")
    )
