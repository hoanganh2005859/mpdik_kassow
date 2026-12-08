"""``EVALUATION_REPORT.md`` -- the human-readable summary of one run.

Written to be readable *without* the CSVs at hand: the verdict, the numbers behind it, and the
caveats that qualify it all appear in the text. Deliberate choices:

- The verdict and its rationale come first, before any table, because that is what a reader is
  looking for.
- Artifact identity (including any ``N_ENVS`` mismatch and the checkpoint/normalizer pairing) is
  reported before the results, because a result is only meaningful once you know what was scored.
- A regression is written up as plainly as a gain. Nothing in this module treats "no improvement"
  as an error state to be softened.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from srpdik.evaluation.config import EvaluationProtocolConfig
from srpdik.evaluation.gates import (
    VERDICT_MODEL_INVALID,
    VERDICT_PIPELINE_VALID_NO_GAIN,
    VERDICT_REGRESSION,
)
from srpdik.evaluation.success import PARTITION_WARM_START


def _number(value, digits: int = 4, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}{suffix}"


def _signed(value, digits: int = 4, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:+.{digits}f}{suffix}"


def _pct(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number * 100.0:.{digits}f}%"


def _tick(passed: Optional[bool]) -> str:
    if passed is None:
        return "n/a (gate disabled)"
    return "PASS" if passed else "**FAIL**"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def build_report(
    *,
    run_id: str,
    config: EvaluationProtocolConfig,
    artifact_manifest: dict,
    checkpoint_manifests: Sequence[dict],
    evaluation_config: dict,
    environment: dict,
    performance: dict,
    method_summaries: Sequence[dict],
    comparisons: Sequence[dict],
    depth_summaries: Sequence[dict],
    grouped_summaries: Sequence[dict],
    bootstrap: dict,
    gate_payload: dict,
    identity_report: dict,
    output_summary: dict,
) -> str:
    """Render the full Markdown report."""
    lines: List[str] = []
    overall = gate_payload.get("overall_verdict", "UNKNOWN")

    lines += [
        f"# SR-PPO-DLS Dataset-v2 evaluation report",
        "",
        f"**Run id:** `{run_id}`",
        f"**Protocol config:** `{config.source_path}` (hash `{config.config_hash[:16]}`)",
        f"**Candidate:** `{config.candidate_method}` versus **reference:** "
        f"`{config.reference_method}`",
        f"**Headline partition:** `{config.headline_partition}` "
        f"(waypoints {config.warm_start_waypoints[0]}..{config.warm_start_waypoints[1]}; "
        f"waypoint 0 is reported separately as the initialization problem)",
        f"**Success tier:** position <= {config.position_tolerance_m * 1000.0:.1f} mm AND "
        f"orientation <= {config.orientation_tolerance_deg:.1f} deg, recomputed from the recorded "
        f"pose errors",
        "",
        "---",
        "",
        "## VERDICT",
        "",
        f"### `{overall}`",
        "",
    ]

    for entry in gate_payload.get("per_unit", []):
        lines += [
            f"- **{entry.get('protocol')} / seed {entry.get('seed')}**: "
            f"`{entry.get('verdict')}` -- {entry.get('rationale')}",
        ]
    lines.append("")

    if overall == VERDICT_MODEL_INVALID:
        lines += [
            "> The zero-action identity or the safety invariant failed. The numbers below describe "
            "a broken evaluation path, not a policy, and must not be quoted as a result.",
            "",
        ]
    elif overall == VERDICT_PIPELINE_VALID_NO_GAIN:
        lines += [
            "> The evaluation pipeline ran and measured correctly and the candidate is not "
            "distinguishable from pure warm-start DLS. This is a valid outcome for an "
            "under-trained artifact, not a pipeline failure.",
            "",
        ]
    elif overall == VERDICT_REGRESSION:
        lines += [
            "> The candidate is significantly **worse** than pure warm-start DLS on this protocol. "
            "Reported as measured.",
            "",
        ]

    # ---- artifact identity ------------------------------------------------------------
    lines += ["---", "", "## ARTIFACT IDENTITY", ""]
    integrity = artifact_manifest.get("integrity", {})
    lines += [
        f"- **Source:** `{artifact_manifest.get('source')}`",
        f"- **SHA256:** `{integrity.get('sha256') or 'n/a (directory input)'}`",
        f"- **ZIP integrity:** testzip_ok=`{integrity.get('testzip_ok')}`, "
        f"unsafe_paths=`{len(integrity.get('unsafe_paths') or [])}`, "
        f"duplicate_names=`{len(integrity.get('duplicate_names') or {})}`, "
        f"members=`{integrity.get('member_count')}`",
        f"- **Seeds discovered:** `{artifact_manifest.get('seed_ids')}` "
        f"(multi-seed: `{artifact_manifest.get('is_multi_seed')}`)",
        "",
    ]

    for seed_key, seed_entry in sorted((artifact_manifest.get("seeds") or {}).items()):
        n_envs = seed_entry.get("n_envs", {})
        timesteps = seed_entry.get("timesteps", {})
        lines += [
            f"### seed {seed_key}",
            "",
            f"- stages: `{seed_entry.get('completed_stages')}`, status "
            f"`{seed_entry.get('curriculum_status')}`, max_stage `{seed_entry.get('max_stage')}`, "
            f"budget_scale `{seed_entry.get('budget_scale')}`",
            f"- total timesteps: `{timesteps.get('total_timesteps')}` "
            f"(sources agree: `{timesteps.get('sources_agree')}`)",
            f"- device `{seed_entry.get('device')}`, resume `{seed_entry.get('resume')}`",
            f"- **n_envs**: declared `{n_envs.get('declared')}`, resolved "
            f"`{n_envs.get('resolved')}`, **effective `{n_envs.get('effective')}`** "
            f"-- {n_envs.get('effective_evidence')}",
        ]
        if n_envs.get("mismatch"):
            lines += [
                "",
                f"  > **N_ENVS MISMATCH.** The declared and effective parallel-environment counts "
                f"differ. The effective value is what actually ran, re-derived from the training "
                f"log's own rollout stride. Consequence for anyone reading the training logs: "
                f"`episode_index` is not unique across environments.",
            ]
        if timesteps.get("alias_warning"):
            lines += ["", f"  > {timesteps.get('alias_warning')}"]
        lines.append("")

    for manifest in checkpoint_manifests:
        selected = manifest.get("selected", {})
        lines += [
            f"### checkpoint selected for seed {manifest.get('seed')}",
            "",
            f"- **`{selected.get('name')}`** (requested `{manifest.get('requested')}`, "
            f"selected by `{manifest.get('reason')}`)",
            f"- global_timestep `{selected.get('global_timestep')}`, stage "
            f"`{selected.get('stage_id') or 'n/a'}`, kind `{selected.get('kind')}`",
            f"- SHA256 `{(selected.get('sha256') or '')[:16]}`, manifest hash match "
            f"`{selected.get('manifest_sha256_matches')}`",
            f"- normalizer identity verified: `{manifest.get('normalizer_identity_ok')}` "
            f"(shipped statistics `{(manifest.get('normalization_manifest_hash') or '')[:16]}`)",
            f"- selection priority order: `{manifest.get('priority_order')}`",
            "",
        ]
        for note in manifest.get("notes", []):
            lines += [f"  - note: {note}", ""]

    # ---- validity ----------------------------------------------------------------------
    lines += ["---", "", "## VALIDITY CHECKS", ""]
    lines += [
        f"- **Zero-action identity:** `{identity_report.get('identical')}` over "
        f"`{identity_report.get('num_compared_waypoints')}` matched waypoints. "
        f"max position diff `{_number(identity_report.get('max_position_error_diff_m'), 12)}` m, "
        f"max orientation diff "
        f"`{_number(identity_report.get('max_orientation_error_diff_deg'), 12)}` deg, "
        f"max iteration diff `{identity_report.get('max_iteration_diff')}`, mismatches "
        f"`{identity_report.get('num_mismatches')}`.",
        "",
        "  The zero residual is run through the *full* residual-mapping + safety-filter + DLS path. "
        "Reproducing pure warm-start DLS exactly is what proves the hybrid plumbing adds nothing "
        "of its own.",
        "",
    ]
    paired = performance.get("paired_sample_identity", {})
    if paired:
        lines += [
            f"- **Paired sample identity:** `{paired.get('ok')}` -- "
            f"`{paired.get('num_samples')}` samples, identical sample sets across methods "
            f"`{paired.get('identical_sample_sets')}`, condition mismatches "
            f"`{paired.get('condition_mismatches')}`. Per-method counts: "
            f"`{paired.get('per_method_counts')}`.",
            "",
        ]

    # ---- results -----------------------------------------------------------------------
    lines += ["---", "", "## SUCCESS", ""]
    lines += _table(
        [
            "protocol",
            "seed",
            "method",
            "waypoint-0",
            "warm-start",
            "all-waypoint",
            "trajectory completion",
            "waypoints",
            "chains",
        ],
        [
            [
                entry["protocol"],
                entry["seed"],
                f"`{entry['method']}`",
                f"{_pct(entry.get('waypoint_0_success_rate'))} (n={entry.get('waypoint_0_count')})",
                f"**{_pct(entry.get('warm_start_success_rate'))}** "
                f"(n={entry.get('warm_start_count')})",
                _pct(entry.get("all_waypoint_success_rate")),
                _pct(entry.get("trajectory_completion_rate")),
                entry.get("num_waypoints"),
                entry.get("num_chains"),
            ]
            for entry in method_summaries
        ],
    )
    lines.append("")

    lines += ["## ACCURACY", ""]
    lines += _table(
        [
            "protocol",
            "method",
            "pos RMSE (mm)",
            "pos mean",
            "pos median",
            "pos P95",
            "pos max",
            "ori RMSE (deg)",
            "ori mean",
            "ori median",
            "ori P95",
            "ori max",
        ],
        [
            [
                entry["protocol"],
                f"`{entry['method']}`",
                _number(entry.get("position_rmse_mm"), 3),
                _number(entry.get("position_mean_mm"), 3),
                _number(entry.get("position_median_mm"), 3),
                _number(entry.get("position_p95_mm"), 3),
                _number(entry.get("position_max_mm"), 3),
                _number(entry.get("orientation_rmse_deg"), 3),
                _number(entry.get("orientation_mean_deg"), 3),
                _number(entry.get("orientation_median_deg"), 3),
                _number(entry.get("orientation_p95_deg"), 3),
                _number(entry.get("orientation_max_deg"), 3),
            ]
            for entry in method_summaries
        ],
    )
    lines.append("")

    lines += ["## SOLVER COST", ""]
    lines += _table(
        [
            "protocol",
            "method",
            "iters mean",
            "median",
            "P95",
            "max",
            "stagnation",
            "max_iterations",
            "non-finite",
            "runtime/wp (s)",
        ],
        [
            [
                entry["protocol"],
                f"`{entry['method']}`",
                _number(entry.get("iterations_mean"), 3),
                _number(entry.get("iterations_median"), 1),
                _number(entry.get("iterations_p95"), 1),
                _number(entry.get("iterations_max"), 1),
                f"{entry.get('stagnation_count')} ({_pct(entry.get('stagnation_rate'))})",
                f"{entry.get('max_iterations_count')} ({_pct(entry.get('max_iterations_rate'))})",
                entry.get("non_finite_count"),
                _number(entry.get("runtime_s_mean"), 5),
            ]
            for entry in method_summaries
        ],
    )
    lines.append("")

    # ---- paired ------------------------------------------------------------------------
    lines += ["---", "", "## PAIRED COMPARISON", ""]
    lines += [
        "Differences are formed per matched `(protocol, trial, waypoint)` and then aggregated -- "
        "never by differencing two independently-computed aggregate means. The reference arm is "
        "`pure_dls` **recomputed on these same samples**; the historical figures in the locked "
        "config are reference only and are not used as a baseline anywhere.",
        "",
    ]
    lines += _table(
        [
            "protocol",
            "partition",
            "candidate",
            "reference",
            "improvement (pp)",
            "relative",
            "rescue",
            "degradation",
            "net",
            "pos RMSE diff (mm)",
            "ori RMSE diff (deg)",
            "iter diff",
            "runtime ratio",
        ],
        [
            [
                entry["protocol"],
                entry["partition"],
                _pct(entry.get("candidate_success_rate")),
                _pct(entry.get("reference_success_rate")),
                f"**{_signed(entry.get('success_improvement_pp'), 3)}**",
                _signed(entry.get("success_relative_improvement"), 4),
                entry.get("rescue_count"),
                entry.get("degradation_count"),
                _signed(entry.get("net_rescue"), 0),
                _signed(entry.get("position_rmse_difference_mm"), 3),
                _signed(entry.get("orientation_rmse_difference_deg"), 3),
                _signed(entry.get("iteration_difference_mean"), 3),
                _number(entry.get("runtime_overhead_ratio"), 3),
            ]
            for entry in comparisons
        ],
    )
    lines.append("")

    # ---- statistics --------------------------------------------------------------------
    lines += ["---", "", "## CONFIDENCE INTERVALS", ""]
    design = bootstrap.get("design", {})
    lines += [
        f"Paired bootstrap, **resampling unit = `{design.get('resample_unit')}`**, "
        f"`{design.get('num_resamples')}` resamples, seed `{design.get('seed')}`, "
        f"level `{design.get('confidence_level')}`.",
        "",
        f"> {design.get('rationale')}",
        "",
    ]
    rows: List[List[str]] = []
    for protocol, per_seed in sorted((bootstrap.get("results") or {}).items()):
        for seed, per_partition in sorted(per_seed.items()):
            for partition, payload in sorted(per_partition.items()):
                if partition != PARTITION_WARM_START:
                    continue
                for name, interval in sorted((payload.get("intervals") or {}).items()):
                    rows.append(
                        [
                            protocol,
                            seed,
                            partition,
                            f"`{name}`",
                            _signed(interval.get("point_estimate"), 4),
                            f"[{_signed(interval.get('ci_lower'), 4)}, "
                            f"{_signed(interval.get('ci_upper'), 4)}]",
                            _number(interval.get("standard_error"), 4),
                            str(interval.get("excludes_zero")),
                            _number(interval.get("bootstrap_p_two_sided"), 4),
                            str(interval.get("num_units")),
                            interval.get("note", "") or "",
                        ]
                    )
    lines += _table(
        [
            "protocol",
            "seed",
            "partition",
            "quantity",
            "point",
            "95% CI",
            "SE",
            "excludes 0",
            "boot p",
            "chains",
            "note",
        ],
        rows,
    )
    lines.append("")

    for protocol, per_seed in sorted((bootstrap.get("results") or {}).items()):
        for seed, per_partition in sorted(per_seed.items()):
            payload = per_partition.get(PARTITION_WARM_START) or {}
            mcnemar = payload.get("mcnemar") or {}
            if mcnemar:
                lines += [
                    f"- **McNemar ({protocol}, seed {seed}, warm start):** rescue "
                    f"`{mcnemar.get('rescue')}` vs degradation `{mcnemar.get('degradation')}`, "
                    f"discordant `{mcnemar.get('discordant')}`, exact two-sided p "
                    f"`{_number(mcnemar.get('p_value'), 6)}`.",
                ]
    lines.append("")

    # ---- depth -------------------------------------------------------------------------
    if depth_summaries:
        lines += ["---", "", "## WAYPOINT-DEPTH PROFILE", ""]
        lines += [
            "Does the policy hold up as the warm-start chain gets longer? Bins are the locked "
            "waypoint buckets.",
            "",
        ]
        lines += _table(
            [
                "protocol",
                "method",
                "bin",
                "range",
                "n",
                "success",
                "pos RMSE (mm)",
                "ori RMSE (deg)",
                "iters",
                "fallback",
                "|a|",
            ],
            [
                [
                    entry["protocol"],
                    f"`{entry['method']}`",
                    entry["waypoint_bin"],
                    f"{entry['bin_start']}..{entry['bin_end']}",
                    entry["num_waypoints"],
                    _pct(entry.get("success_rate")),
                    _number(entry.get("position_rmse_mm"), 3),
                    _number(entry.get("orientation_rmse_deg"), 3),
                    _number(entry.get("iterations_mean"), 2),
                    _pct(entry.get("safety_fallback_rate")),
                    _number(entry.get("action_norm_mean"), 4),
                ]
                for entry in depth_summaries
            ],
        )
        lines.append("")

    # ---- grouped -----------------------------------------------------------------------
    difficulty_rows = [
        entry for entry in grouped_summaries if entry.get("group_kind") == "difficulty"
    ]
    if difficulty_rows:
        lines += ["## BY DIFFICULTY", ""]
        lines += _table(
            ["protocol", "method", "difficulty", "n", "warm-start success", "pos RMSE (mm)",
             "ori RMSE (deg)", "iters", "fallback"],
            [
                [
                    entry["protocol"],
                    f"`{entry['method']}`",
                    entry["group_value"],
                    entry["num_waypoints"],
                    _pct(entry.get("warm_start_success_rate")),
                    _number(entry.get("position_rmse_mm"), 3),
                    _number(entry.get("orientation_rmse_deg"), 3),
                    _number(entry.get("iterations_mean"), 2),
                    _pct(entry.get("safety_fallback_rate")),
                ]
                for entry in difficulty_rows
            ],
        )
        lines.append("")

    # ---- safety / continuity -----------------------------------------------------------
    lines += ["---", "", "## SAFETY AND CONTINUITY", ""]
    lines += _table(
        [
            "protocol",
            "method",
            "accept",
            "reject",
            "fallback",
            "violations",
            "saturated steps",
            "|a| mean",
            "residual mean (rad)",
            "continuity violations",
            "max joint jump (rad)",
        ],
        [
            [
                entry["protocol"],
                f"`{entry['method']}`",
                _pct(entry.get("safety_accept_rate")),
                f"{entry.get('safety_rejection_count')} "
                f"({_pct(entry.get('safety_rejection_rate'))})",
                f"{entry.get('safety_fallback_count')} "
                f"({_pct(entry.get('safety_fallback_rate'))})",
                entry.get("safety_violation_count"),
                entry.get("saturated_step_count"),
                _number(entry.get("action_norm_mean"), 4),
                _number(entry.get("residual_norm_rad_mean"), 5),
                entry.get("continuity_violation_count"),
                _number(entry.get("max_joint_jump_max_rad"), 4),
            ]
            for entry in method_summaries
        ],
    )
    lines.append("")

    lines += ["## FAILURE AND RECOVERY", ""]
    lines += _table(
        [
            "protocol",
            "method",
            "chains",
            "completion",
            "chains with failure",
            "first failure wp (mean)",
            "longest streak (max)",
            "longest streak (mean)",
            "streaks",
            "recoveries",
            "recovery rate",
        ],
        [
            [
                entry["protocol"],
                f"`{entry['method']}`",
                entry.get("num_chains"),
                _pct(entry.get("trajectory_completion_rate")),
                entry.get("chains_with_failure"),
                _number(entry.get("first_failure_waypoint_mean"), 2),
                _number(entry.get("longest_failure_streak_max"), 0),
                _number(entry.get("longest_failure_streak_mean"), 2),
                entry.get("num_failure_streaks"),
                entry.get("recovery_count"),
                _pct(entry.get("recovery_after_failure_rate")),
            ]
            for entry in method_summaries
        ],
    )
    lines.append("")

    # ---- gates -------------------------------------------------------------------------
    lines += ["---", "", "## GATES", ""]
    for entry in gate_payload.get("per_unit", []):
        lines += [
            f"### {entry.get('protocol')} / seed {entry.get('seed')} "
            f"({entry.get('partition')}) -> `{entry.get('verdict')}`",
            "",
        ]
        lines += _table(
            ["gate", "result", "observed", "threshold", "comparison"],
            [
                [
                    f"`{gate.get('name')}`"
                    + (" *(validity)*" if gate.get("is_validity_gate") else ""),
                    _tick(gate.get("passed")),
                    f"`{gate.get('observed')}`",
                    f"`{gate.get('threshold')}`",
                    gate.get("comparison", ""),
                ]
                for gate in entry.get("gates", [])
            ],
        )
        lines.append("")
        for gate in entry.get("gates", []):
            if gate.get("note"):
                lines.append(f"- `{gate.get('name')}`: {gate.get('note')}")
        lines.append("")

    # ---- execution ---------------------------------------------------------------------
    lines += ["---", "", "## EXECUTION PROFILE", ""]
    execution = environment.get("execution", {})
    lines += [
        f"- device `{execution.get('device')}`, DLS workers `{execution.get('dls_workers')}`, "
        f"policy batch size `{execution.get('policy_batch_size')}`",
        f"- GPU used for: {execution.get('gpu_used_for')}",
        f"- CPU used for: {execution.get('cpu_used_for')}",
        f"- sequential waypoints never batched: "
        f"`{execution.get('sequential_waypoints_never_batched')}`",
        "",
    ]
    engine = performance.get("engine", {})
    policy = performance.get("policy", {})
    if engine:
        lines += [
            f"- DLS solves `{engine.get('dls_solves')}`, mean solve "
            f"`{_number(engine.get('mean_solve_ms'), 3)}` ms, total solve "
            f"`{_number(engine.get('total_solve_s'), 2)}` s",
            f"- observation build `{_number(engine.get('total_observation_s'), 2)}` s, "
            f"safety filter `{_number(engine.get('total_safety_s'), 2)}` s",
        ]
    if policy:
        lines += [
            f"- policy forward calls `{policy.get('forward_calls')}` over "
            f"`{policy.get('observations_scored')}` observations "
            f"(mean batch `{_number(policy.get('mean_batch_size'), 2)}`), total inference "
            f"`{_number(policy.get('total_inference_s'), 3)}` s",
        ]
    lines += [
        f"- wall clock `{_number(performance.get('wall_clock_s'), 2)}` s",
        "",
    ]

    benchmark = performance.get("benchmark")
    if benchmark:
        lines += ["### Benchmark", ""]
        chosen = benchmark.get("chosen") or {}
        lines += [
            f"- chosen configuration: device `{chosen.get('device')}`, batch "
            f"`{chosen.get('policy_batch_size')}`, workers `{chosen.get('dls_workers')}` "
            f"({_number(chosen.get('waypoints_per_second'), 3)} waypoints/s)",
            f"- determinism verified against the serial reference: "
            f"`{benchmark.get('determinism_verified')}`",
            "",
        ]
        candidates = benchmark.get("candidates") or []
        if candidates:
            lines += _table(
                ["device", "batch", "workers", "waypoints/s", "seconds", "deterministic", "note"],
                [
                    [
                        item.get("device"),
                        item.get("policy_batch_size"),
                        item.get("dls_workers"),
                        _number(item.get("waypoints_per_second"), 3),
                        _number(item.get("elapsed_s"), 3),
                        str(item.get("deterministic")),
                        item.get("note", "") or "",
                    ]
                    for item in candidates
                ],
            )
            lines.append("")

    # ---- outputs -----------------------------------------------------------------------
    lines += ["---", "", "## OUTPUT FILES", ""]
    lines += [
        f"- run directory: `{output_summary.get('run_dir')}`",
        f"- complete: `{output_summary.get('complete')}`"
        + (
            f", missing required: `{output_summary.get('missing_required')}`"
            if output_summary.get("missing_required")
            else ""
        ),
        "",
    ]
    written = output_summary.get("written") or {}
    if written:
        lines += _table(
            ["file", "path"],
            [[f"`{name}`", f"`{path}`"] for name, path in sorted(written.items())],
        )
        lines.append("")
    skipped = output_summary.get("skipped") or {}
    for name, note in sorted(skipped.items()):
        lines.append(f"- skipped `{name}`: {note}")
    lines.append("")

    # ---- limitations -------------------------------------------------------------------
    lines += ["---", "", "## LIMITATIONS OF THIS RUN", ""]
    warnings = artifact_manifest.get("warnings") or []
    for warning in warnings:
        lines.append(f"- {warning}")
    lines += [
        f"- Split: `{config.split}` only. `validation` requires explicit authorization and "
        f"`frozen_test` has no code path in this evaluator.",
        f"- The reference arm is pure warm-start DLS recomputed here. The historical reference "
        f"figures (success ~"
        f"{_pct(config.historical_reference.get('pure_dls_warm_start_success_rate'))}, position "
        f"RMSE ~{_number(config.historical_reference.get('pure_dls_position_rmse_mm'), 1)} mm, "
        f"orientation ~"
        f"{_number(config.historical_reference.get('pure_dls_orientation_error_deg'), 1)} deg) are "
        f"orientation only and are never used as a baseline.",
        "",
    ]
    if performance.get("subset_note"):
        lines += [f"- {performance['subset_note']}", ""]

    return "\n".join(lines).rstrip() + "\n"


def write_report(path: Union[str, Path], text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target
